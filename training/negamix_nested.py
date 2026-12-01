"""Balanced depth-first search with persistent local state. BSL-1.0."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from generic_negamix import recurse
from generic_neural_tree import policy, strategic_step
from negamix_boundary import PublicForests, digest, local_map, realization, response
from negamix_commitment import ROUNDING, message, pruned_bound, ray, validate, witness


@njit
def optimize(tree,nodes,kinds,roots,live,p,regret,total,step,budget,leaf,
             entry_by_root,entry_by_info,discounted):
    counts,seats,_=tree[-3:]
    parent=tree[7]
    is_live=np.zeros(len(counts),dtype=np.bool_)
    is_live[live]=True
    mask=np.full(len(counts),-1)
    mask[live]=seats[live]
    active=np.array([np.any(mask==0),np.any(mask==1)])
    traversals=0
    mass=np.ones(len(counts))
    current=p.copy()
    for t in range(step+1,step+budget+1):
        for i in live:
            j,a=parent[i]
            reach=entry_by_info[i]
            if j>=0 and is_live[j]:
                reach=mass[j]*current[j,a]
            mass[i]=reach
            total[i]+= t**(2 if discounted else 1)*reach*current[i]
        positive=t**1.5/(1.+t**1.5) if discounted else 1.
        negative=t**.5/(1.+t**.5) if discounted else 1.
        for seat in range(2):
            if not active[seat]:
                continue
            q,_=recurse(tree,nodes,kinds,current,leaf,seat,False,
                        np.empty(0,dtype=np.int64),roots,entry_by_root[1-seat])
            strategic_step(regret,current,q,counts,mask,seat,discounted,positive,negative)
            updated=policy(regret,counts)
            for i in live:
                if seats[i]==seat:
                    current[i]=updated[i]
            traversals+=1
    return current,regret,total,traversals


@dataclass
class CachedDepth:
    value: np.ndarray
    scope: str
    seconds: float


@dataclass
class LocalState:
    signature: str
    current: np.ndarray
    regret: np.ndarray
    average: np.ndarray
    step: int

    @property
    def bytes(self):
        return self.current.nbytes+self.regret.nbytes+self.average.nbytes


@njit
def valid_rows(p, rows, counts):
    for i in rows:
        total=0.
        for a in range(p.shape[1]):
            if not np.isfinite(p[i,a]) or p[i,a]<0.:
                return False
            if a<counts[i]:
                total+=p[i,a]
            elif p[i,a]!=0.:
                return False
        if abs(total-1.)>1e-12:
            return False
    return True


class NestedSearch:
    def __init__(self,game,blueprint,optimizer='cfr+',warm=True,scouting=False):
        if optimizer not in ('cfr+','dcfr'):
            raise ValueError('unsupported local optimizer')
        began=perf_counter()
        self.game=game
        self.public=self.public_adapter(game)
        if (blueprint.shape!=(len(self.public.counts),self.public.width)
                or not valid_rows(blueprint,np.arange(len(self.public.counts)),self.public.counts)):
            raise ValueError('invalid incumbent behavior')
        self.incumbent=blueprint.copy()
        self.perfect=bool(np.all(self.public.occurrences==1))
        self.optimizer=optimizer
        self.warm=warm
        self.scouting=scouting
        self.maps={}
        self.layouts={}
        self.leaves={}
        self.raw={}
        self.approx={}
        self.ledger=np.zeros(2)
        self.log=[]
        self.persistent=True
        self.root_setup=perf_counter()-began

    def public_adapter(self, game):
        return PublicForests(game)

    def forest_lookup(self, observation):
        return self.public.forest(observation)

    def layout(self,forest,depth):
        key=(forest.observation,depth)
        if key not in self.layouts:
            self.layouts[key]=self.public.prefix(forest,depth)
        return self.layouts[key]

    def model(self,forest,depth,hero):
        started=perf_counter()
        key=(forest.observation,depth,hero)
        model=self.maps.get(key)
        invalid=model is not None and model.version!=digest(self.incumbent[model.fixed_infos])
        hit=model is not None and not invalid
        if not hit:
            model=local_map(self.public,forest,self.layout(forest,depth)[3],
                            self.incumbent,hero)
            self.maps[key]=model
            self.approx.pop(key,None)
        return model,hit,invalid,perf_counter()-started

    def inherit(self,forest,depth,hero):
        """Read current incumbent values to allocate tight entry commitments."""
        model,hit,invalid,seconds=self.model(forest,depth,hero)
        reach=self.public.ancestor_reach(self.incumbent,model.hero_keys)
        values=response(self.public,model,realization(self.public,model,self.incumbent,reach))[0]
        return message(model,reach,values),model,hit,invalid,seconds

    def child_forests(self, forest):
        return self.public.successors(forest)

    def generator_input(self, forest, depth):
        _,nodes,kinds,live=self.layout(forest,depth)
        return self.game.data,nodes,kinds,live,forest.roots

    def leaf_values(self, forest, depth, kinds):
        if not np.any(kinds==-3):
            return np.empty(0)
        return recurse(self.game.data,forest.nodes,self.public.owners[forest.nodes],
                       self.incumbent,np.zeros(len(self.public.owners)),0,False,
                       np.empty(0,dtype=np.int64),forest.roots,np.ones(len(forest.roots)))[1]

    def entry_sequences(self, forest):
        return self.public.seq[:,forest.roots]

    def generator(self,forest,depth,budget):
        begin=perf_counter()
        tree,nodes,kinds,live,root_indices=self.generator_input(forest,depth)
        if not len(live):
            return self.incumbent,dict(iteration_start=0,updates=0,prefix_passes=0,
                                       private_histories=len(nodes),cutoff=int(np.sum(kinds==-3)),
                                       reset=False,generation_seconds=perf_counter()-begin,
                                       leaf_hit=False,leaf_seconds=0.,chance_outcomes=0)
        fixed=np.setdiff1d(forest.infos,live)
        sig=digest(self.incumbent[fixed])
        key=(forest.observation,depth)
        known=self.leaves.get(key)
        leaf_hit=known is not None and known.scope==sig
        start=perf_counter()
        if not leaf_hit:
            leaf=self.leaf_values(forest,depth,kinds)
            known=CachedDepth(leaf,sig,perf_counter()-start)
            self.leaves[key]=known
        roots=np.stack([self.public.ancestor_reach(self.incumbent, keys)
                        for keys in self.entry_sequences(forest)])
        if self.perfect:
            start=perf_counter()
            choices=np.full(len(self.incumbent),-1,dtype=np.int64)
            recurse(tree,nodes,kinds,self.incumbent,known.value,0,True,
                    choices,root_indices,roots[1])
            generation=perf_counter()-start
            result=self.incumbent.copy()
            result[live]=0.
            result[live,choices[live]]=1.
            return result,dict(iteration_start=0,updates=0,prefix_passes=1,
                               private_histories=len(nodes),cutoff=int(np.sum(kinds==-3)),
                               reset=False,generation_seconds=generation,leaf_hit=leaf_hit,
                               leaf_seconds=0. if leaf_hit else known.seconds,
                               local_setup_seconds=max(0.,perf_counter()-begin-generation),
                               chance_outcomes=int(np.count_nonzero(tree[0][nodes[kinds==-2]]>=0)))
        initial=np.ones(len(self.public.counts))
        initial[live]=self.public.ancestor_reach(self.incumbent,self.public.parent_seq[live])
        obj=digest(roots,self.incumbent[fixed],np.asarray(live))
        state=self.raw.get(key) if self.persistent else None
        reset=state is not None and state.signature!=obj
        p=self.incumbent.copy()
        regret=np.zeros_like(p)
        average=np.zeros_like(p)
        start_step=0
        if state is None or reset:
            if self.warm:
                regret[live]=.1*p[live]
            else:
                p[live]=policy(regret,self.public.counts)[live]
        else:
            p[live]=state.current
            regret[live]=state.regret
            average[live]=state.average
            start_step=state.step
        iteration_start=start_step
        t0=perf_counter()
        p,r,a,passes=optimize(tree,nodes,kinds,root_indices,live,p,
                              regret,average,start_step,budget,known.value,
                              roots,initial,self.optimizer=='dcfr')
        generation=perf_counter()-t0
        if self.persistent:
            self.raw[key]=LocalState(obj,p[live],r[live],a[live],start_step+budget)
        result=self.incumbent.copy()
        for i in live:
            total=a[i].sum()
            if total>0.:
                result[i]=a[i]/total
        count_chance=np.count_nonzero(tree[0][nodes[kinds==-2]]>=0)
        return result,dict(iteration_start=iteration_start,updates=budget,prefix_passes=passes,
                           private_histories=len(nodes),cutoff=int(np.sum(kinds==-3)),reset=reset,
                           generation_seconds=generation,leaf_hit=leaf_hit,
                           leaf_seconds=0. if leaf_hit else known.seconds,
                           local_setup_seconds=max(0.,perf_counter()-begin-generation),
                           chance_outcomes=int(count_chance))

    def refine_candidate(self, model, boundary, candidate):
        """Return a proposal to the unchanged deployment certificate."""
        return candidate, {}

    def replace(self, forest,depth,hero,candidate,inherited=None,prepared=None):
        started=perf_counter()
        transferred=0.
        if prepared is not None:
            (boundary,response_map,hit,invalid,setup),transferred=prepared
            validate(self.public,response_map,self.incumbent,self.incumbent,boundary)
            baseline=boundary.caps
        elif inherited is None:
            boundary,response_map,hit,invalid,setup=self.inherit(forest,depth,hero)
            baseline=boundary.caps
        else:
            response_map,hit,invalid,setup=self.model(forest,depth,hero)
            boundary=inherited
            validate(self.public,response_map,self.incumbent,self.incumbent,boundary)
            baseline=response(self.public,response_map,
                              realization(self.public,response_map,self.incumbent,boundary.reach))[0]
            if np.any(baseline>boundary.caps+ROUNDING):
                raise ValueError('inherited caps leave no certified fallback')
        if (candidate.shape!=self.incumbent.shape
                or not valid_rows(candidate,response_map.hero_infos,self.public.counts)):
            raise ValueError('invalid candidate behavior')
        filtered=self.incumbent.copy()
        filtered[response_map.hero_infos]=candidate[response_map.hero_infos]
        approximation=None
        if self.scouting and response_map.hero_infos.size:
            key=(forest.observation,depth,hero)
            approximation=self.approx.get(key)
            if approximation is None:
                approximation=pruned_bound(response_map,1e-4)
                self.approx[key]=approximation
        filtered,proposal_stats=self.refine_candidate(response_map,boundary,filtered)
        selected,values,stats=ray(self.public,response_map,self.incumbent,filtered,
                                  boundary,baseline,self.scouting,approximation)
        excess=float(np.maximum(values-baseline,0.).sum())
        self.ledger[1-hero]+=excess
        self.incumbent=selected
        stats.update(hero=hero,observation=forest.observation,depth=depth,
                     fixed_hit=hit,invalidated=invalid,map_seconds=setup,entry=len(baseline),
                     inherited_response_passes=1,
                     entry_reach=len(boundary.reach),zero_reach=int((boundary.reach==0.).sum()),
                     baseline=baseline.tolist(),caps=boundary.caps.tolist(),
                     certified=values.tolist(),map_nonzeros=response_map.payoff.nnz,
                     map_bytes=sum(x.nbytes for x in (response_map.payoff.data,
                               response_map.payoff.indices,response_map.payoff.indptr)),
                     seconds=perf_counter()-started+transferred)
        stats.update(proposal_stats)
        self.log.append(stats)
        return witness(response_map,self.incumbent,boundary,values),stats

    def run(self,depth,budget,root=-1,nested=True,persistent=True,selective=False,reverse=False):
        """Depth-first pass. Each child inherits the current post-parent reach."""
        if budget<1 or (depth is not None and depth<1):
            raise ValueError('positive nested depth and iteration budget required')
        self.persistent=persistent
        seen=set()

        def transfer(forest,local_depth):
            inherited=[]
            for hero in (0,1):
                started=perf_counter()
                m=self.inherit(forest,local_depth,hero)
                inherited.append((m,perf_counter()-started))
            return inherited

        def visit(forest,local_depth,local_budget,inherited):
            if forest.observation in seen:
                return
            seen.add(forest.observation)
            candidate,data=self.generator(forest,local_depth,local_budget)
            data.update(observation=forest.observation,depth=local_depth,research=False)
            self.log.append(data)
            attempts=[self.replace(forest,local_depth,hero,candidate,prepared=inherited[hero])[1]
                      for hero in (0,1)]
            if selective and forest.observation!=root and any(
                s['scout']=='unknown' and s['positive_step']==0. for s in attempts
            ):
                larger=local_depth+1
                candidate,data=self.generator(forest,larger,budget)
                data.update(observation=forest.observation,depth=larger,research=True)
                self.log.append(data)
                for hero in (0,1):
                    self.replace(forest,larger,hero,candidate)
            if nested:
                children=self.child_forests(forest)
                if reverse:
                    children=reversed(tuple(children))
                for child in children:
                    child_depth=1 if selective else depth
                    child_budget=min(2,budget) if selective else budget
                    visit(child,child_depth,child_budget,transfer(child,child_depth))

        starting=self.forest_lookup(root)
        visit(starting,depth,budget,transfer(starting,depth))
        return self.incumbent.copy()

    def approximation_array_bytes(self):
        return sum(sum(x.nbytes for x in (a.data,a.indices,a.indptr))
                   for pair in self.approx.values() for a in pair)

    def leaf_array_bytes(self):
        return sum(s.value.nbytes for s in self.leaves.values())

    @property
    def working_bytes(self):
        sparse=sum(sum(x.nbytes for x in (m.payoff.data,m.payoff.indices,m.payoff.indptr))
                   for m in self.maps.values())
        maps=sum(sum(v.nbytes for v in m.__dict__.values() if isinstance(v,np.ndarray))
                 for m in self.maps.values())
        layouts=sum(sum(v.nbytes for v in x if isinstance(v,np.ndarray))
                    for x in self.layouts.values())
        approximations=self.approximation_array_bytes()
        return int(self.incumbent.nbytes+sparse+maps+layouts+approximations+
                   sum(s.bytes for s in self.raw.values())+
                   self.leaf_array_bytes())
