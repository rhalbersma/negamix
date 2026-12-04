# SPDX-License-Identifier: BSL-1.0
"""Exact sequence-form verification experiments for unilateral policy replacements."""
import argparse
import gzip
import hashlib
import heapq
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_admission_margins import shared_margin
from four_quadrant_cfr import materialized
from generic_neural_tree import Node, best_responses, compile_tree, forward, policy
from ld6_reference import Game, Seat, behavioural, flows, payoff, solve
from unified_calibration import realization_mix

TOL=1e-10
SLACK=1e-4
BATCH=32


class SequenceBR:
    def __init__(self,game, seat):
        self.tree=game.data
        children,owners,info,chance,utility,seq,_,parent,counts,seats,width=self.tree
        self.seat=seat
        self.ids=np.zeros((len(counts),width),dtype=int)
        self.rows=[]
        size=1
        for i,k in enumerate(counts):
            if seats[i]!=seat:
                continue
            j,a=parent[i]
            upper=size+k
            self.ids[i,:k]=np.arange(size,upper)
            self.rows.append((int(self.ids[j,a]) if j>=0 else 0,size,upper))
            size=upper
        self.size=size
        self.seq=np.array([self.ids[i,a] if i>=0 else 0 for i,a in seq[seat]])
        self.children=[[(a,int(c)) for a,c in enumerate(row) if c>=0] for row in children]
        self.lo=np.empty(len(owners))
        self.hi=np.empty(len(owners))
        self.depth=np.zeros(len(owners),dtype=int)
        for h,row in enumerate(self.children):
            for _,c in row:
                self.depth[c]=self.depth[h]+1
        for h in range(len(owners)-1,-1,-1):
            if owners[h]==-1:
                self.lo[h]=self.hi[h]=(1-2*seat)*utility[h]
            else:
                self.lo[h]=min(self.lo[c] for _,c in self.children[h])
                self.hi[h]=max(self.hi[c] for _,c in self.children[h])
        self.sweep_work=sum(upper-lower+1 for _,lower,upper in self.rows)
        self.terminal=owners==-1

    def reduce(self,values):
        q=values.copy()
        for parent,lo,hi in reversed(self.rows):
            q[parent]+=q[lo:hi].max()
        return float(q[0])

    def coefficients(self,sigma):
        chance,utility=self.tree[3:5]
        terminal=self.terminal
        own=forward(sigma,self.tree)[:,1-self.seat]
        return np.bincount(self.seq[terminal], weights=(1-2*self.seat)*chance[terminal]*
                           own[terminal]*utility[terminal],minlength=self.size)

    def verify(self,sigma,budget,order,target,full=None,work_budget=None):
        start=perf_counter()
        _,owners,info,chance,*_=self.tree
        lower,upper=np.zeros((2,self.size))
        heap=[]
        visits=rounds=0
        def add(h,own):
            nonlocal visits
            visits+=1
            mass=chance[h]*own
            j=self.seq[h]
            lower[j]+=mass*self.lo[h]
            upper[j]+=mass*self.hi[h]
            if self.children[h] and mass and self.hi[h]>self.lo[h]:
                key=self.depth[h] if order=='uniform' else -mass*(self.hi[h]-self.lo[h])
                heapq.heappush(heap,(key,h,own))
        add(0,1.)
        previous=(-np.inf,np.inf)
        trace=[]
        decision='unresolved'
        while True:
            low,high=self.reduce(lower),self.reduce(upper)
            rounds+=1
            assert low>=previous[0]-TOL and high<=previous[1]+TOL,(order,previous,low,high)
            if full is not None:
                assert low-TOL<=full<=high+TOL,(order,low,full,high)
            previous=low,high
            trace.append((visits,low,high))
            if high+TOL<=target:
                decision='admit'
                break
            if low-TOL>target:
                decision='reject'
                break
            if not heap or visits>=budget:
                break
            allowed=budget if work_budget is None else min(
                budget,work_budget-2*(rounds+1)*self.sweep_work)
            stop=min(allowed,visits+BATCH)
            while heap and visits<stop:
                key,h,own=heapq.heappop(heap)
                children=self.children[h]
                if visits+len(children)>allowed:
                    heapq.heappush(heap,(key,h,own))
                    break
                j=self.seq[h]
                lower[j]-=chance[h]*own*self.lo[h]
                upper[j]-=chance[h]*own*self.hi[h]
                for a,c in children:
                    add(c,own*sigma[info[h],a] if owners[h]==1-self.seat else own)
            if trace[-1][0]==visits:
                break
        return dict(decision=decision,lower=low,upper=high,node_visits=visits,sweeps=rounds,
                    work=visits+2*rounds*self.sweep_work,seconds=perf_counter()-start,trace=trace)


def equilibrium(game):
    children,owners,info,chance,utility,seq,_,parent,counts,seats,width=game.data
    tables=(Seat(),Seat())
    ids=np.zeros((len(counts),width),dtype=int)
    for i,k in enumerate(counts):
        j,a=parent[i]
        t=tables[seats[i]]
        key=t.register(i,int(ids[j,a]) if j>=0 else 0,range(k))
        ids[i,:k]=np.arange(t.first[key],t.first[key]+k)
    terminals=[]
    for h in np.flatnonzero(owners==-1):
        a,b=[int(ids[i,j]) if i>=0 else 0 for i,j in seq[:,h]]
        terminals.append((a,b,chance[h],utility[h]))
    m=payoff(Game(tables,terminals,{}))
    e,f=map(flows,tables)
    _,x,_=solve(m,e,f)
    _,y,_=solve(-m.T.tocsr(),f,e)
    result=np.zeros_like(ids,dtype=float)
    for t,plan in zip(tables,(x,y)):
        for i,row in zip(t.keys,behavioural(t,plan)):
            result[i,:len(row)]=row
    assert best_responses(result,game.data).sum()<2e-8
    return result


def perturb(base, rows, counts, rng, fraction=1.):
    other=base.copy()
    for i in rows:
        a=rng.integers(counts[i])
        other[i]*=1-fraction
        other[i,a]+=fraction
    return other


def candidate_cases(game,archived,ref):
    rng=np.random.default_rng(55149)
    counts,seats=game.counts,game.seats
    uniform=policy(np.zeros_like(archived),counts)
    anchor_orders=[0,1]
    for seat in anchor_orders:
        active=(seats==seat)&(counts>1)
        broadcast=lambda p,b:np.where((seats==seat)[:,None],p,b)
        degraded=broadcast(.97*archived+.03*uniform,archived)
        yield seat,'repair-toward-archive',degraded,archived,archived
        yield seat,'uniform-contamination',archived,degraded,archived
        reach=forward(archived,game.data)
        own=reach[game.data[6],seat]
        opp=reach[game.data[6],1-seat]
        rare=np.flatnonzero(active)
        rare=rare[np.argsort(opp[rare]*own[rare],kind='stable')]
        zero=rare[(opp[rare]*own[rare])==0.]
        if zero.size:
            yield seat,'zero-reach',archived,perturb(archived,zero[:3],counts,rng),archived
        obs=game.groups[rare[0],0]
        together=np.flatnonzero(active&(game.groups[:,0]==obs))
        yield seat,'coordinated-types',archived,perturb(archived,together,counts,rng),archived
        rare_obs=list(dict.fromkeys(game.groups[rare,0]))[:3]
        rows=np.flatnonzero(active&np.isin(game.groups[:,0],rare_obs))
        yield seat,'multiple-public-changes',archived,perturb(archived,rows,counts,rng,.3),archived
        lp_reach=forward(ref,game.data)[game.data[6]]
        zero=np.flatnonzero(active & (lp_reach[:,seat]>0) & (lp_reach[:,1-seat]==0))
        if not len(zero):
            zero=np.flatnonzero(active & (lp_reach[:,seat]==0))
        if len(zero):
            candidate=perturb(ref,zero[:3],counts,rng)
            yield seat,'zero-reach-LP-anchor',ref,candidate,ref
        mixed,_=realization_mix(archived,ref,game.data[7],.5)
        yield seat,'near-equilibrium-realization-transition',archived,broadcast(mixed,archived),ref


def run_case(game, engine, seat, label, base, candidate, teacher, cap=.75):
    tree=game.data
    children,owners,info,chance=tree[:4]
    # The other seat BR is identical for a unilateral replacement.
    base_br=best_responses(base,tree)
    changed=1-seat
    threshold=float(base_br[seat]+2*SLACK)
    t=perf_counter()
    candidate_q=engine.coefficients(candidate)
    exact=engine.reduce(candidate_q)
    full_time=perf_counter()-t
    reference=best_responses(candidate,tree)
    assert abs(exact-reference[seat])<TOL and abs(reference[changed]-base_br[changed])<TOL
    truth='admit' if exact+TOL<=threshold else 'reject' if exact-TOL>threshold else 'unresolved'
    results={'exact':dict(decision=truth, lower=exact,upper=exact,work=len(owners)+engine.sweep_work,
                          node_visits=len(owners),seconds=full_time)}
    start=perf_counter()
    anchor=engine.coefficients(base)
    # Opponent pure-plan margin is anchor BR minus its anchor payoff.
    # This maximizes Delta minus margin jointly over feasible sequence plans.
    delta=candidate_q-anchor
    anchor[0]-=base_br[seat]
    margin_result=engine.reduce(anchor+delta)+base_br[seat]
    assert abs(margin_result-exact)<TOL
    results['joint-margin']=dict(decision=truth,lower=margin_result,upper=margin_result,
        work=2*len(owners)+engine.sweep_work,node_visits=2*len(owners),
        seconds=perf_counter()-start+full_time, includes_candidate_coefficients=True)
    t=perf_counter()
    reach=forward(base,tree)
    mask=owners==changed
    indices=info[mask]
    tv=.5*np.abs(base-candidate).sum(1)
    weight=chance[mask]*reach[mask,changed]
    spans=(engine.hi-engine.lo)[mask]
    occupied=weight*reach[mask,seat]
    d0=.5*np.abs(base-teacher).sum(1)[indices]
    d1=.5*np.abs(candidate-teacher).sum(1)[indices]
    merit=float(occupied@(d1-d0))
    w1=float((weight*tv[indices]).sum())*2*max(abs(engine.lo[0]),abs(engine.hi[0]))
    local=float((weight*tv[indices]*spans).sum())
    assert abs(exact-base_br[seat])<=local+TOL and local<=w1+TOL
    seconds=perf_counter()-t
    results['occupancy']=dict(decision='admit' if merit<=TOL else 'reject',merit=merit,
                              work=len(owners)+len(indices),node_visits=len(owners),seconds=seconds)
    for name,bound in [('w1',w1),('span-w1',local)]:
        lo,hi=float(base_br[seat]-bound),float(base_br[seat]+bound)
        results[name]=dict(decision='admit' if hi+TOL<=threshold else 'unresolved',
                           lower=lo, upper=hi,bound=bound,work=len(owners)+len(indices),
                           node_visits=len(owners),seconds=seconds)
    for order in ('uniform','selective'):
        # Report identical generation budgets and full exact completion.
        results[order]=engine.verify(candidate,len(owners),order,threshold,exact)
        results[order+'-75pct']=engine.verify(candidate,max(1,int(len(owners)*cap)),order,threshold,exact)
        results[order+'-matched-work']=engine.verify(
            candidate,len(owners),order,threshold,exact,len(owners)+engine.sweep_work)
        assert results[order+'-matched-work']['work']<=len(owners)+engine.sweep_work
    return dict(player_replaced=changed,scenario=label,anchor_half_nashconv=float(base_br.sum()/2),
                candidate_half_nashconv=float(reference.sum()/2),
                improvement=float((base_br[seat]-exact)/2),truth=truth,max_row_tv=float(tv.max()),
                results=results)


def toy(kind):
    def terminal(u):
        return Node(-1,payoff=u)
    def turn(who,key,options):
        return Node(who,tuple((1.,t) for t in options),info=(who,key),observation=key,channel=0)
    def coin(a,b):
        return Node(-2,((.5,a),(.5,b)))
    if kind=='hidden':
        # Opponent seat 1 must pool the private coin histories.
        tree=coin(turn(1,0,[terminal(-1.),terminal(1.)]),
                  turn(1,0,[terminal(1.),terminal(-1.)]))
        return compile_tree(tree,np.zeros((1,1)),1.)
    harm=.15 if kind=='exclusive' else .3
    a=turn(0,1,[terminal(0.),terminal(-harm)])
    b=turn(0,2,[terminal(0.),terminal(-harm)])
    if kind=='chance':
        branch=coin(a,b)
    elif kind=='exclusive':
        branch=turn(1,3,[a,b])
    else:
        branch=turn(1,3,[terminal(-.1),coin(a,b)])
    return compile_tree(turn(1,0,[terminal(-.2),branch]),np.zeros((4,1)),1.)


def fixtures():
    outputs={}
    for kind in ('chance','exclusive','nested','hidden'):
        game=toy(kind)
        base=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
        solver=SequenceBR(game,1)
        if kind=='hidden':
            exact=solver.reduce(solver.coefficients(base))
            assert exact==0.
            out=solver.verify(base,len(game.data[1]),'selective',.001,exact)
            assert out['decision']=='admit'
            outputs[kind]=dict(exact=exact,hindsight_historywise=1.,certificate=out)
            continue
        rows=np.flatnonzero(game.seats==0)
        base[rows]=[1.,0.]
        candidate=base.copy()
        candidate[rows]=[0.,1.]
        one=base.copy()
        one[rows[0]]=[0.,1.]
        # Chance coexistent changes consume one shared margin. Each
        # individual increment 0.15 is below 0.2.
        if kind in ('chance','nested'):
            assert abs(solver.reduce(solver.coefficients(one))-.2)<TOL
            assert abs(solver.reduce(solver.coefficients(candidate))-.3)<TOL
        else:
            assert abs(solver.reduce(solver.coefficients(one))-.2)<TOL
            assert abs(solver.reduce(solver.coefficients(candidate))-.2)<TOL
        outputs[kind]=[run_case(game,solver,1,label,base,policy_,base)
                        for label,policy_ in [('single',one),('joint',candidate)]]
    game=toy('exclusive')
    first=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
    first[game.seats==1]=[1.,0.]
    first[game.seats==0]=[1.,0.]
    other=first.copy()
    other[game.seats==0]=[0.,1.]
    mixed,_=realization_mix(first,other,game.data[7],.5)
    for p in (first,other,mixed):
        assert abs(best_responses(p,game.data).sum())<TOL
    outputs['exact_equilibrium_transition']=run_case(
        game,SequenceBR(game,1),1,'exact-equilibrium-realization-transition',first,mixed,other)
    outputs['prior_shared_margin']=shared_margin()
    return outputs


def aggregate(cases):
    out={}
    for mode in cases[0]['results']:
        rs=[x['results'][mode] for x in cases]
        admitted=[i for i,r in enumerate(rs) if r['decision']=='admit']
        work=sum(r['work'] for r in rs)
        useful=sum(max(0.,cases[i]['improvement']) for i in admitted if cases[i]['improvement']>TOL)
        bounds=[max(0.,r['upper']-r['lower']) for r in rs if 'upper' in r]
        out[mode]=dict(admitted=len(admitted),
            false_admissions=sum(cases[i]['truth']=='reject' for i in admitted),
            unnecessary_rejections=sum(r['decision']=='reject' and c['truth']=='admit' for r,c in zip(rs,cases)),
            eligible_not_admitted=sum(c['truth']=='admit' and r['decision']!='admit' for r,c in zip(rs,cases)),
            unresolved=sum(r['decision']=='unresolved' for r in rs),
            useful_improvement=useful,work=work,useful_per_work=useful/work,
            work_relative_to_full=work/sum(c['results']['exact']['work'] for c in cases),
            mean_interval_width=float(np.mean(bounds)) if bounds else None,
            node_visits=sum(r['node_visits'] for r in rs),seconds=sum(r['seconds'] for r in rs))
    return out


def benchmark(root,name):
    start=perf_counter()
    game=materialized(name)
    path=root/(name+'.npz' if name=='ld4' else name+'.pt.gz')
    if name=='ld4':
        with np.load(path,allow_pickle=False) as data:
            archived=data['deployed']
    else:
        with gzip.open(path,'rb') as s:
            data=torch.load(s,weights_only=False)
        archived=policy(data['state'][2],game.counts)
    ref=equilibrium(game)
    engines=tuple(SequenceBR(game,s) for s in (0,1))
    setup=perf_counter()-start
    cases=[run_case(game,engines[1-player],1-player,label,base,p,teacher)
           for player,label,base,p,teacher in candidate_cases(game,archived,ref)]
    proposal_setup=0.
    if name=='ld4':
        # Reproduce the adversarial one-public-state construction of #150.
        # This is adversarial fixture generation and is charged separately.
        from itertools import product
        begin=perf_counter()
        rows=np.flatnonzero((game.groups[:,0]==1)&(game.seats==1))
        assert len(rows)==4
        candidate=archived.copy()
        best=-np.inf
        selected=None
        for slots in product(*(range(game.counts[i]) for i in rows)):
            candidate[rows]=0.
            candidate[rows,slots]=1.
            score=best_responses(candidate,game.data)[0]
            if score>best:
                best,selected=score,candidate.copy()
        proposal_setup=perf_counter()-begin
        cases.append(run_case(game,engines[0],0,'adversarial-private-types-observation-1',
                              archived,selected,archived))
    return dict(setup_seconds=setup,proposal_fixture_seconds=proposal_setup,
                static_frontier_metadata_visits=len(game.data[1])*4,
                archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                archive_half_nashconv=float(best_responses(archived,game.data).sum()/2),
                lp_half_nashconv=float(best_responses(ref,game.data).sum()/2),
                histories=len(game.data[1]),cases=cases,metrics=aggregate(cases))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifacts',type=Path)
    p.add_argument('--fixtures-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    result={'fixtures':fixtures()}
    if not args.fixtures_only:
        for name in ('kuhn','lp3','ld4'):
            result[name]=benchmark(args.artifacts,name)
    print(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item()))
