"""Enumerated finite-block targets for sensitivity and control heads. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from decision_cases import cases, BLUNDER, TARGET
from decision_economics import Request, aspiration, negamax, ridge, economic_choice
from decision_operators import WitnessContext, shortlist, strict_replacement
from generic_leduc_games import GAMES_ORDER
from generic_neural_tree import best_responses
from negamix_scaling_games import RankLeduc
from negamix_throughput import LocalGame
from pinned_root_controller import RootSearch
from pinned_root_oracle import PinnedOracle
from run_negamix_implicit import write


OPS=('verify','learn-2','expand-2','re-search-4','paired-expand')
SPLIT='seed-and-size-v1'


def operation_specs(game):
    if game is None:
        return [('verify',(),1,0)]
    roots=list(game.successors(game.forest(0)))
    scopes=tuple(s.observation for s in roots)
    jobs=[('verify',(),1,0)]
    for scope in scopes:
        jobs.extend((('learn-2',(scope,),1,2),('expand-2',(scope,),2,2),
                     ('re-search-4',(scope,),3,4)))
    if len(scopes)>=2:
        jobs.append(('paired-expand',scopes[:2],2,2))
    return jobs


def scope_mass(game,policy,observation):
    forest=game.forest(observation)
    states=forest.roots
    sequence=game.entry_sequences(forest)
    reach0=game.ancestor_reach(policy,sequence[0])
    reach1=game.ancestor_reach(policy,sequence[1])
    return float(np.array([s.chance for s in states])@(reach0*reach1))


class Prepared:
    """Common search-visible inputs. This class has no pinned LP dependency."""

    def __init__(self,name,g,p):
        self.g,self.p=g,p
        if name in GAMES_ORDER:
            graph=LocalGame(name)
        elif name.startswith('leduc-r'):
            graph=LocalGame(RankLeduc(int(name[-1]),2))
        else:
            graph=None
        self.graph=graph
        context=WitnessContext(g)
        self.context=context
        plane=context.upper(p)
        self.root_upper=plane.value(p[context.rows])
        initial_lower,_=context.loss_reply(p)
        equilibrium_upper=plane.offset+sum(max(q[:g.counts[i]])
                                         for i,q in zip(context.rows,plane.coefficients))
        self.root_bound=max(0.,equilibrium_upper-initial_lower)
        self.raw_root=shortlist(context,p,[plane.coefficients],[plane])[1]
        self.specs=operation_specs(graph)
        self.masses={} if graph is None else {
            obs:scope_mass(graph,p,obs) for _,obs_list,_,_ in self.specs for obs in obs_list}
        self.base_entropy=float(-np.sum(p[context.rows]*np.log(np.maximum(1e-20,p[context.rows]))))
        self.coeff_norm=float(np.linalg.norm(plane.coefficients-
                                  (plane.coefficients*p[context.rows]).sum(1)[:,None]))

    def weight(self, spec):
        _,scopes,_,_=spec
        return min(1.,sum(self.masses.get(obs,0.) for obs in scopes)) if scopes else 1.

    def features(self, spec):
        op,scopes,depth,budget=spec
        return [np.log1p(len(self.g.counts)),np.log1p(len(self.context.rows)),self.g.data[-1],
                 depth,budget,len(scopes),self.base_entropy,self.coeff_norm,self.weight(spec),
                 self.root_bound,*[float(op==tag) for tag in OPS]]

    def invoke(self, spec, request):
        _,scopes,depth,budget=spec
        c,p=self.context,self.p
        work=0
        requests=[]
        if not scopes:
            proposed=self.raw_root.copy()
        else:
            local=RootSearch(self.graph,p,capacity=262144,trace_limit=0)
            for obs in scopes:
                child_request=request.child(min(1.,self.masses[obs]))
                if np.isfinite(child_request.price):
                    requests.append(dict(scope=obs,price=child_request.price,
                                         threshold=child_request.threshold))
                sub=local.forest_lookup(obs)
                before=self.graph.generated_edges
                proposal,info=local.generator(sub,depth,budget)
                mask=self.g.seats==0
                local.incumbent[mask]=proposal[mask]
                work+=self.graph.generated_edges-before+info['private_histories']*info['prefix_passes']
            q=c.cfv(local.incumbent)
            _,proposed=shortlist(c,local.incumbent,[q],[],scales=(.04,))
        lower,opponent=c.loss_reply(proposed)
        upper=min(self.root_upper,c.upper(opponent).value(p[c.rows]))
        return proposed,lower,upper,work,requests


def explore(name,seed,kind,g,p):
    clock=perf_counter()
    search=Prepared(name,g,p)
    feature_rows=[search.features(spec) for spec in search.specs]
    setup=perf_counter()-clock
    oracle=PinnedOracle(g,observation=0,seat=0)
    start=oracle.loss(p)[0]
    value=oracle.equilibrium.value-start
    old_br=best_responses(p,g.data)
    rows=[]
    for spec,features in zip(search.specs,feature_rows):
        op,scopes,depth,budget=spec
        begin=perf_counter()
        proposed,lower,upper,work,_=search.invoke(spec,Request(TARGET,0.))
        deploy=strict_replacement(lower,upper)
        elapsed=perf_counter()-begin
        actual=oracle.loss(proposed)[0]
        audit=best_responses(proposed,g.data)
        continued=max(0.,oracle.equilibrium.value-actual+audit[1])
        deployed=actual if deploy else start
        assert deployed<=start+2e-9
        rows.append(dict(game=name,seed=seed,kind=kind,op=op,scopes=list(scopes),depth=depth,
                         iterations=budget,work=work,seconds=elapsed,setup_seconds=setup,
                         features=features,weight=search.weight(spec),split=SPLIT,
                         initial_loss=start,root_bound=search.root_bound,
                         raw_loss=actual,deployed_loss=deployed,raw_gain=start-actual,
                         gain=start-deployed,start_value=value,
                         initial_certificate_width=old_br[0]+old_br[1],
                         candidate_certificate_width=search.root_upper-lower,
                         relative_test_margin=lower-upper,certified=deploy,
                         continuation_loss=continued,raw_global_exploit=float(.5*audit.sum()),
                         raw_root_correction=(proposed[oracle.rows]-p[oracle.rows]).tolist(),
                         to_target=deployed<=TARGET,
                         blunder_risk=actual>=BLUNDER and actual>start+1e-10,
                         raw_root=proposed[oracle.rows].tolist()))
    return rows


def predict(rows):
    train=[r for r in rows if r['seed']!=43 and r['game'] not in (
        'leduc-r4','leduc-r5','leduc','rare-2')]
    # Intersecting groups are intentionally excluded from fitting, and each
    # held category is reported independently in the summary.
    tests=[r for r in rows if r not in train]
    x=np.asarray([r['features'] for r in train])
    def targets(r):
        sensitivity=np.zeros((5,3))
        q=np.asarray(r['raw_root_correction'])
        sensitivity[:q.shape[0],:q.shape[1]]=q
        return [r['raw_gain'],r['gain'],np.log(max(r['seconds'],1e-8)),
                r['to_target'],r['blunder_risk'],*sensitivity.ravel()]
    y=np.asarray([targets(r) for r in train])
    mean_y=y.mean(0)
    raw_solver=ridge(x,y)
    lo,hi=x.min(0),x.max(0)
    ylo,yhi=y.min(0),y.max(0)

    def solver(features):
        return np.clip(raw_solver(np.clip(features,lo,hi)),ylo,yhi)

    clock=perf_counter()
    xheld=np.array([r['features'] for r in tests])
    held=solver(xheld)
    mean=(perf_counter()-clock)/len(held)
    unguarded=raw_solver(xheld)
    for r,p,u in zip(tests,held,unguarded):
        r.update(pred_raw=float(p[0]),pred_gain=max(0.,float(p[1])),
                 pred_seconds=float(np.clip(np.exp(np.clip(p[2],-24,2.)),1e-8,1.)),
                 pred_target=float(np.clip(p[3],0,1)),pred_blunder=float(np.clip(p[4],0,1)),
                 predictor_seconds=mean,held_out=True,
                 measured_targets=targets(r),forecast_targets=p.tolist(),
                 constant_targets=mean_y.tolist(),unguarded_targets=u.tolist())
    return solver,tests


def replay(rows,out):
    groups={}
    for r in rows:
        groups.setdefault((r['game'],r['seed'],r['kind']),[]).append(r)
    for key, group in groups.items():
        initial=group[0]['initial_loss']
        for price in (0.,.01,.1,1.):
            for budget in (.001,.01,.05):
                # Enumeration is an offline exploration policy. Online, pay
                # shared features and all scores, then one selected operation.
                overhead=group[0]['setup_seconds']+sum(r['predictor_seconds'] for r in group)
                start=perf_counter()
                request=Request(TARGET,price)
                offered=[]
                for k,r in enumerate(group):
                    if r['scopes']:
                        child=request.child(r['weight'])
                        if r['weight']==0.:
                            if r['op']=='paired-expand':
                                score=r['pred_gain']
                            else:
                                score=0.
                        else:
                            local_gain=r['pred_gain']/r['weight']
                            score=r['weight']*child.surplus(local_gain,r['pred_seconds'])+(
                                request.price*r['pred_seconds'])
                            # The division preserves G when estimated gain is
                            # already measured at the root; expose local price.
                            assert child.price>=request.price
                    else:
                        score=r['pred_gain']
                    offered.append((k,score,r['pred_seconds']))
                idx=(None if group[0]['root_bound'] <= request.threshold else
                     economic_choice(offered,request,max(0.,budget-overhead)))
                overhead+=perf_counter()-start
                uniform=next((r for r in group if r['op']=='learn-2'),group[0])
                for method,chosen in (('economic',group[idx] if idx is not None else None),
                                      ('uniform',uniform)):
                    stop=chosen is None or chosen['seconds']+overhead>budget
                    write(out,dict(section='allocation',game=key[0],seed=key[1],kind=key[2],
                                   method=method,budget=budget,price=price,overhead=overhead,
                                   op=chosen['op'] if chosen else None,returned_incumbent=stop,
                                   seconds=overhead+(0. if stop else chosen['seconds']),
                                   loss=initial if stop else chosen['deployed_loss'],
                                   initial=initial,deadline_fallback=chosen is not None and stop))


def live(source, solver, out):
    """One actually executed paid block, with LPs used only after timing."""
    name,seed,kind,g,p=source
    oracle=PinnedOracle(g,observation=0,seat=0)
    initial=oracle.loss(p)[0]
    request=Request(TARGET,.01)
    deadline=.01
    for mode in ('economic','uniform'):
        start=perf_counter()
        prepared=Prepared(name,g,p)
        if mode=='economic':
            features=np.asarray([prepared.features(spec) for spec in prepared.specs])
            guesses=solver(features)
            options=[(i,max(0.,float(y[1])),float(np.exp(np.clip(y[2],-24,2.))))
                     for i,y in enumerate(guesses)]
            choice=None if prepared.root_bound<=request.threshold else economic_choice(
                options,request,max(0.,deadline-(perf_counter()-start)))
        else:
            choice=next((i for i,spec in enumerate(prepared.specs) if spec[0]=='learn-2'),0)
        requests=[]
        work=0
        unchanged=True
        raw=p
        if choice is not None and perf_counter()-start<deadline:
            raw,lower,upper,work,requests=prepared.invoke(prepared.specs[choice],request)
            unchanged=not strict_replacement(lower,upper)
        elapsed=perf_counter()-start
        unchanged=unchanged or elapsed>deadline
        loss=oracle.loss(raw)[0]
        assert unchanged or loss<=initial+2e-9
        write(out,dict(section='live',game=name,seed=seed,kind=kind,method=mode,
                       price=request.price,budget=deadline,elapsed=elapsed,initial=initial,
                       raw_loss=loss,loss=initial if unchanged else loss,
                       missed_deadline=elapsed>deadline,work=work,
                       selected=prepared.specs[choice][0] if choice is not None else None,
                       child_requests=requests,accepted=not unchanged))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg=parser.parse_args()
    name,seed,kind,g,p=next(cases())
    explore(name,seed,kind,g,p)
    traces=[]
    starts=[]
    for name,seed,kind,g,p in cases():
        if kind!='current' and name in GAMES_ORDER:
            continue
        if name.startswith('product-'):
            continue
        traces.extend(explore(name,seed,kind,g,p))
        starts.append((name,seed,kind,g,p))
        print(name,seed,kind,flush=True)
    solver,held=predict(traces)
    keys={(r['game'],r['seed'],r['kind']) for r in held}
    with gzip.open(arg.output,'wt') as out:
        for record in traces:
            write(out,dict(section='target',**record))
        replay(held,out)
        for source in starts:
            if source[:3] in keys:
                live(source,solver,out)
        tree=((3.,4.),(1.,20.))
        for reverse in (False,True):
            score,work=negamax(tree,reverse=reverse)
            exact,w1,failed=aspiration(tree,0.,.5,reverse)
            write(out,dict(section='negamax',reverse=reverse,score=score,work=work,
                           aspiration_score=exact,aspiration_work=w1,aspiration_research=failed))
        for a,b in ((0.,0.),(.6,0.),(0.,.6),(.6,.6)):
            write(out,dict(section='interaction',advantages=[a,b],
                           gain=max(0.,a+b-1.),surplus=max(0.,a+b-1.)-.04*(bool(a)+bool(b))))


if __name__=='__main__':
    main()
