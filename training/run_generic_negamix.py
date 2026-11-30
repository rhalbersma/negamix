"""Frozen depth/iteration and training comparisons. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_cfr import advance, deploy, export_limits, features, initial, readout
from generic_neural_tree import best_responses, policy
from generic_negamix import (asymmetric, cached_profile, certify, bounded_certificate, compress_response, coordinated,
                             prefix, proposal, response_map)
from generic_negamix_oracle import restricted_lp
from negamix_followup import continuation
from test_generic_negamix import signaling, perfect
from standard_leduc_spectral import behavior, solve
from strategic_acceleration import GameChart


BUDGETS = (1, 4, 16, 64, 256)
GUARD = 2e-13


def gains(p, game):
    return best_responses(p,game.data)


def score(p,game):
    return max(0.,float(gains(p,game).sum())*.5e6)


def states(game, run, path, stages):
    algo, seed, name=run['optimizer'],run['seed'],run['game']
    discounted=algo=='dcfr'
    w,b,f,inverse,_=features(game.observations,seed)
    with np.load(path,allow_pickle=False) as cp:
        heads = (cp['regret'].copy(),cp['average'].copy())
        np.testing.assert_array_equal(cp['w'],w)
        end=int(cp['step'])
    regular = [r['step'] for r in run['records']]
    marks = [(tag,min(regular[1:],key=lambda t:abs(t-end*ratio))) for tag,ratio in
             (('early',.004),('intermediate',.08),('late',.65))] if stages else []
    state=initial(game,True,f,inverse,seed,name in GAMES_ORDER[:3])
    tab_state=initial(game,False,f,inverse,seed,name in GAMES_ORDER[:3])
    start=0
    for stage,t in [*marks,('frozen-final',end)]:
        if stage=='frozen-final':
            state=heads
        elif t>start:
            state=advance(*state,game.data,game.groups,f,inverse,True,start,t,discounted,
                          1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)[:2]
        fixed_followup=None
        if stages:
            tab_state=advance(*tab_state,game.data,game.groups,f,inverse,False,start,t,discounted,
                              1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)[:2]
            fixed_followup=[continuation(game,st,f,inverse,seed,algo,t,neural,GUARD)
                            for neural,st in ((True,state),(False,tab_state))]
        start=t
        for index,kind in enumerate(('current','average')):
            began=perf_counter()
            for _ in range(5):
                p=readout(game,state[index],f,True,GUARD)
            neural=(perf_counter()-began)/5.
            cut=export_limits(game,f,state[index],guard=GUARD)[0]
            m=int(game.counts[0]); ri,channel=game.groups[0]
            t0=perf_counter()
            for _ in range(30):
                deploy(game.observations[ri],channel,m,game.data[-1],w,b,state[index],cut)
            one=(perf_counter()-t0)/30.
            target=next(r[f'{kind}_micro'] for r in run['records'] if r['step']==t)
            np.testing.assert_allclose(score(p,game),target,rtol=0.,atol=2e-6)
            yield stage,t,kind,p,neural,one,fixed_followup


def assumptions(game, name):
    if name in GAMES_ORDER[:3]:
        x=np.ones(len(game.counts) * game.data[-1]).reshape(len(game.counts),-1)
        if name=='perturbed':
            x[:]=[1,3,3]
        return [('nash',policy(x,game.counts))]
    if name=='kuhn':
        from spectral_control import kuhn_face
        answers=[]
        for alpha in (.02,.1,.25):
            strategic=kuhn_face(alpha)[0]
            p=np.zeros((len(game.counts),game.data[-1]))
            for i,(h,r) in enumerate(game.groups):
                p[i]=[1.-strategic[h,r],strategic[h,r]]
            answers.append((f'nash-bluff-{alpha:.3f}',p))
        return answers
    if name=='leduc':
        chart=GameChart('leduc',include_face=False)
        eq=behavior(chart.game,solve(chart.game),chart.neutral_tree)
        p=np.array([eq[chart.game.ids[g],r,:game.data[-1]] for g,r in game.groups])
        return [('nash',p)]
    return []


def time_matches(run,step,kind,target,inference,follow=None):
    if run is None:
        return None
    history=[a for a in run['records'] if a['step']>=step]
    origin=history[0]['train_seconds'] if history else None
    local=(follow or [])
    combined={}
    if history:
        for record in history:
            combined[record['step']]=dict(record,train_seconds=record['train_seconds']-origin)
    for record in local:
        combined[record['step']]=record
    if local:
        last=local[-1]
        combined={t:r for t,r in combined.items()
                  if t<=last['step'] or r['train_seconds']>=last['train_seconds']}
    r=[combined[t] for t in sorted(combined)]
    if not r:
        return None
    before=r[0]
    after=next((x for x in r if x[f'{kind}_micro']<=target+2e-6),None)
    matched=[x for x in r if x['train_seconds']<=inference]
    final=matched[-1]
    return dict(censored=after is None,matched_micro=final[f'{kind}_micro'],
                matched_updates=final['step']-before['step'],
                additional_updates=None if after is None else after['step']-before['step'],
                additional_seconds=None if after is None else after['train_seconds'],
                total_multiplier=None if after is None or not origin else
                (origin+after['train_seconds'])/origin)


def experiment(game,name,blueprint,algo,seed,stage,step,kind,neural,one,run,tab,
               stream,controls,pilot=False,follow=None,fast=False):
    base=gains(blueprint,game)
    quality=max(0.,float(base.sum())*.5e6)
    if stage.startswith('nash'):
        assert quality<1e-6,(name,stage,quality)
    setup_started=perf_counter()
    full=prefix(game,None,fast=fast)
    fixed=cached_profile(game,blueprint,full)
    profile_seconds=perf_counter()-setup_started
    all_depths=(1,2,4,None) if name not in GAMES_ORDER[:3] else (1,None)
    for d in all_depths:
        prepared=perf_counter()
        layout=full if d is None else prefix(game,d,fast=fast)
        layout_seconds=perf_counter()-prepared
        if d is not None and layout.depth==full.depth:
            continue
        models=[response_map(game,layout,blueprint,h,fast=fast) for h in (0,1)]
        map_seconds=sum(m.seconds for m in models)
        reference=[restricted_lp(game,m) for m in models] if not pilot or d is None else []
        controls.append(dict(game=name,optimizer=algo,seed=seed,stage=stage,kind=kind,step=step,
                             depth=layout.depth,full_depth=d is None,
                             baseline_micro=quality,blueprint_seconds=neural,direct_single_seconds=one,
                             profile_setup_seconds=profile_seconds,response_setup_seconds=map_seconds,topology_seconds=layout_seconds,
                             cached_profile_bytes=fixed.nbytes,map_nonzeros=[int(m.payoff.nnz) for m in models],
                             map_bytes=[m.payoff.data.nbytes+m.payoff.indices.nbytes
                                        +m.payoff.indptr.nbytes for m in models],
                             map_versions=[m.version for m in models],
                             lp_values=[r[0] for r in reference],lp_seconds=sum(r[1] for r in reference),
                             lp_statuses=[r[2] for r in reference]))
        bound_specs=[]
        if pilot:
            for model in models:
                by_floor=[]
                for floor in (1e-4,1e-3,1e-2):
                    t0=perf_counter()
                    spec=compress_response(model,floor)
                    by_floor.append((floor,spec,perf_counter()-t0))
                bound_specs.append(by_floor)
        map_seconds+=layout_seconds
        for warm in (True,False) if pilot or stage in ('frozen-final','early') else (True,):
            for budget in ((1,16) if pilot else BUDGETS):
                t0=perf_counter()
                current,average,traversals=proposal(game,layout,blueprint,fixed,budget,algo,warm)
                optimize_seconds=perf_counter()-t0
                candidate=average
                record(game,name,algo,seed,stage,step,kind,layout,d,budget,warm,'symmetric',base,
                       blueprint,candidate,current,neural,profile_seconds,map_seconds,optimize_seconds,
                       traversals,0,models,reference,run,tab,stream,bound_specs,follow=follow,fast=fast)
        if pilot or stage in ('early','frozen-final'):
            for budget in (1,4,16):
                started=perf_counter()
                candidate=blueprint.copy()
                support_passes=0
                for hero in (0,1):
                    p,calls=coordinated(game,models[hero],blueprint,budget)
                    support_passes+=calls
                    candidate[models[hero].rows]=p[models[hero].rows]
                seconds=perf_counter()-started
                record(game,name,algo,seed,stage,step,kind,layout,d,budget,True,'coordinated',base,
                       blueprint,candidate,candidate,neural,profile_seconds,map_seconds,seconds,
                       0,0,models,reference,run,tab,stream,bound_specs,internal_support_passes=support_passes,follow=follow,fast=fast)
        if pilot and game.seats[layout.live].size and d in (1,2,None):
            for budget in (1,4,16):
                started=perf_counter()
                candidate=blueprint.copy()
                for hero in (0,1):
                    p=asymmetric(game,layout,full,models[hero],blueprint,budget,algo=='dcfr',True)
                    candidate[models[hero].rows]=p[models[hero].rows]
                seconds=perf_counter()-started
                record(game,name,algo,seed,stage,step,kind,layout,d,budget,True,'asymmetric',base,
                       blueprint,candidate,candidate,neural,profile_seconds,map_seconds,seconds,
                       0,budget*sum(bool(len(m.rows)) for m in models),models,reference,
                       run,tab,stream,bound_specs,follow=follow,fast=fast)


def record(game,name,algo,seed,stage,step,kind,layout,d,budget,warm,mechanism,base,
           blueprint,candidate,current,neural,profile_seconds,map_seconds,optimize_seconds,
           traversals,full_passes,models,reference,run,tab,stream,bounds,internal_support_passes=0,follow=None,fast=False):
    start=perf_counter()
    deployed=blueprint.copy()
    fractions, certificates, bound_results = [],[],[]
    for hero in (0,1):
        replacement,fraction,calls,before,after=certify(game,models[hero],blueprint,candidate,intersect=fast)
        deployed[models[hero].rows]=replacement[models[hero].rows]
        fractions.append(fraction)
        certificates.append(dict(value_before=before,value_after=after,support_passes=calls))
    certification=perf_counter()-start
    evaluation_started=perf_counter()
    actual=gains(deployed,game)
    assert np.max(actual-base)<=3e-13,(name,stage,layout.depth,actual,base)
    if stage.startswith('nash'):
        assert max(0.,actual.sum())<2e-12
    raw=gains(candidate,game)
    raw_current=gains(current,game)
    evaluation=perf_counter()-evaluation_started
    if bounds:
        for i,m in enumerate(models):
            for floor,spec,prep in bounds[i]:
                start=perf_counter()
                accepted,lower,upper,nnz,error=bounded_certificate(game,m,blueprint,candidate,spec)
                seconds=perf_counter()-start
                independently_safe=bool(raw[1-i]<=base[1-i]+2e-14)
                assert not accepted or independently_safe
                bound_results.append(dict(hero=i,floor=floor,accepted=accepted,
                                          independently_safe=independently_safe,lower=lower,upper=upper,
                                          nonzeros=nnz,error=error,seconds=seconds,setup_seconds=prep))
    s=lambda v:max(0.,float(np.sum(v)))*.5e6
    elapsed=neural+optimize_seconds+certification
    one_shot=elapsed+profile_seconds+map_seconds
    e0,after=s(base),s(actual)
    lp=None if not reference or any(r[0] is None for r in reference) else s([r[0] for r in reference])
    row=dict(game=name,optimizer=algo,seed=seed,stage=stage,step=step,kind=kind,
             depth=layout.depth,full_depth=d is None,budget=budget,warm=warm,method=mechanism,
             baseline_micro=e0,candidate_micro=s(raw),candidate_current_micro=s(raw_current),
             deployed_micro=after,lp_micro=lp,
             fraction_of_oracle=None if lp is None or e0-lp<=1e-5 else (e0-after)/(e0-lp),
             fractions=fractions,br_before=base.tolist(),br_after=actual.tolist(),certificates=certificates,
             empirical_eval_seconds=evaluation,certification_seconds=certification,
             search_seconds=optimize_seconds,neural_seconds=neural,setup_seconds=profile_seconds+map_seconds,
             online_seconds=elapsed,one_shot_seconds=one_shot,prefix_histories=len(layout.nodes),
             expanded_strategic_histories=int(np.sum(layout.kinds>=0)),cutoff_histories=layout.cut,
             exact_chance_outcomes=layout.events,neural_observations=0 if neural==0. else len(game.observations),
             prefix_seat_traversals=traversals,unrestricted_candidate_traversals=full_passes,
             fast_cache=fast,nrows=len(layout.live),internal_support_passes=internal_support_passes,bound_checks=bound_results,
             neural_training=time_matches(run,step,kind,after,one_shot,follow[0] if follow else None),
             tabular_training=time_matches(tab,step,kind,after,one_shot,follow[1] if follow else None),
             neural_amortized_training=time_matches(run,step,kind,after,elapsed,follow[0] if follow else None),
             tabular_amortized_training=time_matches(tab,step,kind,after,elapsed,follow[1] if follow else None))
    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--fast',action='store_true')
    parser.add_argument('--game',choices=(*GAMES_ORDER,'fixtures'),required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    controls=[]
    followups=[]
    with gzip.open(args.output/f'{args.game}-search.jsonl.gz','wt') as stream:
        if args.game=='fixtures':
            for name,game in [('signaling',signaling()),('perfect',perfect()[1])]:
                p=policy(np.ones((len(game.counts),game.data[-1])),game.counts)
                experiment(game,name,p,'cfr+',0,'uniform',0,'average',0.,0.,None,None,
                           stream,controls,True)
        else:
            game=load_game(args.game)
            with gzip.open(args.inputs/f'{args.game}-raw.json.gz','rt') as s:
                candidates=json.load(s)
            for tag,p in assumptions(game,args.game):
                for algo in ('cfr+','dcfr'):
                    experiment(game,args.game,p,algo,0,tag,0,'average',0.,0.,None,None,
                               stream,controls,args.pilot,fast=args.fast)
            for run in candidates:
                if not run['neural'] or (args.pilot and run['seed']!=0):
                    continue
                tag,seed,algo=run['tag'],run['seed'],run['optimizer']
                tab=next(r for r in candidates if not r['neural'] and r['seed']==seed and r['optimizer']==algo)
                for stage,step,kind,p,neural,one,follow in states(game,run,args.inputs/f'{tag}.npz',not args.pilot):
                    if follow and kind=='current':
                        followups.append(dict(seed=seed,optimizer=algo,stage=stage,records=follow))
                    experiment(game,args.game,p,algo,seed,stage,step,kind,neural,one,
                               run,tab,stream,controls,args.pilot,follow,fast=args.fast)
                print(tag,flush=True)
    with gzip.open(args.output/f'{args.game}-controls.json.gz','wt') as stream:
        json.dump(dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       controls=controls,training_followups=followups),stream,separators=(',',':'),allow_nan=False)


if __name__=='__main__':
    main()
