"""Measured balanced, persistent and selective generic search. BSL-1.0."""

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
from negamix_nested import NestedSearch
from negamix_nested_oracle import entry_lp
from run_generic_negamix import assumptions, time_matches
from test_generic_negamix import perfect, signaling
from test_negamix_nested import changing_reach, conflicting_entries


GUARD=2e-13


def load(path):
    with gzip.open(path,'rt') as stream:
        return json.load(stream)


def lines(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(row) for row in stream]


def metric(v):
    return max(0.,float(v.sum())*5e5)


def frozen_states(game,run,cp,stages):
    algo,seed=run['optimizer'],run['seed']
    discounted=algo=='dcfr'
    w,b,f,inverse,_=features(game.observations,seed)
    regular=[r['step'] for r in run['records']]
    reference={r['step']:r for r in run['records']}
    with np.load(cp,allow_pickle=False) as archive:
        np.testing.assert_array_equal(w,archive['w'])
        np.testing.assert_array_equal(b,archive['b'])
        end=int(archive['step'])
        final=(archive['regret'].copy(),archive['average'].copy())
    marks=[(stage,min(regular[1:],key=lambda t:abs(t-end*fraction))) for stage,fraction in
           (('early',.004),('intermediate',.08),('late',.65))] if stages else []
    state=initial(game,True,f,inverse,seed,run['game'] in GAMES_ORDER[:3])
    start=0
    for stage,t in [*marks,('frozen-final',end)]:
        if stage=='frozen-final':
            state=final
        elif t>start:
            state=advance(*state,game.data,game.groups,f,inverse,True,start,t,discounted,
                          1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)[:2]
        start=t
        for i,kind in enumerate(('current','average')):
            began=perf_counter()
            for _ in range(5):
                p=readout(game,state[i],f,True,GUARD)
            batch=(perf_counter()-began)/5.
            cut=export_limits(game,f,state[i],guard=GUARD)[0]
            m=int(game.counts[0]); ri,channel=game.groups[0]
            began=perf_counter()
            for _ in range(20):
                deploy(game.observations[ri],channel,m,game.data[-1],w,b,state[i],cut)
            one=(perf_counter()-began)/20.
            np.testing.assert_allclose(metric(best_responses(p,game.data)),reference[t][f'{kind}_micro'],
                                       atol=2e-6,rtol=0.)
            yield stage,t,kind,p,batch,one


def summarize_slice(entries):
    generation=[e for e in entries if 'prefix_passes' in e]
    certificate=[e for e in entries if 'hero' in e]
    scouts=[r for r in certificate if r['scout']!='disabled']
    return dict(
        nodes=sum(r['private_histories']*r['prefix_passes'] for r in generation),
        expanded_histories=sum(r['private_histories'] for r in generation),
        chance_outcomes=sum(r['chance_outcomes'] for r in generation),
        prefix_passes=sum(r['prefix_passes'] for r in generation),
        iterations=sum(r['updates'] for r in generation),
        resumed=sum(r['iteration_start']>0 for r in generation),
        optimizer_resets=sum(r['reset'] for r in generation),
        cache_hits=sum(r['fixed_hit'] for r in certificate),
        cache_misses=sum(not r['fixed_hit'] for r in certificate),
        invalidations=sum(r['invalidated'] for r in certificate),
        accepted=sum(r['positive_step']>0. for r in certificate),
        certificates=len(certificate),
        baseline_response_passes=sum(r['inherited_response_passes'] for r in certificate),
        exact_support_passes=sum(r['exact'] for r in certificate),
        exact_contractions=sum(r['exact_contractions']+r['inherited_response_passes']
                               for r in certificate),
        scout_response_passes=sum(r['scout_support_passes'] for r in certificate),
        scout_accept=sum(r['scout']=='accept' for r in scouts),
        scout_reject=sum(r['scout']=='reject' for r in scouts),
        scout_unknown=sum(r['scout']=='unknown' for r in scouts),
        tangent_reject=sum(r['rejected_tangent'] for r in certificate),
        researches=sum(r.get('research',False) for r in generation),
        generation_seconds=sum(r['generation_seconds'] for r in generation),
        leaf_setup_seconds=sum(r['leaf_seconds'] for r in generation),
        map_setup_seconds=sum(r['map_seconds'] for r in certificate),
        certificate_seconds=sum(r['seconds'] for r in certificate),
        descendant_seconds=sum(r['seconds'] for r in certificate if r['observation']!=-1)
        +sum(r['generation_seconds']+r.get('local_setup_seconds',0.) for r in generation
             if r['observation']!=-1),
        descendant_invocations=sum(r['observation']!=-1 and not r['research'] for r in generation))


def schedule(game,p,algo,tag,operations,neural,one,train,tab,follow,key,out,local,
             nested=True,persistent=True,scouting=False,selective=False):
    base=best_responses(p,game.data)
    state=NestedSearch(game,p,optimizer=algo,scouting=scouting)
    total=state.root_setup
    previous=base
    for phase,(d,k) in enumerate(operations,1):
        start=len(state.log)
        t=perf_counter()
        result=state.run(d,k,nested=nested,persistent=persistent,selective=selective)
        step_time=perf_counter()-t
        total+=step_time
        t=perf_counter()
        actual=best_responses(result,game.data)
        evaluation=perf_counter()-t
        assert np.all(actual<=base+state.ledger+2e-13),(tag,actual,base,state.ledger)
        assert np.all(actual<=previous+state.ledger+2e-13)
        previous=actual
        entries=state.log[start:]
        stats=summarize_slice(entries)
        if key['stage'].startswith('nash'):
            assert metric(actual)<1e-6
        reached=metric(actual)
        row=dict(**key,method=tag,phase=phase,depth=d,budget=k,**stats,
                 baseline_micro=metric(base),certified_micro=reached,br_before=base.tolist(),
                 br_after=actual.tolist(),rounding_budget=state.ledger.tolist(),
                 root_setup_seconds=state.root_setup,update_seconds=step_time,
                 complete_seconds=total+neural,neural_seconds=neural,direct_single_seconds=one,
                 evaluation_seconds=evaluation,persistent_bytes=state.working_bytes)
        if train is not None:
            row['neural_training']=time_matches(train,key['step'],key['kind'],reached,total+neural,
                                                 follow[0] if follow else None)
            row['tabular_training']=time_matches(tab,key['step'],key['kind'],reached,total+neural,
                                                  follow[1] if follow else None)
        out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        for r in entries:
            local.write(json.dumps(dict(**key,method=tag,phase=phase,record=r),
                                   separators=(',',':'),allow_nan=False)+'\n')


def cases(game,p,algo,phase,suite,key,neural,one,train,tab,follow,root_rows,out,local):
    inner=lambda method,ops,**kw:schedule(game,p,algo,method,ops,neural,one,train,tab,follow,
                                          key,out,local,**kw)
    if suite=='composition':
        inner('root-local',[(2,4)],nested=False)
        inner('nested-balanced',[(2,4)])
        if root_rows is not None:
            matching=[r for r in root_rows if r['stage']==key['stage'] and r['seed']==key['seed']
                      and r['optimizer']==algo and r['kind']==key['kind'] and r['warm']
                      and r['depth']==2 and r['budget']==4 and r['method']=='symmetric']
            if matching:
                r=matching[0]
                out.write(json.dumps(dict(**key,method='pr30-root',phase=1,
                                          certified_micro=r['deployed_micro'],
                                          baseline_micro=r['baseline_micro'],
                                          complete_seconds=r['one_shot_seconds'],
                                          lp_micro=r['lp_micro']),separators=(',',':'))+'\n')
    else:
        inner('persistent',[(2,4),(2,4),(2,8)])
        inner('persistent-reset',[(2,4),(2,4),(2,8)],persistent=False)
        for k in (4,8,16):
            inner('independent-restart',[(2,k)],persistent=False)
        inner('deepening',[(1,4),(2,4),(3,4),(None,4)])
        inner('direct-full',[(None,16)])
        inner('scout-balanced',[(2,4)],scouting=True)
        inner('selective',[(2,4)],scouting=True,selective=True)
    if suite=='composition' and (key['stage'] in ('early','frozen-final')
                                  and key['seed']==0 and key['kind']=='average'):
        state=NestedSearch(game,p,optimizer=algo)
        forest=state.public.forest(-1)
        sample=state.public.successors(forest)[:2] or [forest]
        for branch in sample:
            for hero in (0,1):
                b,m,*_=state.inherit(branch,2,hero)
                if m.hero_infos.size:
                    o=entry_lp(state.public,m,b)
                    local.write(json.dumps(dict(**key,method='local-lp',phase=0,
                                               record=dict(**o,hero=hero,
                                                           observation=branch.observation,
                                                           incumbent=b.caps.sum())),
                                           separators=(',',':'),allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--game',choices=(*GAMES_ORDER,'fixtures'),required=True)
    parser.add_argument('--suite',choices=('composition','refinement'),required=True)
    parser.add_argument('--pilot',action='store_true')
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    if a.game=='fixtures':
        fixtures=[('perfect',perfect()[1]),('signaling',signaling()),
                  ('changed-reach',changing_reach()),('conflicting-entries',conflicting_entries())]
    else:
        fixtures=[(a.game,load_game(a.game))]
    with gzip.open(a.output/f'{a.game}-summary.jsonl.gz','wt') as out, \
         gzip.open(a.output/f'{a.game}-local.jsonl.gz','wt') as local:
        for name,game in fixtures:
            neutral=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
            # Compile both recursion paths before measuring.
            NestedSearch(game,neutral,scouting=True).run(2,2,nested=False)
            best_responses(neutral,game.data)
            if a.game=='fixtures':
                for algo in ('cfr+','dcfr'):
                    key=dict(game=name,optimizer=algo,seed=0,stage='fixture',step=0,kind='average')
                    cases(game,neutral,algo,0,a.suite,key,0.,0.,None,None,None,None,out,local)
                continue
            if a.suite=='composition':
                for tag,nash in assumptions(game,name):
                    for algo in ('cfr+','dcfr'):
                        key=dict(game=name,optimizer=algo,seed=0,stage=tag,step=0,kind='average')
                        cases(game,nash,algo,0,a.suite,key,0.,0.,None,None,None,None,out,local)
            training=load(a.inputs/f'{name}-raw.json.gz')
            followup=load(a.inputs/f'{name}-follows.json.gz')['training_followups']
            root_rows=lines(a.inputs/f'{name}-root.jsonl.gz')
            for n in training:
                seed,algo,tag=n['seed'],n['optimizer'],n['tag']
                if not n['neural'] or (a.pilot and seed!=0):
                    continue
                tab=next(r for r in training if not r['neural'] and r['seed']==seed and r['optimizer']==algo)
                for stage,step,kind,p,batch,one in frozen_states(game,n,a.inputs/f'{tag}.npz',not a.pilot):
                    if a.suite=='refinement' and stage in ('intermediate','late'):
                        continue
                    f=next((x['records'] for x in followup if x['optimizer']==algo and
                            x['seed']==seed and x['stage']==stage),None)
                    key=dict(game=name,optimizer=algo,seed=seed,stage=stage,kind=kind,step=step)
                    cases(game,p,algo,step,a.suite,key,batch,one,n,tab,f,root_rows,out,local)
                print(tag,flush=True)
    (a.output/f'{a.game}-memory.json').write_text(json.dumps(
        dict(max_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')


if __name__=='__main__':
    main()
