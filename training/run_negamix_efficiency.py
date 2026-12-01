"""Measure four efficiency ablations without changing the frozen strategy. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

import generic_leduc_games as adapters
from generic_neural_tree import best_responses,policy
from negamix_incremental_search import IncrementalSearch
from negamix_trajectory_probe import hand
from run_generic_negamix import assumptions,time_matches
from run_negamix_nested import frozen_states,lines,load,metric,summarize_slice
from test_generic_negamix import perfect,signaling


METHODS=(('unchanged',False,False),('directions',False,True),
         ('blocks',True,False),('combined',True,True))


def initialize(name):
    compiled=adapters.compile_tree
    timings={}

    def timed(*args,**kwargs):
        now=perf_counter()
        value=compiled(*args,**kwargs)
        timings['compile_seconds']=perf_counter()-now
        return value

    start=perf_counter()
    adapters.compile_tree=timed
    try:
        g=adapters.load_game(name)
    finally:
        adapters.compile_tree=compiled
    timings.update(load_seconds=perf_counter()-start,explicit_histories=len(g.data[1]),
                   topology_array_bytes=sum(x.nbytes for x in g.data if isinstance(x,np.ndarray)))
    return g,timings


def study(game,blueprint,key,neural,one,training,tabular,follow,refs,output,hands):
    baseline=best_responses(blueprint,game.data)
    order=np.random.default_rng(key['seed']+key['step']).permutation(len(METHODS))
    for k in order:
        mode,blocks,directions=METHODS[k]
        phase_setup=perf_counter()
        s=IncrementalSearch(game,blueprint,optimizer=key['optimizer'],
                            incremental=blocks,directions=directions)
        elapsed=perf_counter()-phase_setup
        prior=baseline
        for phase in (1,2):
            start=len(s.log)
            before_work=dict(s.books.work) if s.books else {}
            clock=perf_counter()
            result=s.run(2,4)
            search_seconds=perf_counter()-clock
            elapsed+=search_seconds
            clock=perf_counter()
            score=best_responses(result,game.data)
            evaluation=perf_counter()-clock
            assert np.all(score<=prior+s.ledger+2e-13)
            assert np.all(score<=baseline+s.ledger+2e-13)
            prior=score
            if key['stage'].startswith('nash'):
                assert metric(score)<1e-6
            log=s.log[start:]
            stats=summarize_slice(log)
            full=sum(len(s.public.forest(r['observation']).nodes)
                     for r in log if 'hero' in r and not r['fixed_hit'])
            book={k:s.books.work[k]-before_work[k] for k in before_work} if s.books else {}
            row=dict(**key,method=mode,phase=phase,baseline_micro=metric(baseline),
                     exploit_micro=metric(score),br_before=baseline.tolist(),br_after=score.tolist(),
                     independent_seconds=evaluation,complete_seconds=neural+elapsed,
                     update_seconds=search_seconds,blueprint_seconds=neural,single_seconds=one,
                     root_setup=s.root_setup,full_layout_rows=sum(len(v[1]) for v in s.layouts.values()),
                     memory_bytes=s.working_bytes,blocks=book,
                     assembled_histories=book.get('history_visits',full),
                     old_full_history_work=full,
                     directional_solves=sum(r.get('direction_lp_calls',0) for r in log),
                     directional_responses=sum(r.get('direction_responses',0) for r in log),
                     directional_seconds=sum(r.get('direction_seconds',0.)
                                             +r.get('direction_gate_seconds',0.) for r in log),
                     **stats)
            if training is not None:
                row['neural_train']=time_matches(training,key['step'],key['kind'],metric(score),
                                                neural+elapsed,follow[0] if follow else None)
                row['tabular_train']=time_matches(tabular,key['step'],key['kind'],metric(score),
                                                  neural+elapsed,follow[1] if follow else None)
                row['reference']=refs
            output.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        if hands is not None and key['stage']=='frozen-final' and key['kind']=='average' \
                and key['game'] in ('kuhn','leduc'):
            s=IncrementalSearch(game,blueprint,optimizer=key['optimizer'],
                                incremental=blocks,directions=directions)
            rng=np.random.default_rng(key['seed'])
            for i in range(4):
                outcome=hand(s,rng)
                br=best_responses(s.incumbent,game.data)
                assert np.all(br<=baseline+s.ledger+2e-13)
                hands.write(json.dumps(dict(**key,method=mode,hand=i,exploit_micro=metric(br),
                                            persistent_bytes=s.working_bytes,**outcome),
                                       separators=(',',':'),allow_nan=False)+'\n')


def lookup(inputs,game):
    all_refs={}
    configs={'pr30':lambda r:r['method']=='symmetric' and r['depth']==2 and
                               r['budget']==4 and r['warm'],
             'pr31':lambda r:r['method']=='nested-balanced',
             'pr32':lambda r:r['method']=='selective'}
    for label,check in configs.items():
        for r in lines(inputs/f'{game}-{label}.jsonl.gz'):
            if check(r):
                key=tuple(r[k] for k in ('optimizer','seed','stage','kind'))
                all_refs.setdefault(key,{})[label]=dict(
                    micro=r.get('deployed_micro',r.get('certified_micro')),seconds=r['one_shot_seconds']
                    if label=='pr30' else r['complete_seconds'],lp_micro=r.get('lp_micro'))
    return all_refs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--game',choices=(*adapters.GAMES_ORDER,'fixtures'),required=True)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    times={}
    if a.game=='fixtures':
        fixtures=[('perfect',perfect()[1]),('signaling',signaling())]
    else:
        game,times=initialize(a.game)
        fixtures=[(a.game,game)]
    with gzip.open(a.output/f'{a.game}-policy.jsonl.gz','wt') as output, \
         gzip.open(a.output/f'{a.game}-hands.jsonl.gz','wt') as hands:
        for name,game in fixtures:
            neutral=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
            IncrementalSearch(game,neutral).run(2,2)
            IncrementalSearch(game,neutral,incremental=False,directions=False).run(2,2)
            if a.game=='fixtures':
                key=dict(game=name,optimizer='cfr+',seed=0,stage='fixture',step=0,kind='average')
                study(game,neutral,key,0.,0.,None,None,None,None,output,None)
                continue
            for tag,p in assumptions(game,name):
                for algo in ('cfr+','dcfr'):
                    key=dict(game=name,optimizer=algo,seed=0,stage=tag,step=0,kind='average')
                    study(game,p,key,0.,0.,None,None,None,None,output,None)
            archived=load(a.inputs/f'{name}-raw.json.gz')
            followup=load(a.inputs/f'{name}-follows.json.gz')['training_followups']
            references=lookup(a.inputs,name)
            for n in archived:
                seed,algo,tag=n['seed'],n['optimizer'],n['tag']
                if not n['neural']:
                    continue
                tab=next(r for r in archived if not r['neural'] and r['seed']==seed and r['optimizer']==algo)
                for stage,step,kind,p,batch,one in frozen_states(
                    game,n,a.inputs/f'{tag}.npz',seed==0
                ):
                    f=next((x['records'] for x in followup if x['optimizer']==algo and
                            x['seed']==seed and x['stage']==stage),None)
                    key=dict(game=name,optimizer=algo,seed=seed,stage=stage,kind=kind,step=step)
                    study(game,p,key,batch,one,n,tab,f,references.get((algo,seed,stage,kind),{}),
                          output,hands)
                print(tag,flush=True)
    times['max_process_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (a.output/f'{a.game}-topology.json').write_text(json.dumps(times)+'\n')


if __name__=='__main__':
    main()
