"""Price coordinated directions against PR #32's frozen probe set. BSL-1.0."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses,policy
from negamix_boundary import realization,response
from negamix_directions import blocked_ray,coordinated
from negamix_nested import NestedSearch
from negamix_nested_oracle import entry_lp
from run_negamix_nested import frozen_states,lines,load


def probe(game,p,ops,stream,reference):
    state=NestedSearch(game,p,optimizer=ops['optimizer'])
    public=state.public
    independent=best_responses(p,game.data)
    size=len(game.observations)
    for obs in range(0,size,max(1,size//12)):
        f=public.forest(obs)
        raw,_=state.generator(f,2,4)
        for hero in (0,1):
            b,m,*_=state.inherit(f,2,hero)
            if not len(m.hero_infos):
                continue
            x=realization(public,m,p,b.reach)
            z=realization(public,m,raw,b.reach)
            if np.array_equal(x,z):
                continue
            key=(ops['game'],ops['seed'],ops['optimizer'],obs,hero)
            archived=reference.pop(key)
            np.testing.assert_allclose(archived['caps'],b.caps,atol=2e-14)
            oracle=entry_lp(public,m,b)
            baseline=float(b.caps.sum())
            opportunity=None if oracle['value'] is None else baseline-oracle['value']
            original=NestedSearch(game,p,optimizer=ops['optimizer'])
            t=perf_counter()
            cert,stats=original.replace(f,2,hero,raw)
            old_seconds=perf_counter()-t
            assert np.all(best_responses(original.incumbent,game.data)<=independent+2e-13)
            np.testing.assert_allclose(stats['positive_step'],archived['accepted_step'],atol=1e-14)
            row=dict(**ops,observation=obs,hero=hero,caps=b.caps.tolist(),
                     raw_values=response(public,m,z)[0].tolist(),opportunity=opportunity,
                     oracle_seconds=oracle['seconds'],oracle_status=oracle['status'],
                     blocked=blocked_ray(public,m,p,raw,b),pr32_step=stats['positive_step'],
                     ray_gain=baseline-float(cert.values.sum()),ray_seconds=old_seconds,
                     ray_passes=stats['exact']+stats['inherited_response_passes'],
                     independent_before=independent.tolist(),coefficient_nnz=m.payoff.nnz,variants=[])
            variants=(('projected',12,1,False),('restricted',4,4,False),
                      ('restricted',8,4,False),('restricted',12,6,False),
                      ('restricted',4,4,True),('restricted',8,4,True),
                      ('restricted',12,6,True))
            for method,width,rounds,stabilized in variants:
                chosen,values,w=coordinated(public,m,p,raw,b,method,width,rounds,stabilized)
                assert np.all(values<=b.caps+3e-15)
                np.testing.assert_array_equal(values,response(
                    public,m,realization(public,m,chosen,b.reach))[0])
                exact=best_responses(chosen,game.data)
                assert np.all(exact<=independent+2e-13)
                improvement=baseline-float(values.sum())
                row['variants'].append(dict(method=method,width=width,rounds=rounds,
                                            stabilized=stabilized,caps_after=values.tolist(),
                                            global_br=exact.tolist(),gain=improvement,
                                            fraction=None if opportunity is None or opportunity<=3e-13
                                            else improvement/opportunity,**asdict(w)))
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    reference={(r['game'],r['seed'],r['optimizer'],r['observation'],r['hero']):r
               for r in lines(a.inputs/'pr32-probe.jsonl.gz')}
    with gzip.open(a.output,'wt') as stream:
        for name in ('kuhn','leduc'):
            game=load_game(name)
            neutral=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
            NestedSearch(game,neutral).run(2,2)
            for run in load(a.inputs/f'{name}-raw.json.gz'):
                if not run['neural']:
                    continue
                tag,seed,algo=run['tag'],run['seed'],run['optimizer']
                for _,step,kind,p,_,_ in frozen_states(game,run,a.inputs/f'{tag}.npz',False):
                    if kind=='average':
                        probe(game,p,dict(game=name,seed=seed,optimizer=algo,step=step),stream,reference)
                print(tag,flush=True)
    assert not reference
