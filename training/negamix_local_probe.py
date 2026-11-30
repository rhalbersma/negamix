"""Profile branch-local scouts and cap LP ceilings independently. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import policy
from negamix_boundary import realization,response
from negamix_commitment import cone_witness,pruned_bound,scout,supports_at
from negamix_nested import NestedSearch
from negamix_nested_oracle import entry_lp
from run_negamix_nested import frozen_states,load


def probe(game,p,ops,stream):
    state=NestedSearch(game,p,optimizer=ops['optimizer'])
    public=state.public
    # Cover every Kuhn public decision and a fixed evenly spaced Leduc sample.
    size=len(game.observations)
    stride=max(1,size//12)
    for obs in range(0,size,stride):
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
            response_start=perf_counter()
            old_actions=response(public,m,x)[2]
            truth=response(public,m,z)[0]
            reference_seconds=perf_counter()-response_start
            lower=supports_at(public,m,old_actions)
            ground_safe=bool(np.all(truth<=b.caps+3e-15))
            row=dict(**ops,observation=obs,hero=hero,caps=b.caps.tolist(),
                     raw=truth.tolist(),safe=ground_safe,coef_nnz=m.payoff.nnz,
                     exact_seconds=reference_seconds,scouts=[])
            for threshold in (1e-5,1e-4,1e-3):
                start=perf_counter()
                approximation=pruned_bound(m,threshold)
                setup=perf_counter()-start
                started=perf_counter()
                d,upper,used=scout(public,m,z,b.caps,lower,approximation)
                online=perf_counter()-started
                assert d!='accept' or ground_safe
                assert d!='reject' or not ground_safe
                row['scouts'].append(dict(threshold=threshold,decision=d,setup_seconds=setup,
                                          seconds=online,passes=used,
                                          nnz=approximation[0].nnz,upper=None if upper is None else upper.tolist()))
            row['lp']=entry_lp(public,m,b)
            result=state.incumbent.copy()
            separate=NestedSearch(game,result,optimizer=ops['optimizer'])
            witness,stats=separate.replace(f,2,hero,raw)
            row['accepted_step']=stats['positive_step']
            if stats['positive_step']:
                row['any_reach_cone']=cone_witness(public,m,separate.incumbent,m,result)
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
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
                        probe(game,p,dict(game=name,seed=seed,optimizer=algo,step=step),stream)
