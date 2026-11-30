"""Measure support-intersection versus binary realization line searches. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy
from generic_negamix import cached_profile, certify, prefix, proposal, response_map
from run_generic_negamix import states


def probe(inputs, output):
    with gzip.open(output,'wt') as stream:
        for name in GAMES_ORDER:
            game=load_game(name)
            with gzip.open(inputs/f'{name}-raw.json.gz','rt') as source:
                history=json.load(source)
            for run in history:
                if not run['neural'] or run['seed']!=0:
                    continue
                tag=run['tag']
                for _,step,kind,p,_,_,_ in states(game,run,inputs/f'{tag}.npz',False):
                    for depth in (1,2,None):
                        layout=prefix(game,depth)
                        blueprint=cached_profile(game,p)
                        models=[response_map(game,layout,p,hero) for hero in (0,1)]
                        for k in (4,16,64):
                            out=proposal(game,layout,p,blueprint,k,run['optimizer'],True)[1]
                            for hero,model in enumerate(models):
                                if not len(model.rows):
                                    continue
                                values=[]
                                for intersect in (False,True):
                                    times=[]
                                    for _ in range(3):
                                        t=perf_counter()
                                        result,fraction,calls,before,after=certify(
                                            game,model,p,out,intersect=intersect)
                                        times.append(perf_counter()-t)
                                    actual=best_responses(result,game.data)[1-hero]
                                    np.testing.assert_allclose(actual,after,atol=2e-14,rtol=0.)
                                    assert actual<=before+2e-14
                                    values.append(dict(intersect=intersect,fraction=fraction,
                                                       support_calls=calls,before=before,
                                                       after=after,seconds=median(times)))
                                assert values[1]['after']<=values[0]['after']+1e-10,(name,tag,kind,depth,hero,k,values)
                                row=dict(game=name,optimizer=run['optimizer'],step=step,kind=kind,
                                         depth=layout.depth,hero=hero,budget=k,values=values)
                                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    probe(args.inputs,args.output)
