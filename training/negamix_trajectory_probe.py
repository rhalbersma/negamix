"""Measure public-boundary decisions on sampled trajectories. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses, policy
from negamix_nested import NestedSearch
from run_negamix_nested import frozen_states,load,metric,summarize_slice


def hand(session,rng):
    game=session.game
    t=perf_counter()
    children,owners,info,chance,payoff=game.data[:5]
    h=0
    decisions=[]
    while owners[h]!=-1:
        current=children[h]
        branches=current[current>=0]
        if owners[h]==-2:
            prob=chance[branches]/chance[h]
            choice=int(rng.choice(len(branches),p=prob/prob.sum()))
        else:
            i=info[h]
            observation=int(game.groups[i,0])
            log_start=len(session.log)
            begin=perf_counter()
            result=session.run(2,4,root=observation,nested=False)
            elapsed=perf_counter()-begin
            stats=summarize_slice(session.log[log_start:])
            decisions.append(dict(observation=observation,seconds=elapsed,**stats))
            prob=result[i,:len(branches)]
            choice=int(rng.choice(len(branches),p=prob/prob.sum()))
        h=branches[choice]
    return dict(decisions=decisions,seconds=perf_counter()-t,payoff=float(payoff[h]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with gzip.open(args.output,'wt') as stream:
        for name in ('kuhn','leduc'):
            game=load_game(name)
            neutral=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
            NestedSearch(game,neutral).run(2,2)
            for run in load(args.inputs/f'{name}-raw.json.gz'):
                if not run['neural']:
                    continue
                tag,seed,algo=run['tag'],run['seed'],run['optimizer']
                for _,step,kind,p,batch,one in frozen_states(
                    game,run,args.inputs/f'{tag}.npz',False
                ):
                    if kind!='average':
                        continue
                    base=best_responses(p,game.data)
                    for reuse in (False,True):
                        session=NestedSearch(game,p,optimizer=algo)
                        rng=np.random.default_rng(seed)
                        for k in range(6):
                            if not reuse and k:
                                session=NestedSearch(game,p,optimizer=algo)
                            result=hand(session,rng)
                            verified=best_responses(session.incumbent,game.data)
                            assert np.all(verified<=base+session.ledger+2e-13)
                            stream.write(json.dumps(dict(game=name,seed=seed,optimizer=algo,step=step,
                                                     reuse=reuse,hand=k,baseline_micro=metric(base),
                                                     final_micro=metric(verified),**result),
                                              separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
