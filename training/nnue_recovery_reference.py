"""Matched exact and full-rank strategic trajectory controls. BSL-1.0."""

from time import perf_counter

import numpy as np
from numba import njit
import torch

from belief_bootstrap_train import model
from belief_bootstrap_net import rollout
from generic_neural_cfr import advance, features, fit, unpack
from generic_neural_tree import evaluate, forward, policy, realization, strategic_step


GUARD=2e-13


def initial_regret(game,seed):
    torch.manual_seed(seed)
    cfg=dict(variant='D',width=64,init_bias=.08)
    net=model(game,cfg,True)
    p=rollout(game,net)[0]
    return .1*p


@njit
def observer(r, tree):
    counts, seats, _=tree[-3:]
    p=policy(r,counts)
    reach=forward(p,tree)
    q0,_=evaluate(p,reach,tree,0)
    q1,_=evaluate(p,reach,tree,1)
    q=q0+q1
    instant=q-(p*q).sum(1).reshape((-1,1))
    for i in range(len(counts)):
        instant[i,counts[i]:]=0.
    return p,q,instant,reach,realization(p,reach,tree)


def reference(game,seed,horizon,record,archive,discounted=False):
    g=game.game
    _,_,design,inverse,cond=features(g.observations,seed)
    r=initial_regret(game,seed)
    avg=np.zeros_like(r)
    columns=(g.groups[:,1].max()+1)*game.width
    nr=fit(r,g.groups,design,inverse,columns)[0]
    na=fit(avg,g.groups,design,inverse,columns)[0]
    period=sorted({0,*[2**i for i in range(horizon.bit_length()) if 2**i<=horizon],horizon})
    elapsed,neural_elapsed,previous=0.,0.,0
    for step in period:
        # Compile these two signatures once outside measured block time.
        if step==0:
            advance(r,avg,g.data,g.groups,design,inverse,False,0,0,
                    discounted,1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)
            advance(nr,na,g.data,g.groups,design,inverse,True,0,0,
                    discounted,1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)
        clock=perf_counter()
        r,avg,*_=advance(r,avg,g.data,g.groups,design,inverse,False,previous,step,
                         discounted,1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)
        elapsed+=perf_counter()-clock
        clock=perf_counter()
        nr,na,error,*_=advance(nr,na,g.data,g.groups,design,inverse,True,previous,step,
                                discounted,1.5,.5,2 if discounted else 1,seed,0,0.,GUARD)
        neural_elapsed+=perf_counter()-clock
        p,q,instant,reach,weighted=observer(r,g.data)
        npolicy=policy(unpack(design@nr,g.groups,g.counts,game.width,GUARD),g.counts)
        navg=policy(unpack(design@na,g.groups,g.counts,game.width,GUARD),g.counts)
        pavg=policy(avg,g.counts)
        previous=step
        own=reach[g.data[6],g.seats]
        opponent=reach[g.data[6],1-g.seats]
        archive[f'{step}_regret']=r.copy()
        archive[f'{step}_average_realization']=avg.copy()
        archive[f'{step}_current']=p.copy()
        archive[f'{step}_average']=pavg.copy()
        archive[f'{step}_cfv']=q
        archive[f'{step}_instantaneous']=instant
        archive[f'{step}_history_reach']=reach
        archive[f'{step}_own_reach']=own
        archive[f'{step}_representative_opp_reach']=opponent
        archive[f'{step}_current_realization']=weighted
        record(dict(phase='reference',game=game.name,seed=seed,
                    method='dcfr' if discounted else 'cfr+',iteration=step,
                    traversals=5*step,optimizer_steps=0,elapsed=elapsed,
                    full_rank_elapsed=neural_elapsed,condition=cond,
                    exact=game.exploit(p),exact_average=game.exploit(pavg),
                    full_rank=game.exploit(npolicy),full_rank_average=game.exploit(navg),
                    one_step_fit_bound=float(error),
                    current_tv=float(.5*np.abs(npolicy-p).sum(1).max()),
                    average_tv=float(.5*np.abs(navg-pavg).sum(1).max()),
                    regret_relative_max=float(np.max(np.abs(unpack(
                        design@nr,g.groups,g.counts,game.width,GUARD)-r))/
                        max(1.,np.max(np.abs(r))))))


def main():
    import argparse
    import json
    from pathlib import Path
    from belief_bootstrap_game import Benchmark, GAMES_ORDER

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--horizon',type=int,default=65536)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--games',nargs='+',default=GAMES_ORDER)
    opts=parser.parse_args()
    torch.set_num_threads(1)
    opts.output.mkdir(exist_ok=True,parents=True)
    for name in opts.games:
        game=Benchmark(name)
        for seed in opts.seeds:
            archive={}
            tag=f'reference-{name}-{seed}'
            with (opts.output/f'{tag}.jsonl').open('w') as stream:
                def emit(row):
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                    stream.flush()
                reference(game,seed,opts.horizon,emit,archive)
            np.savez_compressed(opts.output/f'{tag}.npz',**archive)
            print(tag,flush=True)


if __name__=='__main__':
    main()
