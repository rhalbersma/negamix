"""Comparable analytic Ivey training and adversarial budget scaling. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model, save
from cfr_optimizer import discount
from eval_search_learning import EVAL_BUDGETS, emit
from generic_neural_tree import best_responses, evaluate, forward, policy, realization
from nnue_cfr_optimizer import decode
from nnue_recovery_ivey import deployed, response_policy, value
from nnue_search_learning import SCHEDULE, Work, weights


def seat_steps(game,rival,p,r,a,mass,t,n,seat):
    own=game.game.seats==seat
    legal=game.legal[game.row_obs]
    for k in range(t+1,t+n+1):
        p[~own]=rival[~own]
        reach=forward(p,game.tree)
        q,_=evaluate(p,reach,game.tree,seat)
        gain=(q-(p*q).sum(1,keepdims=True))*legal
        a[own]=weights(k)*a[own]+realization(p,reach,game.tree)[own]
        mass=weights(k)*mass+1.
        r[own]=np.maximum(discount(k-1,SCHEDULE.alpha,1.)*r[own]+gain[own],0.)
        scores=np.maximum(discount(k,SCHEDULE.alpha,1.)*r+gain,0.)*legal
        p[own]=policy(scores,game.game.counts)[own]
    return p,r,a,mass,t+n


@torch.no_grad()
def train_ivey(game,rival,seat,seed,rounds,budget,path,stream,target,supervised=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg=dict(variant='D',width=64,init_bias=.08,seed=seed,seat=seat,
             B_train=rounds-1,method='exact-supervised' if supervised else 'one-seat-pdcfr+')
    net=model(game,cfg,True)
    own=game.game.seats==seat
    scale,mass,clock,elapsed,gen=1.,0.,0,0.,0
    exact=best_responses(rival,game.tree)[seat]
    while elapsed<budget:
        tick=perf_counter()
        if gen==0:
            p=rollout(game,net)[0]
            r,a=.1*p,np.zeros_like(p)
        else:
            p,r,a=decode(game,net,scale,mass)
        p[~own]=rival[~own]
        if supervised:
            p=response_policy(rival,game.tree,seat)
            a=realization(p,forward(p,game.tree),game.tree)
            mass=1.
        else:
            p,r,a,mass,clock=seat_steps(game,rival,p,r,a,mass,clock,rounds,seat)
        scale=max(1.,float(np.abs(r).max()))
        average=a/mass
        average[~own]=realization(p,forward(p,game.tree),game.tree)[~own]
        if not net.factor_supervised(game,p,game.targets(p),(r/scale,average)):
            raise ValueError('Ivey chart exceeds width limit')
        gen+=1
        elapsed+=perf_counter()-tick
        if supervised:
            break
    learned=deployed(game,net,rival,seat,average=True)
    attained=value(game,learned,seat)
    raw=policy(a,game.game.counts)
    raw[~own]=rival[~own]
    before_projection=value(game,raw,seat)
    emit(stream,dict(kind='ivey-training',target=target,**cfg,generation=gen,seconds=elapsed,
                     tree_passes=2*clock+4*gen+3*int(supervised),
                     critic_calls=clock,projections=gen,
                     exact_response=float(exact),learned_response=attained,teacher_average_response=before_projection,
                     gap=max(0.,float(exact)-attained)))
    save(path,net,None,cfg,dict(generation=gen,clock=clock,regret_scale=scale,
                                average_mass=mass,elapsed=elapsed,target=target))
    return net


def offense(game,network,target,seat,budgets):
    now=perf_counter()
    before=deployed(game,network,target,seat,average=network.average is not None)
    elapsed=perf_counter()-now
    p=before.copy()
    r=.1*p
    a=np.zeros_like(p)
    mass,t=0.,0
    kept=p.copy()
    tick=perf_counter()
    best=value(game,kept,seat)
    guard=perf_counter()-tick
    for b in budgets:
        if b:
            tick=perf_counter()
            p,r,a,mass,t=seat_steps(game,target,p,r,a,mass,t,b-t,seat)
            trial=policy(a,game.game.counts)
            trial[game.game.seats!=seat]=target[game.game.seats!=seat]
            elapsed+=perf_counter()-tick
            tick=perf_counter()
            outcome=value(game,trial,seat)
            if outcome>best+2e-15:
                kept,best=trial,outcome
            guard+=perf_counter()-tick
        yield b,kept.copy(),dict(seconds=elapsed+guard,verification_seconds=guard,
                                 tree_passes=2*b+2*sum(k<=b for k in budgets))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training',type=Path)
    parser.add_argument('defense',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--historical',type=Path,required=True)
    parser.add_argument('--methods',nargs='+',default=['A-0','D-16'])
    parser.add_argument('--max-eval',type=int,default=128)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    # Compile exact kernels before either player's timed budgets begin.
    warm=policy(np.ones((len(g.row_obs),g.width)),g.game.counts)
    seat_steps(g,warm,warm.copy(),.1*warm,np.zeros_like(warm),0.,0,1,0)
    g.targets(warm)
    value(g,warm,0)
    response_policy(warm,g.tree,0)
    budgets=tuple(b for b in EVAL_BUDGETS if b<=args.max_eval)
    with gzip.open(args.defense/'eval-residual-leduc-t2.jsonl.gz','rt') as f:
        costs={(r['training'],r['B_eval']):r['work'] for r in map(json.loads,f)}
    with np.load(args.defense/'eval-residual-leduc-t2-policies.npz') as policies, gzip.open(
            args.output/'adversarial.jsonl.gz','wt') as stream:
        for seed in (0,42):
            for method in args.methods:
                name=f'residual-leduc-{seed}-{method}-t2.pt'
                state=load(args.training/f'{name}.gz')
                nat=policies[f'{name}/0']
                high=max(b for b in budgets if b<=64)
                target=policies[f'{name}/{high}']
                elapsed=Work(**state['stats']['work']).seconds()
                for seat in (0,1):
                    label=f'{seed}-{method}-{seat}'
                    nround=1+state['cfg']['B_train']
                    nets={}
                    for key,rival in [('frozen',nat),('trained-enhanced',target),('supervised',nat)]:
                        independent=101+seed+101*len(nets)
                        nets[key]=train_ivey(g,rival,seat,independent,nround,elapsed,
                            args.output/f'ivey-{label}-{key}.pt.gz',stream,f'{label}/{key}',key=='supervised')
                    old=load(args.historical/f'ivey-{seed}-natural-0-damaged-{seat}.pt.gz')
                    oldnet=model(g,old['cfg'],False)
                    oldnet.load_state_dict(old['net'])
                    fixed=list(offense(g,nets['frozen'],nat,seat,budgets))
                    exact_value=best_responses(nat,g.tree)[seat]
                    for _,p,_ in offense(g,nets['supervised'],nat,seat,budgets):
                        if abs(value(g,p,seat)-exact_value)>2e-12:
                            raise ValueError('verified exact responder changed its value')
                    for b_n in budgets:
                        opponent=policies[f'{name}/{b_n}']
                        dc=costs[f'{name}.gz',b_n]
                        own=g.game.seats==seat
                        br=best_responses(opponent,g.tree)[seat]
                        series=[('fixed-target',fixed),
                                ('adaptive',offense(g,nets['frozen'],opponent,seat,budgets)),
                                ('trained-enhanced',offense(g,nets['trained-enhanced'],opponent,seat,(0,))),
                                ('historical',offense(g,oldnet,opponent,seat,(0,)))]
                        for tag,curve in series:
                            for b_i,p,cost in curve:
                                whole=opponent.copy()
                                whole[own]=p[own]
                                u=value(g,whole,seat)
                                emit(stream,dict(kind='surface',seed=seed,training=method,seat=seat,
                                    opponent_model=tag,B_N=b_n,B_I=b_i,ivey_value=u,nash_value=-u,
                                    exact_best_response=float(br),response_gap=max(0.,float(br)-u),
                                    defense=dc,offense=cost,complete_exploit=g.exploit(opponent)))
                    print(label,flush=True)


if __name__=='__main__':
    main()
