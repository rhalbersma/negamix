"""Small grouped localization, charged hybrid and Ivey checks. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import load, model
from generic_neural_tree import best_responses
from nnue_recovery_ivey import deployed, value
from residual_repair import greedy, uniform
from run_repair_ivey import fit, response_curve
from run_repair_frontier import emit
from run_residual_repair import frozen


def groups(raw):
    for file in sorted(raw.glob('*.jsonl.gz')):
        with gzip.open(file,'rt') as stream:
            for line in stream:
                row=json.loads(line)
                if row.get('method')!='row_signals':
                    continue
                q=row['signals']
                x=np.log(np.column_stack((q['cfv_pressure'],q['instant_regret'],
                                          q['reach_weighted'],row['reach']))+1e-12)
                y=np.maximum(0.,q['single_optimal'])
                yield row['case'],row['seed'],row['seat'],x,y


def localization(raw,stream):
    data=list(groups(raw))
    artificial={'local-0','descendant-0','distributed-0','coupled-0'}
    for family,seed,seat,x,y in data:
        if family not in artificial|{'natural'} or np.max(y)<=1e-10:
            continue
        training=[(a,b) for c,s,_,a,b in data if c in artificial and c!=family and s!=seed]
        a=np.concatenate([r[0] for r in training])
        b=np.concatenate([r[1] for r in training])
        center=a.mean(axis=0)
        scale=np.maximum(a.std(axis=0),1e-12)
        a=(a-center)/scale
        px=np.column_stack((np.ones(len(a)),a))
        label=np.log1p(1e6*b)
        coef=np.linalg.solve(px.T@px+5.*np.eye(px.shape[1]),px.T@label)
        forecast=np.column_stack((np.ones(len(x)),(x-center)/scale))@coef
        for tag,score in [('cfv',x[:,0]),('regret',x[:,1]),('reach_cfv',x[:,2]),('ridge',forecast)]:
            k=8
            order=np.argsort(-score,kind='stable')
            top=np.argsort(-y,kind='stable')[:k]
            selected=order[:k]
            emit(stream,dict(kind='localization',test_family=family,seed=seed,seat=seat,
                            method=tag,recall=len(set(selected)&set(top))/k,
                            weighted_capture=float(y[selected].sum()/max(y[top].sum(),1e-20)),
                            best_row_rank=int(np.flatnonzero(order==np.argmax(y))[0])+1,
                            evidence='gains from independent fixed-row LP; whole opposite seed and disjoint family'))


def combined(game,d):
    own=game.game.seats
    p=d[0].copy()
    p[own==1]=d[1][own==1]
    return p


def check_ivey(game,anchor,champion,seed,kind,iveys,output,stream):
    for seat in (0,1):
        itm=load(iveys/f'ivey-{seed}-natural-0-damaged-{seat}.pt.gz')
        net=model(game,itm['cfg'],False)
        net.load_state_dict(itm['net'])
        static=deployed(game,net,anchor,seat)
        active=deployed(game,net,champion,seat)
        k=game.game.seats==seat
        fixed=champion.copy()
        fixed[k]=static[k]
        goal=best_responses(champion,game.tree)[seat]
        start=dict(kind='adversarial',seed=seed,seat=seat,profile=kind,exact=goal)
        for tag,p in [('fixed-target',fixed),('changed-context',active)]:
            v=value(game,p,seat)
            emit(stream,dict(**start,method=tag,budget=0,value=v,gap=max(0.,goal-v)))
        for budget,p,time in response_curve(game,active,seat):
            v=value(game,p,seat)
            emit(stream,dict(**start,method='adaptive-offense',budget=budget,value=v,
                            gap=max(0.,goal-v),offense_seconds=time))
        if kind=='one-micro':
            trained,_=fit(game,champion,73,f'frontier-ivey-{seed}-{kind}-{seat}',output,128)
            v=value(game,deployed(game,trained,champion,seat),seat)
            emit(stream,dict(**start,method='independent-refit',budget=0,value=v,gap=max(0.,goal-v)))


def hybrid(game,p,seed,name,inference,stream):
    start=game.exploit(p)
    for optimizer in ('cfr+','pdcfr+'):
        for method in ('uniform','pilot-then-uniform'):
            cost=0.
            p0=p
            pilot=None
            if method=='pilot-then-uniform':
                for effort,_,repaired,work,_ in greedy(game,p,'row',seed=seed):
                    pilot=work
                    if effort==8:
                        p0=repaired
                        break
                cost=pilot['seconds']
            for budget,_,deployed_p,work,_ in uniform(game,p0,optimizer):
                emit(stream,dict(kind='hybrid',seed=seed,case=name,method=method,optimizer=optimizer,
                    initial=start,budget=budget,exploit=game.exploit(deployed_p),
                    seconds=inference+cost+work['seconds'],unproductive_pilot=cost,
                    tree_passes=work['tree_passes']+(pilot['tree_passes'] if pilot else 0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--iveys',type=Path,required=True)
    parser.add_argument('--overlays',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    with gzip.open(args.output/'localization.jsonl.gz','wt') as stream:
        localization(args.input/'raw',stream)
    for seed in (0,42):
        _,p,inference=frozen(g,args.checkpoints/f'factor-leduc-cfr+-{seed}-gate-0.001.pt.gz')
        if seed==0:
            # Warm JIT once outside all compared budgets.
            list(uniform(g,p,'cfr+',budgets=(1,)))
            list(greedy(g,p,'row',seed=seed))
        with np.load(args.input/'raw'/f'natural-{seed}-profiles.npz') as replay, np.load(
                args.input/'mip'/f'mip-{seed}-profiles.npz') as sparse, np.load(
                args.overlays/f'leduc-{seed}-policies.npz') as old, gzip.open(
                args.output/f'checks-{seed}.jsonl.gz','wt') as stream:
            hybrid(g,p,seed,'natural',inference,stream)
            hybrid(g,old['local-0/damaged'],seed,'local-0',inference,stream)
            for tag,profiles in (
                ('row-32',[replay[f'{s}/reweighted_l1/32/0'] for s in (0,1)]),
                ('one-micro',[sparse[f'{s}/pruned/{1e-6}/0'] for s in (0,1)]),
            ):
                check_ivey(g,p,combined(g,profiles),seed,tag,args.iveys,args.output,stream)


if __name__=='__main__':
    main()
