"""Numerical branch-and-bound controls and feasible repair-size tightening. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from repair_frontier import RepairOracle
from run_repair_frontier import emit, weight_deviations, ranked, GRID
from run_residual_repair import frozen


def minimize_support(o,order,target):
    # Find the smallest feasible nested prefix, then try deleting each of
    # its rows. This provides a feasible upper bound only.
    lo,hi=0,len(order)
    while hi-lo>1:
        middle=(hi+lo)//2
        if o.fixed(order[:middle]).loss<=target:
            hi=middle
        else:
            lo=middle
    current=o.fixed(order[:hi])
    tv=.5*np.abs(current.behavior-o.profile).sum(1)
    for i in sorted(current.rows,key=lambda j:tv[j]):
        reduced=o.fixed([x for x in current.rows if x!=i])
        if reduced.loss<=target:
            current=reduced
    return current


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--seconds',type=float,default=3.)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    for seed in args.seeds:
        _,p,_=frozen(g,args.checkpoints/f'factor-leduc-cfr+-{seed}-gate-0.001.pt.gz')
        archive={}
        with gzip.open(args.output/f'mip-{seed}.jsonl.gz','wt') as stream:
            for seat in (0,1):
                o=RepairOracle(g,p,seat)
                meta=dict(game='leduc',seed=seed,seat=seat,case='natural',eligible=len(o.own),
                          initial=o.initial)
                best=min((o.fixed([i]) for i in o.own),key=lambda r:r.loss)
                emit(stream,dict(**meta,method='exact_single',k=1,lower=best.loss,**o.metrics(best)))
                archive[f'{seat}/exact_single/1/0']=best.behavior
                for k in (n for n in GRID if 1<n<len(o.own)):
                    result,solver=o.mixed_integer(k,args.seconds)
                    emit(stream,dict(**meta,method='mip',k=k,solver=solver,
                                    **(o.metrics(result) if result is not None else {})))
                    if result is not None:
                        archive[f'{seat}/mip/{k}/0']=result.behavior
                    print(seed,seat,k,solver['status'],solver['bound'],flush=True)
                direction,_=weight_deviations(o)
                order=ranked(o,direction)
                for target in (o.initial*.5,o.initial*.1,o.initial*.01,1e-5,1e-6):
                    start=perf_counter()
                    calls=o.calls
                    record=minimize_support(o,order,target)
                    archive[f'{seat}/pruned/{target}/0']=record.behavior
                    emit(stream,dict(**meta,method='pruned',target=target,k=len(record.rows),
                         selection_seconds=perf_counter()-start,selection_lp=o.calls-calls,**o.metrics(record)))
                    result,solver=o.mixed_integer(len(o.own),args.seconds,target=target)
                    if result is not None:
                        archive[f'{seat}/min_edits/{target}/0']=result.behavior
                    emit(stream,dict(**meta,method='min_edits',target=target,solver=solver,
                                    **(o.metrics(result) if result is not None else {})))
                    print(seed,seat,target,len(record.rows),solver['status'],solver['bound'],flush=True)
        np.savez_compressed(args.output/f'mip-{seed}-profiles.npz',**archive)


if __name__=='__main__':
    main()
