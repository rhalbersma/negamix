"""Disjoint LP conflicts certify lower bounds on the edit count. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from repair_frontier import RepairOracle
from run_repair_frontier import emit
from run_residual_repair import frozen


MARGIN=5e-8


def conflict(oracle,pins,threshold):
    editable=np.setdiff1d(oracle.own,pins,assume_unique=True)
    return oracle.fixed(editable).loss>threshold+MARGIN


def shrink(oracle,pins,threshold):
    # Coarse deletion removes large irrelevant subsets before the final
    # one-row deletion pass. The result is a conflict, not a min-size proof.
    working=np.asarray(pins,dtype=int)
    width=4
    while len(working)>1:
        reduced=False
        for group in np.array_split(working,min(width,len(working))):
            remaining=np.setdiff1d(working,group,assume_unique=True)
            if len(remaining) and conflict(oracle,remaining,threshold):
                working=remaining
                reduced=True
                break
        if not reduced:
            if width>=len(working):
                break
            width=min(len(working),2*width)
    return working


def certificates(oracle,threshold,max_groups=48):
    todo=oracle.own.copy()
    proven=[]
    for _ in range(max_groups):
        if not len(todo) or not conflict(oracle,todo,threshold):
            break
        pins=shrink(oracle,todo,threshold)
        # Re-evaluate the exact restricted optimization against the
        # independent dual-support problem before publishing a conflict.
        oracle.o.rows=pins
        proof=oracle.o.solve(oracle.profile,verify=True)
        lower=oracle.eq-proof.upper
        if lower<=threshold+MARGIN:
            break
        proven.append(dict(pins=pins.tolist(),loss_lower=lower,numerical_width=proof.upper-proof.lower))
        todo=np.setdiff1d(todo,pins,assume_unique=True)
    return proven


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--absolute',type=float,nargs='+')
    parser.add_argument('--suffix',default='')
    parser.add_argument('--max-groups',type=int,default=48)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    for seed in args.seeds:
        _,p,_=frozen(g,args.checkpoints/f'factor-leduc-cfr+-{seed}-gate-0.001.pt.gz')
        with gzip.open(args.output/f'conflicts-{seed}{args.suffix}.jsonl.gz','wt') as stream:
            for seat in (0,1):
                oracle=RepairOracle(g,p,seat)
                thresholds=args.absolute or (oracle.initial*.5,oracle.initial*.1,oracle.initial*.01,1e-5,1e-6)
                for threshold in thresholds:
                    start=perf_counter()
                    times=oracle.calls
                    groups=certificates(oracle,threshold,args.max_groups)
                    emit(stream,dict(game='leduc',seed=seed,seat=seat,case='natural',target=threshold,
                         lower_edits=len(groups),groups=groups,
                         selection_seconds=perf_counter()-start,selection_lp=oracle.calls-times+3*len(groups)))
                    print(seed,seat,threshold,len(groups),flush=True)


if __name__=='__main__':
    main()
