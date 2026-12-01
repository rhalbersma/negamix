"""Adam fitting in residual-scaled readout coordinates. SPDX-License-Identifier: BSL-1.0."""

from copy import deepcopy
import argparse
from dataclasses import asdict, replace
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import policy
from run_memory_conditioning import anchors, dump, pack_evaluation
from strategic_memory import (Codec, FittingTarget, initialize_chart, read_memory, strategic)


def residual_fit(game,net,target,codec,steps=32,whiten=False):
    """Freeze the trunk. Optimize a dimensionless update of the output heads."""
    task=FittingTarget(game,target,codec,'head')
    with torch.no_grad():
        out=net(game.features,task.context)
        width=out.hidden.shape[1]
        x=np.column_stack((out.hidden.numpy(),np.ones(len(out.hidden))))
        if whiten:
            u,s,vt=np.linalg.svd(x,full_matrices=False)
            k=np.count_nonzero(s>s[0]*1e-8)
            design=u[:,:k]*np.sqrt(len(x))
            transform=vt[:k].T*(np.sqrt(len(x))/s[:k])
        else:
            design=x
            transform=np.eye(x.shape[1])
            k=x.shape[1]
    d=torch.from_numpy(design)[game.row_obs]
    goals={}
    params={}
    units={}
    decompositions={}
    mask_base=game.legal[game.row_obs]
    for key,desired in task.destination.items():
        current=getattr(out,key)[task.rows].numpy()
        residual=(desired.numpy()-current)
        mask=mask_base.copy()
        if key=='magnet':
            mask[:]=False
            mask[:,task.scale_columns]=True
        unit=max(1e-12,float(np.sqrt((residual[mask]**2).mean())))
        basis=design[game.row_obs]
        n=game.channels
        q=game.width
        if whiten:
            # Offline orthogonal representability limit by action column.
            # This diagnostic is outside the actual Adam training objective.
            numerator=0.
            for rank in range(n):
                for action in range(q):
                    chosen=mask[:,action]&(game.row_rank==rank)
                    if np.any(chosen):
                        bx=basis[chosen]
                        y=residual[chosen,action]
                        err=bx@np.linalg.lstsq(bx,y,rcond=1e-8)[0]-y
                        numerator+=float(err@err)
            decompositions[key]=np.sqrt(numerator/max(1e-24,float((residual[mask]**2).sum())))
        goals[key]=(torch.from_numpy(residual/unit),torch.from_numpy(mask))
        units[key]=unit
        params[key]=torch.zeros((k,n*q),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam(params.values(),lr=.075)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        objective=0.
        for key,z in params.items():
            dest,mask=goals[key]
            prediction=(d@z).reshape(-1,game.channels,game.width)[
                torch.arange(len(game.row_obs)),game.row_rank]
            objective+=(prediction-dest)[mask].square().mean()
        objective.backward()
        opt.step()
    with torch.no_grad():
        for key,z in params.items():
            delta=transform@z.detach().numpy()*units[key]
            h=getattr(net,key)
            h.weight.add_(torch.from_numpy(delta[:width].T))
            h.bias.add_(torch.from_numpy(delta[width]))
    return task.encoded,decompositions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    for seed in (0,42):
        with gzip.open(args.output/f'residual-adam-leduc-{seed}.jsonl.gz','wt') as stream:
            for gate,anchor,base,src in anchors(g,seed,args.checkpoints):
                if gate not in (1e-3,1e-6):
                    continue
                for codec in (Codec('global','clock'),Codec('root','root')):
                    for whiten in (False,True):
                        net=deepcopy(base)
                        initial=initialize_chart(g,net,anchor,codec)
                        current=read_memory(g,net,initial,codec,anchor.clock)
                        reference=anchor
                        observer=anchor.average
                        seconds=0.
                        for j in range(1,13):
                            tick=perf_counter()
                            target,_=strategic(g,current,17)
                            e,span=residual_fit(g,net,target,codec,32,whiten)
                            p=read_memory(g,net,e,codec,target.clock)
                            seconds+=perf_counter()-tick
                            reference=strategic(g,reference,17)[0]
                            observer=strategic(g,replace(current,average=observer),17)[0].average
                            counts=g.game.counts
                            dump(stream,dict(kind='residual-adam',game=g.name,seed=seed,gate=gate,
                                 iteration=j,steps=32,K=17,whiten=whiten,seconds=seconds,**asdict(codec),
                                 span_relative_floor=span,**pack_evaluation(g,p,target,current,True),
                                 exact_average_of_projected_trajectory=g.exploit(policy(observer,counts)),
                                 reference_avg=g.exploit(policy(reference.average,counts))))
                            current=p
                        print(seed,gate,codec,whiten,flush=True)


if __name__=='__main__':
    main()
