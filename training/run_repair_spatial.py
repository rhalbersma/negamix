"""Archived implicit search on the calibrated trajectories. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from negamix_throughput import LocalGame
from pinned_root_controller import Controller, RootSearch
from run_residual_repair import Evaluator, cases, write


class MeasuredSearch(RootSearch):
    def __init__(self,*args,**kwargs):
        self.prefix_visits=0
        self.prefix_passes=0
        self.certifications=0
        self.contractions=0
        self.proposal=None
        super().__init__(*args,**kwargs)

    def generator(self, forest, depth, budget):
        raw,evidence=super().generator(forest,depth,budget)
        on=np.any(raw!=self.incumbent,axis=1)
        if self.proposal is not None:
            self.proposal[on]=raw[on]
        self.prefix_passes+=evidence['prefix_passes']
        self.prefix_visits+=evidence['prefix_passes']*evidence['private_histories']
        return raw,evidence

    def replace(self,*args,**kwargs):
        proof,stats=super().replace(*args,**kwargs)
        self.certifications+=1
        self.contractions+=stats.get('exact_contractions',0)+stats.get('inherited_response_passes',0)
        return proof,stats


def series(game,p,kind,depth,trace=False):
    if trace:
        tracemalloc.start()
    start=perf_counter()
    implicit=LocalGame(game.name)
    if not np.array_equal(implicit.groups,game.game.groups):
        raise ValueError('implicit and exact policy coordinates differ')
    search=MeasuredSearch(implicit,p,capacity=2**20,scouting=True,warm=True)
    control=Controller(search) if kind=='root-adaptive' else None
    work=perf_counter()-start
    previous=0
    for effort in (1,2,4,8):
        start=perf_counter()
        search.proposal=search.incumbent.copy()
        operation=None
        if control is not None:
            operation=control.step(effort-previous)
            profile=search.incumbent.copy()
        else:
            profile=search.run(depth,effort-previous,nested=(kind!='root-fixed'),
                               selective=kind=='recursive-selective')
        work+=perf_counter()-start
        previous=effort
        yield effort,search.proposal.copy(),profile,dict(
            seconds=work,root_setup=search.root_setup,prefix_visits=search.prefix_visits,
            prefix_passes=search.prefix_passes,successor_edges=search.public.generated_edges,
            certificate_attempts=search.certifications,response_contractions=search.contractions,
            leaf_edges=search.work.leaf_edges,map_edges=search.work.map_edges,
            optimizer_budget=effort,retained_bytes=search.working_bytes,
            peak_traced_bytes=tracemalloc.get_traced_memory()[1] if trace else None,
            online_lp=0,controller=operation,cap_excess=search.ledger.tolist(),
            certificate_width=control.bound if control else None)
    if trace:
        tracemalloc.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    tiny=Benchmark('kuhn')
    p=np.ones((len(tiny.row_obs),tiny.width))/tiny.width
    for _ in series(tiny,p,'recursive-selective',1):
        pass
    game=Benchmark('leduc')
    offline=Evaluator(game)
    settings=[('root-fixed',d) for d in (1,2,4)]
    settings += [('recursive-selective',d) for d in (1,2,4)]
    settings += [('root-adaptive',2)]
    for seed in args.seeds:
        with gzip.open(args.output/f'spatial-{seed}.jsonl.gz','wt') as stream:
            for _,_,p,labels,_,inference in cases(game,seed,args.checkpoints,2):
                case=f'{labels["family"]}-{labels["location"]}'
                if case not in ('local-0','root-0','descendant-0','distributed-0','natural-0'):
                    continue
                for arm,depth in settings:
                    for effort,candidate,profile,cost in series(game,p,arm,depth):
                        cost['seconds']+=inference
                        write(stream,dict(kind='spatial',seed=seed,case=case,arm=arm,depth=depth,budget=effort,
                               raw=offline.evaluate(candidate),deployed=offline.evaluate(profile,True),work=cost))
                if case=='natural-0':
                    # A separate replay measures Python tracking overhead
                    # without contaminating charged application timing.
                    for arm,depth in (('root-fixed',2),('recursive-selective',2),('root-adaptive',2)):
                        for effort,_,_,cost in series(game,p,arm,depth,trace=True):
                            write(stream,dict(kind='memory',seed=seed,case=case,arm=arm,depth=depth,
                                              budget=effort,peak_traced_bytes=cost['peak_traced_bytes'],
                                              retained_bytes=cost['retained_bytes']))
                print(seed,case,flush=True)


if __name__=='__main__':
    main()
