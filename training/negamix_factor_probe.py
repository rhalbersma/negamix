"""Measure compact linear continuation heads with explicit residual caps. BSL-1.0."""

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses
from generic_negamix import (bounded_certificate, cached_profile, certify, compress_response,
                             prefix, proposal, response_map)
from run_generic_negamix import states


@dataclass
class LinearHead:
    hidden: np.ndarray
    readout: np.ndarray

    def __matmul__(self, value):
        return self.readout @ (self.hidden @ value)

    @property
    def nnz(self):
        return self.hidden.size+self.readout.size


def factor(model,rank):
    matrix=model.payoff
    actual=min(rank,min(matrix.shape))
    rng=np.random.default_rng(42)
    sketch=matrix@rng.normal(size=(matrix.shape[1],actual))
    q,_=np.linalg.qr(sketch,mode='reduced')
    head=LinearHead(np.asarray(q.T@matrix),q)
    residual=np.abs(matrix.toarray()-head.readout@head.hidden).sum(axis=0)
    return head,residual


def probes(inputs,output):
    with gzip.open(output,'wt') as stream:
        for name in ('kuhn','leduc'):
            game=load_game(name)
            with gzip.open(inputs/f'{name}-raw.json.gz','rt') as source:
                history=json.load(source)
            for run in history:
                if not run['neural'] or run['seed']!=0:
                    continue
                tag=run['tag']
                for _,step,kind,p,_,_,_ in states(game,run,inputs/f'{tag}.npz',False):
                    for depth in (1,2,4 if name=='leduc' else None):
                        layout=prefix(game,depth,fast=True)
                        leaf=cached_profile(game,p,prefix(game,None,fast=True))
                        models=[response_map(game,layout,p,hero,fast=True) for hero in (0,1)]
                        ps=[proposal(game,layout,p,leaf,k,run['optimizer'],True)[1] for k in (4,16,64)]
                        before=best_responses(p,game.data)
                        for hero,m in enumerate(models):
                            if not len(m.rows):
                                continue
                            certified=[certify(game,m,p,q,intersect=True)[0] for q in ps]
                            for name_model,param in (('sparse',1e-4),('linear',1),('linear',4),('linear',16)):
                                t=perf_counter()
                                spec=(factor(m,param) if name_model=='linear' else compress_response(m,param))
                                prep=perf_counter()-t
                                for budget,raw,safe_ray in zip((4,16,64),ps,certified):
                                    for source,candidate in (('raw',raw),('certified-ray',safe_ray)):
                                        times=[]
                                        for _ in range(5):
                                            start=perf_counter()
                                            accepted,lower,upper,_,error=bounded_certificate(game,m,p,candidate,spec)
                                            times.append(perf_counter()-start)
                                        actual=best_responses(candidate,game.data)[1-hero]
                                        safe=bool(actual <= before[1-hero]+2e-14)
                                        assert not accepted or safe
                                        byte_count=(8*spec[0].nnz if name_model=='linear' else
                                                    sum(v.nbytes for v in (spec[0].data,spec[0].indices,
                                                                           spec[0].indptr)))
                                        row=dict(game=name,optimizer=run['optimizer'],kind=kind,step=step,
                                                 depth=layout.depth,budget=budget,hero=hero,
                                                 model=name_model,param=param,residual_bound=error,source=source,
                                                 material_gain=bool(actual<before[1-hero]-1e-14),
                                                 accepted=accepted,safe=safe,baseline_lower=lower,
                                                 candidate_upper=upper,preprocessing_seconds=prep,
                                                 online_seconds=median(times),bytes=byte_count+spec[1].nbytes)
                                        stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    probes(a.inputs,a.output)
