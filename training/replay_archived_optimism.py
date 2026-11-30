"""Replay only the reference and trust arms with separate gates. SPDX-License-Identifier: BSL-1.0."""
import json
from time import perf_counter

import numpy as np
from leduc_adaptive_optimism import adaptive, train, N, owner, n, gap, average


def run(seed, optimistic):
    p = np.zeros((N,3,3))
    r = np.zeros_like(p)
    rng = np.random.default_rng(seed)
    for j in np.flatnonzero(owner>=0):
        k = n[j]
        if seed:
            a = rng.uniform(.25,1.,(3,k))
            p[j,:,:k] = a/a.sum(axis=-1,keepdims=True)
            r[j] = .1*p[j]/np.linalg.norm(p[j],axis=-1,keepdims=True)
        else:
            p[j,:,:k] = 1/k
    av,prev = np.zeros_like(p),np.zeros_like(p)
    ema = np.ones((N,3))
    streak = [0,0]
    confirm = [None,None]
    curves = []
    elapsed = 0.
    for step in range(100,65501,100):
        now = perf_counter()
        if optimistic:
            adaptive(p,r,av,prev,ema,step-99,step,1,.5)
        else:
            train(p,r,av,step-99,step,0.)
        elapsed += perf_counter()-now
        scores = [float(gap(p)),float(gap(average(av,p)))]
        for k,v in enumerate(scores):
            streak[k] = streak[k]+1 if v<1. else 0
            if streak[k]==100 and confirm[k] is None:
                confirm[k] = dict(updates=step,training_seconds=elapsed)
        curves.append([step,*scores,elapsed])
    return dict(seed=seed,method='trust' if optimistic else 'cfr+',
                current_gate=confirm[0],average_gate=confirm[1],curves=curves)


if __name__=='__main__':
    # Historical setup compilation outside the training timer.
    p = np.zeros((N,3,3))
    for j in np.flatnonzero(owner>=0):
        p[j,:,:n[j]] = 1/n[j]
    z = np.zeros_like(p)
    now = perf_counter()
    adaptive(p.copy(),z.copy(),z.copy(),z.copy(),np.ones((N,3)),1,1,1,.5)
    train(p.copy(),z.copy(),z.copy(),1,1,0.)
    gap(p)
    warm_seconds = perf_counter()-now
    print(json.dumps(dict(warmup_seconds=warm_seconds,tree='standard fixed-limit Leduc',
                          exact_scores=['current_micro_bb','average_micro_bb'],
                          evaluations_every=100,runs=[run(s,m) for s in (0,42,43) for m in (False,True)]),
                     separators=(',',':')))
