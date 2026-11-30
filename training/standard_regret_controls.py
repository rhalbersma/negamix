"""Frozen standard-Leduc regret and action-value fits. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
import torch

from neural_strategic import CappedCritic
from standard_neural_capacity import Features, SharedFeatureNet
from standard_neural_cfr import measure
from strategic_acceleration import GameChart
from tabular_leduc import cfr_step, realization, uniform


def reconstruct(chart,vectors):
    p = np.zeros_like(chart.neutral)
    for vector,(h,a,s) in zip(vectors,chart.gather):
        p[h,a] = vector[s]
    return p.reshape(len(chart.game.ids),3,-1)[:,:,:3].copy()


def norm_policy(r,legal):
    r = np.where(legal,np.maximum(r,0.),0.)
    total = r.sum(-1,keepdims=True)
    uniform = legal/legal.sum(-1,keepdims=True)
    return np.divide(r,total,out=uniform.copy(),where=total>0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    chart = GameChart('leduc',include_face=False)
    feat = Features(chart)
    game = chart.game
    x = feat.static[game.ids]
    net = SharedFeatureNet(x.shape[1],128,42)
    f = np.column_stack((net.features(torch.from_numpy(x)).numpy(),np.ones(len(x))))
    inv,_,rank,_ = lstsq(f,np.eye(len(x)),lapack_driver='gelsd')
    assert rank==len(x)
    critic = CappedCritic(game)
    legal = np.broadcast_to(feat.mask[:,None,:],(len(x),3,3))
    rows = chart.rows
    sizes = game.seq
    p0,p1 = [uniform(r,n) for r,n in zip(rows,sizes)]
    r0,r1 = [np.zeros(n) for n in sizes]
    log = []
    times = (0,1,16,128,1024,8192,32768,100000)
    training=evaluation=0.
    for step in range(times[-1]+1):
        start = perf_counter()
        x0,x1 = realization(rows[0],p0,sizes[0]),realization(rows[1],p1,sizes[1])
        training += perf_counter()-start
        if step in times:
            start = perf_counter()
            r = reconstruct(chart,(r0,r1))
            p = reconstruct(chart,(p0,p1))
            norms = np.linalg.norm(r,axis=-1,keepdims=True)
            direction = np.divide(r,norms,out=np.zeros_like(r),where=norms>0.)
            fits = {}
            def solve_fit(t):
                return (f@(inv@t.reshape(len(f),-1))).reshape(t.shape)
            q = critic.action_values(chart.full_policy(np.pad(p.reshape(-1,3),((0,0),(0,3)))),(0,1))
            q = q[game.ids,:,:3]
            q_error = float(np.max(np.abs(solve_fit(q)-q)))
            for name,estimate in (('direct',solve_fit(r)),('factorized',solve_fit(direction)*solve_fit(norms))):
                estimate = np.where(legal,np.maximum(estimate,0.),0.)
                inferred = norm_policy(estimate,legal)
                mask = norms[:,:,0]>1e-10
                target_p = norm_policy(r,legal)
                # Refitted zero-norm rows can receive tiny numerical imbalances.
                error = .5*np.abs(inferred-target_p).sum(-1)
                fits[name] = dict(max_regret_error_bb=float(np.max(abs(estimate-r))),
                                  max_norm_error_bb=float(np.max(abs(np.linalg.norm(estimate,axis=-1,keepdims=True)-norms))),
                                  nonzero_norm_mean_policy_tv=float(error[mask].mean()) if mask.any() else 0.,
                                  zero_norm_max_tv=float(error[~mask].max()) if (~mask).any() else 0.,
                                  exploit_micro_bb=measure(chart,inferred))
            evaluation += perf_counter()-start
            log.append(dict(step=step,teacher_current_micro_bb=measure(chart,p),
                            exact_cfv_residual_bb=q_error,fits=fits))
        if step==times[-1]:
            break
        start = perf_counter()
        p0 = cfr_step(rows[0],p0,r0,chart.matrix@x1/2.)
        x0 = realization(rows[0],p0,sizes[0])
        p1 = cfr_step(rows[1],p1,r1,-(chart.transpose@x0)/2.)
        training += perf_counter()-start
    args.output.write_text(json.dumps(dict(width=128,seed=42,training_seconds=training,
                                            evaluation_seconds=evaluation,records=log),
                                       separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
