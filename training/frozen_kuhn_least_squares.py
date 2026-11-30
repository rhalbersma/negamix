"""Deterministic frozen-policy-feature projection on Kuhn. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch

from kuhn_ladder import KuhnNet
from spectral_control import summary
from strategic_acceleration import GameChart, PUBLISHED, mmd


def features(kind, seed):
    torch.manual_seed(seed)
    model = KuhnNet(kind).double()
    with torch.no_grad():
        # Reuse the network forward and sample canonical readout weights.
        # The shortcut stays exactly zero. Each forward pass yields one
        # column of the design matrix, including shared head biases.
        layer = model.policy
        design = []
        for parameter in (layer.weight, layer.bias):
            flat = parameter.view(-1)
            for j in range(flat.numel()):
                flat[j] = 1.
                design.append(model()[0].numpy().ravel().copy())
                flat[j] = 0.
    return np.column_stack(design)


def inverse(design, rank_cap=None):
    U, singular, vh = np.linalg.svd(design, full_matrices=False)
    rank = int(np.sum(singular>1e-12*singular[0]))
    if rank_cap is not None:
        rank = min(rank,rank_cap)
    return (vh[:rank].T/singular[:rank])@U[:,:rank].T, singular, rank


def run(chart, kind, seed, params, rank_cap, steps, writer):
    clock = perf_counter()
    design = features(kind,seed)
    pseudoinverse, singular, rank = inverse(design,rank_cap)
    held_out = []
    for row in range(len(design)):
        remaining = np.arange(len(design)) != row
        unseen = design[row] @ inverse(design[remaining],rank_cap)[0]
        held_out.append(unseen)
    setup_seconds = perf_counter()-clock
    state = np.zeros(2*chart.n)
    scores = np.empty(steps+1)
    error = []
    max_change = 0.
    clock = perf_counter()
    for t in range(steps):
        p = chart.decode(state[:chart.n])
        scores[t] = chart.exploit(chart.realization(p))
        result = mmd(state,chart.gradient(p),params)
        # Convert between the chart's action-reference sign and the
        # network's convention log p(action 1) / p(action 0).
        sign = 2*chart.a-1
        target = sign*result[:chart.n]
        weights = pseudoinverse@target
        fitted = design@weights
        difference = max(abs(fitted-target))
        error.append(float(difference))
        predicted = expit(fitted)
        new_policy = np.column_stack((1-predicted,predicted))
        after = chart.exploit(chart.realization(new_policy))
        exact_p = chart.decode(result[:chart.n])
        exact = chart.exploit(chart.realization(exact_p))
        held_out_error = max(abs(y@np.delete(target,j)-target[j]) for j,y in enumerate(held_out))
        max_change = max(max_change,abs(after-exact))
        if t < 100 or t % 10 == 0 or t == steps-1:
            writer.writerow([kind,seed,params[0],rank,t,scores[t],exact,after,difference,
                             abs(predicted-expit(target)).max(),np.linalg.norm(weights),
                             held_out_error,perf_counter()-clock])
        state = np.r_[sign*fitted,result[chart.n:]]
    scores[-1] = after
    return dict(kind=kind,seed=seed,parameters=params,rank=rank,rank_cap=rank_cap,
                singular_values=singular.tolist(),condition_nonzero=float(singular[0]/singular[rank-1]),
                setup_seconds=setup_seconds,max_abs_logit_error=max(error),
                max_abs_exploitability_change=max_change,final_readout_norm=float(np.linalg.norm(weights)),
                final_held_out_max_abs_logit_error=float(held_out_error),
                **summary(scores,perf_counter()-clock,steps))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=5000)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    chart=GameChart('kuhn')
    chart.warmup()
    chart.set_references(False)
    result=[]
    with gzip.open(args.output/'curves.csv.gz','wt',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['features','seed','eta','rank','step','before','target','projected',
                         'max_logit_error','max_policy_tv','readout_l2','held_out_max_logit_error',
                         'seconds'])
        for params in (PUBLISHED,chart.params):
            for kind,cap in (('policy',None),('policy',8),('policy',4),('joint',None)):
                for seed in (42,7,123):
                    result.append(run(chart,kind,seed,params,cap,args.steps,writer))
                    print(kind,cap,seed,result[-1]['final'],result[-1]['sustained'],flush=True)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
