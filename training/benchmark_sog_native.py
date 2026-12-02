"""Measure complete Leduc deployments at fixed and matched wall budgets. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from generic_neural_tree import forward, realization
from published_poker_tree import average_rows
from sog_native_frontier import NativeFrontierSoG
from sog_nnue_boundary import load_nnue
from test_sog_nnue_boundary import CHECKPOINT
from test_sog_procedural import agents


def instrument(agent):
    original = agent._predict
    accounting = [0., 0]

    def predict(observations, factors):
        start = perf_counter()
        values = original(observations, factors)
        accounting[0] += perf_counter()-start
        accounting[1] += len(observations)
        return values

    agent._predict = predict
    return accounting


def deployment(agent, chart, mapping, budget, seeds, clock=None):
    records, scores = [], []
    plans = np.zeros_like(chart.uniform)
    for seed in seeds:
        if clock is not None:
            clock[:] = 0., 0
        start = perf_counter()
        p, w = agent.evaluate(budget, seed)
        elapsed = perf_counter()-start
        p = p[mapping]
        scores.append(chart.score(p)/2)
        plans += realization(p, forward(p, chart.game.data), chart.game.data)
        records.append(dict(seed=seed, seconds=elapsed, work=vars(w),
                            inference_seconds=None if clock is None else clock[0],
                            inference_queries=None if clock is None else clock[1],
                            exploit_mbb=scores[-1]))
    mixture = average_rows(plans, chart.uniform, chart.game.counts)
    return dict(simulations=budget, seconds=median(r['seconds'] for r in records),
                exact_seed_mixture_mbb=chart.score(mixture)/2, mean_seed_mbb=float(np.mean(scores)), seeds=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--frozen-extension', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    materialized, python, permutation, _ = agents()
    start = perf_counter()
    cvpn = NativeFrontierSoG(python.chart, python.model)
    cvpn_setup = perf_counter()-start
    start = perf_counter()
    nnue, torch = load_nnue(opt.checkpoint, python.chart)
    nnue_setup = perf_counter()-start
    native = NativeFrontierSoG(python.chart, None, predictor=nnue)
    reference = NativeFrontierSoG(python.chart, None, predictor=torch)
    n = len(permutation)
    everything = [
        ('python_cvpn', python, permutation, (0, 1, 5, 17)),
        ('cpp_cvpn', cvpn, permutation, (0, 1, 5, 17, 33, 64, 128, 256)),
        ('numba_cvpn', materialized, np.arange(n), (0, 1, 5, 17, 33, 64, 128, 256, 512, 1000)),
        ('cpp_nnue', native, permutation, (0, 1, 5, 17, 33, 64, 128, 256)),
        ('torch_nnue', reference, permutation, (0, 1, 5, 17, 33, 64, 128)),
    ]
    if opt.frozen_extension:
        everything = [('cpp_nnue', native, permutation, (33, 100, 300, 1000))]
    seeds = (0, 42)
    with opt.output.open('x') as out:
        def save(row):
            print(json.dumps(row), file=out, flush=True)

        save(dict(meta=True, nnue_sha256=hashlib.sha256(opt.checkpoint.read_bytes()).hexdigest(),
                  python_reference_seeds=seeds, cvpn_extra_cpp_setup_seconds=cvpn_setup,
                  nnue_shared_setup_seconds=nnue_setup))
        for name, agent, indices, budgets in everything:
            clock = None if agent is materialized else instrument(agent)
            deployment(agent, materialized.chart, indices, 1, seeds[:1], clock)  # JIT and torch warm-up
            for budget in budgets:
                row = deployment(agent, materialized.chart, indices, budget, seeds, clock)
                save(dict(backend=name, **row))


if __name__ == '__main__':
    main()
