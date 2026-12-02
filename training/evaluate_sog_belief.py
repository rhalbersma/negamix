"""Exact scoring of four native SoG belief contexts. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import resource
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmark_sog_native_reference import CVPN_CHECKPOINT, read
from generic_neural_tree import forward, realization
from published_poker_tree import Leduc, average_rows
from published_sog_leduc import StudentOfGames
from sog_belief_replay import SEEDS, STAGES, load
from sog_native_deploy import NativeSoG
from sog_nnue_training import LeducNNUEInputs
from sog_selfplay_leduc import CVPN

CONTEXTS = ('A', 'B', 'C', 'D', 'cvpn')
RESOLVERS = (0, 42)
BUDGETS = (0, 33, 100, 300, 1000)


def make_agent(context, seed, stage, chart, inputs, heads):
    if context == 'cvpn':
        path = CVPN_CHECKPOINT.parent.parent/str(seed)/f'cvpn-{stage}.pt.gz'
        model = CVPN(len(chart.nodes))
        model.load_state_dict(read(path))
        return StudentOfGames(chart, chart.uniform, model=model.frozen(), optimizer='pdcfr+'), slice(None)
    model = inputs.network().eval()
    model.load_state_dict(load(seed, stage)['net'])
    with gzip.open(heads/f'head-{seed}-{stage}.pt.gz', 'rb') as ckpt:
        model.belief.load_state_dict(torch.load(ckpt, weights_only=False)['head'])
    return NativeSoG(inputs.solver(model).predictor, context=context), inputs.rows


def run_context(context, stages, heads, output):
    torch.set_num_threads(1)
    chart = Leduc()
    inputs = None if context == 'cvpn' else LeducNNUEInputs(chart)
    policies = {}
    with (output/f'{context}.jsonl').open('x') as raw:
        for seed in SEEDS:
            for stage in stages:
                t = perf_counter()
                agent, order = make_agent(context, seed, stage, chart, inputs, heads)
                setup = perf_counter()-t
                t = perf_counter()
                p, _ = agent.evaluate(1, RESOLVERS[0])
                chart.score(p[order])
                warm = perf_counter()-t
                for budget in BUDGETS:
                    plans = np.zeros_like(chart.uniform)
                    scores, records = [], []
                    for rng in RESOLVERS:
                        t = perf_counter()
                        p, work = agent.evaluate(budget, rng)
                        elapsed = perf_counter()-t
                        p = p[order]
                        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
                        scores.append(chart.score(p)/2.)
                        records.append(dict(seed=rng, seconds=elapsed, peak_rss_bytes=peak,
                                            work=vars(work), exact_mbb=scores[-1]))
                        plans += realization(p, forward(p, chart.game.data), chart.game.data)
                        if stage == 512:
                            policies[f'{seed}-{budget}-{rng}'] = p
                    mixture = average_rows(plans, chart.uniform, chart.game.counts)
                    row = dict(context=context, training_seed=seed, stage=stage, simulations=budget,
                               exact_mixture_mbb=chart.score(mixture)/2., mean_mbb=float(np.mean(scores)),
                               median_seconds=median(r['seconds'] for r in records),
                               setup_seconds=setup, warm_seconds=warm, runs=records)
                    print(json.dumps(row), file=raw, flush=True)
    if policies:
        np.savez_compressed(output/f'policies-{context}.npz', **policies)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stages', type=int, nargs='+', choices=STAGES, required=True)
    parser.add_argument('--contexts', nargs='+', choices=CONTEXTS, default=CONTEXTS)
    parser.add_argument('--heads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        worker = get_context('fork').Process(target=run_context,
                                             args=(context, args.stages, args.heads, args.output))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f'context {context} failed ({worker.exitcode})')


if __name__ == '__main__':
    main()
