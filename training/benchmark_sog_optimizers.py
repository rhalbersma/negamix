"""Interleaved same-host frozen-CVPN comparison. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from generic_neural_tree import forward, realization
from published_poker_tree import Leduc, average_rows
from published_sog_leduc import OPTIMIZERS, StudentOfGames
from sog_selfplay_leduc import CVPN


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=8)
    parser.add_argument('--budgets', type=int, nargs='+', default=(17, 33, 50, 66, 100, 150, 200, 300))
    args = parser.parse_args()
    torch.set_num_threads(1)
    chart = Leduc()
    with gzip.open(args.weights, 'rb') as f:
        ckpt = torch.load(f, weights_only=False)
    model = CVPN(len(chart.nodes), ckpt['net']['head.weight'].shape[1])
    model.load_state_dict(ckpt['net'])
    weights = model.frozen()
    arms = tuple(OPTIMIZERS)
    agents = {arm: StudentOfGames(chart, chart.uniform, model=weights, optimizer=arm) for arm in arms}
    started = perf_counter()
    for agent in agents.values():
        p, _ = agent.evaluate(1, args.seeds)
        chart.score(p)
        realization(p, forward(p, chart.game.data), chart.game.data)
    cold = perf_counter()-started
    with args.output.open('x') as out:
        for budget in args.budgets:
            trace = {arm: [] for arm in arms}
            plans = {arm: np.zeros_like(chart.uniform) for arm in arms}
            for seed in range(args.seeds):
                for i in range(len(arms)):
                    arm = arms[(seed+i) % len(arms)]
                    began, cpu = perf_counter(), process_time()
                    p, work = agents[arm].evaluate(budget, seed)
                    elapsed, cpu = perf_counter()-began, process_time()-cpu
                    trace[arm].append(dict(seed=seed, seconds=elapsed, cpu=cpu,
                                           exploitability=chart.score(p), **vars(work)))
                    plans[arm] += realization(p, forward(p, chart.game.data), chart.game.data)
            for arm, rows in trace.items():
                policy = average_rows(plans[arm], chart.uniform, chart.game.counts)
                avg = lambda name: float(np.mean([r[name] for r in rows]))
                print(json.dumps(dict(optimizer=arm, checkpoint=ckpt['checkpoint'], simulations=budget,
                                      mean=avg('exploitability'), mixture=chart.score(policy), wall=avg('seconds'),
                                      cpu=avg('cpu'), action_updates=avg('action_updates'),
                                      history_visits=avg('visits'), expansion=avg('expansion'),
                                      boundary_queries=avg('queries'), cold_setup=cold, seeds=rows)),
                      file=out, flush=True)
                print(budget, arm, avg('exploitability'), flush=True)


if __name__ == '__main__':
    main()
