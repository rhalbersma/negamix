"""Paired wall budget comparison of frozen Leduc policies. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter, process_time

import numpy as np
import torch

from generic_neural_tree import forward, realization
from published_poker_tree import Leduc, average_rows
from published_sog_leduc import StudentOfGames
from sog_native_deploy import NativeSoG
from sog_nnue_training import LeducNNUEInputs
from sog_selfplay_leduc import CVPN


NNUE = Path('results/sog-trained-nnue/seed-0/nnue-512.pt.gz')
CVPN_CHECKPOINT = Path('results/sog-strategic-optimizer/checkpoints/0/cvpn-512.pt.gz')
CEILINGS = (.1, .25, .5, 1., 2.5, 5.)


def read(path):
    with gzip.open(path, 'rb') as ckpt:
        return torch.load(ckpt, weights_only=False)['net']


def build_solvers(chart):
    start = perf_counter()
    cvpn = CVPN(len(chart.nodes))
    cvpn.load_state_dict(read(CVPN_CHECKPOINT))
    baseline = StudentOfGames(chart, chart.uniform, model=cvpn.frozen(), optimizer='pdcfr+')
    cvpn_setup = perf_counter()-start

    start = perf_counter()
    inputs = LeducNNUEInputs(chart)
    net = inputs.network()
    net.load_state_dict(read(NNUE))
    native = NativeSoG(inputs.solver(net).predictor)
    native_setup = perf_counter()-start
    return {'native_nnue': (native, inputs.rows), 'materialized_cvpn': (baseline, slice(None))}, {
        'native_nnue': native_setup, 'materialized_cvpn': cvpn_setup}


def run(chart, solvers, budgets, seeds, repeats, save):
    for budget in budgets:
        measurements = {name: {s: [] for s in seeds} for name in solvers}
        deployed = {name: {} for name in solvers}
        for repeat in range(repeats):
            for i, seed in enumerate(seeds):
                for name in list(solvers)[::(-1 if (i+repeat)%2 else 1)]:
                    agent, coordinates = solvers[name]
                    cpu, wall = process_time(), perf_counter()
                    policy, work = agent.evaluate(budget, seed)
                    elapsed, cpu_used = perf_counter()-wall, process_time()-cpu
                    p = policy[coordinates]
                    if seed in deployed[name]:
                        np.testing.assert_array_equal(deployed[name][seed], p)
                    deployed[name][seed] = p
                    measurements[name][seed].append(dict(seconds=elapsed, cpu_seconds=cpu_used, work=vars(work)))

        for name, records in measurements.items():
            plans = np.zeros_like(chart.uniform)
            scores = {}
            for seed, p in deployed[name].items():
                plans += realization(p, forward(p, chart.game.data), chart.game.data)
                scores[seed] = chart.score(p)/2.
            mixture = average_rows(plans, chart.uniform, chart.game.counts)
            times = [median(r['seconds'] for r in rows) for rows in records.values()]
            save(dict(engine=name, budget=budget, seconds=median(times), slowest_seed_median=max(times),
                      exact_mixture_mbb=chart.score(mixture)/2., mean_mbb=float(np.mean(list(scores.values()))),
                      scores=scores, times=records))


def refinement(solvers, path):
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    targets = {}
    for name in solvers:
        rows = sorted((r for r in raw if r.get('engine') == name), key=lambda r: r['budget'])
        rounds = np.array([r['budget'] for r in rows])
        times = np.array([r['slowest_seed_median'] for r in rows])
        if len(rows) < 2 or not (np.diff(times) > 0.).all():
            raise ValueError(f'need monotone timing grid for {name}')
        for ceiling in CEILINGS:
            target = .98*ceiling
            n = int(np.interp(target, times, rounds))
            if target > times[-1]:
                n = int(rounds[-1]+(target-times[-1])*np.diff(rounds)[-1]/np.diff(times)[-1])
            if n not in rounds and n > 0:
                targets.setdefault(n, {})[name] = solvers[name]
    return targets


def report(directory):
    raw = [json.loads(line) for line in (directory/'trace.jsonl').read_text().splitlines()]
    names = sorted({row['engine'] for row in raw if 'engine' in row})
    with (directory/'matched-wall.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['ceiling_seconds', 'engine', 'simulations', 'median_seconds', 'slowest_seed_median',
                         'exact_mixture_mbb', 'mean_mbb'])
        for cap in CEILINGS:
            for name in names:
                feasible = [r for r in raw if r.get('engine') == name and r['slowest_seed_median'] <= cap]
                if not feasible:
                    writer.writerow([cap, name, '', '', '', '', ''])
                    continue
                r = max(feasible, key=lambda x: x['budget'])
                writer.writerow([cap, name, r['budget'], r['seconds'], r['slowest_seed_median'],
                                 r['exact_mixture_mbb'], r['mean_mbb']])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=(0, 17, 33, 64, 100, 200, 300, 450, 640, 1000, 1500))
    parser.add_argument('--refine-from', type=Path, help='add schedules from a frozen timing grid')
    parser.add_argument('--native-budgets', type=int, nargs='+')
    parser.add_argument('--cvpn-budgets', type=int, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+', default=(0, 42))
    parser.add_argument('--repeats', type=int, default=2)
    opt = parser.parse_args()
    if opt.repeats < 1:
        parser.error('at least one timing repeat is required')
    if (opt.native_budgets is None) != (opt.cvpn_budgets is None):
        parser.error('specify both backend-specific schedules')
    if opt.refine_from and opt.native_budgets is not None:
        parser.error('refinement and explicit schedules are separate timing modes')
    torch.set_num_threads(1)
    start = perf_counter()
    chart = Leduc()
    chart_seconds = perf_counter()-start
    solvers, setup = build_solvers(chart)
    start = perf_counter()
    for agent, rows in solvers.values():
        p, _ = agent.evaluate(1, opt.seeds[0])
        chart.score(p[rows])
    warm_seconds = perf_counter()-start
    opt.output.mkdir(parents=True, exist_ok=True)
    with (opt.output/'trace.jsonl').open('x') as out:
        def save(row):
            print(json.dumps(row), file=out, flush=True)

        save(dict(meta=True, cpu_affinity=sorted(os.sched_getaffinity(0)), load=os.getloadavg(),
                  platform=platform.platform(), seeds=opt.seeds, repeats=opt.repeats,
                  chart_seconds=chart_seconds, setup_seconds=setup, warm_seconds=warm_seconds,
                  model_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (NNUE, CVPN_CHECKPOINT)}))
        if opt.refine_from:
            for line in opt.refine_from.read_text().splitlines():
                save(json.loads(line))
            for n, subset in sorted(refinement(solvers, opt.refine_from).items()):
                run(chart, subset, (n,), opt.seeds, opt.repeats, save)
        elif opt.native_budgets is not None:
            targets = {}
            for name, budgets in [('native_nnue', opt.native_budgets), ('materialized_cvpn', opt.cvpn_budgets)]:
                for n in budgets:
                    targets.setdefault(n, {})[name] = solvers[name]
            for n, subset in sorted(targets.items()):
                run(chart, subset, (n,), opt.seeds, opt.repeats, save)
        else:
            run(chart, solvers, opt.budgets, opt.seeds, opt.repeats, save)
    report(opt.output)


if __name__ == '__main__':
    main()
