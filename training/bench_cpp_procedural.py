# SPDX-License-Identifier: BSL-1.0
"""Stored versus regenerated topology, compiled versus interpreted: benchmark driver. BSL-1.0.

Backends (identical algorithm: PDCFR+, float64, identical workloads):
  numba              materialized history arrays, numba kernels (Q1)
  python-procedural  procedural traversal in pure Python (Q2, four_quadrant_cfr.procedural_round)
  cpp-materialized   C++ materialized arrays (cpp/, via the pybind11 module)
  cpp-procedural     C++ procedural traversal (cpp/, via the pybind11 module)

Each measurement runs in its own process (peak RSS per configuration) and appends one JSON line:
  python bench_cpp_procedural.py exact --game ld6 --backend cpp-procedural --output results/cpp-procedural/exact.jsonl
  python bench_cpp_procedural.py fit --game ld6 --topology cpp-procedural --loop closed --output ...
  python bench_cpp_procedural.py paired --game ld6 --samples 200 --output ...  # interleaved, same process
  python bench_cpp_procedural.py all --output-dir results/cpp-procedural      # the full sweep, sequentially
The native C++ driver (cpp/build/<preset>/negamix_bench) is swept by `all` as well. Every record carries
os.getloadavg() before and after: the host is shared, so timings are noisy and reported as medians.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GAMES = ('ld6', 'leduc', 'kuhn13')
BACKENDS = ('numba', 'python-procedural', 'cpp-materialized', 'cpp-procedural')


def median_time(f, samples):
    times = []
    for _ in range(samples):
        start = perf_counter()
        f()
        times.append(perf_counter() - start)
    return float(np.median(times)), float(np.min(times))


def chart(name):
    if name == 'ld6':
        return ROOT / 'results/cpp-procedural/charts/ld6.npz'
    return ROOT / 'results/four-quadrant-convergence/charts' / f'{name}.npz'


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def exact(name, backend, samples):
    """Cold start, steady-state rounds, best response and targets of one backend in this process."""
    from cfr_optimizer import SCHEDULES, advance
    from four_quadrant_cfr import exploit, initial, materialized, procedural, procedural_round
    from generic_neural_tree import policy
    schedule = SCHEDULES['pdcfr+']
    record = dict(game=name, backend=backend, load_before=os.getloadavg())
    rss_imports = peak_rss()
    start = perf_counter()
    if backend == 'numba':
        game = materialized(name)
        tree = game.data
        counts, width = game.counts, tree[-1]
        record['init_seconds'] = perf_counter() - start
        arrays = {id(a): a for a in tree if isinstance(a, np.ndarray)}
        record['topology_bytes'] = sum(a.nbytes for a in arrays.values())
        state = initial(counts, width)
        start = perf_counter()
        advance(state, tree, schedule, 0, 0)
        exploit(state[0], tree)
        record['warmup_seconds'] = perf_counter() - start
        step = lambda t: advance(state, tree, schedule, t - 1, t)
        evaluate = lambda p: exploit(p, tree)
        histories = len(tree[1])
    elif backend == 'python-procedural':
        game = procedural(name)
        counts, width = game.counts, game.width
        record['init_seconds'] = perf_counter() - start
        record['topology_bytes'] = 0
        state = initial(counts, width)
        record['warmup_seconds'] = 0.
        step = lambda t: procedural_round(game, state, schedule, t)
        evaluate = lambda p: max(0., float(game.best_responses(p).sum()) / 2.)
        histories = int(game.occurrences.sum())  # replaced below by the exact count
        from cpp_backend import load
        histories = load().Game(name).info()['histories']
    else:
        from cpp_backend import load
        game = load().Game(name, backend.removeprefix('cpp-'))
        info = game.info()
        counts, width = info['counts'], info['width']
        record['init_seconds'] = perf_counter() - start
        record['topology_bytes'] = info['topology_bytes']
        state = initial(counts, width)
        record['warmup_seconds'] = 0.
        step = lambda t: game.advance(*state, t - 1, t)
        evaluate = game.exploit
        histories = info['histories']
    record['histories'] = histories
    record['infosets'] = len(counts)
    record['strategic_bytes'] = sum(x.nbytes for x in state)
    # First round (cold caches, page faults) separately, then steady state.
    start = perf_counter()
    step(1)
    record['first_round_seconds'] = perf_counter() - start
    clock = [1]

    def one():
        clock[0] += 1
        step(clock[0])

    record['round_seconds'], record['round_seconds_min'] = median_time(one, samples)
    record['ns_per_history_per_round'] = 1e9 * record['round_seconds'] / histories
    p = policy(state[2], counts)
    record['best_response_seconds'], _ = median_time(lambda: evaluate(p), max(1, min(samples, 5)))
    record['exploit'] = evaluate(p)
    record['rounds'] = clock[0]
    # Belief / value / CFV targets of the realization-average policy.
    target = None
    start = perf_counter()
    if backend == 'numba':
        if name == 'ld6':
            from ld6_benchmark import LD6Benchmark
            target = LD6Benchmark()
        else:
            from belief_bootstrap_game import Benchmark
            target = Benchmark(name)
    elif backend == 'python-procedural' and name != 'ld6':
        from procedural_benchmark import ProceduralBenchmark
        target = ProceduralBenchmark(name, chart(name))
    elif backend.startswith('cpp-'):
        from cpp_backend import CppBenchmark
        target = CppBenchmark(name, chart(name), backend)
    if target is not None:
        record['target_init_seconds'] = perf_counter() - start
        target.targets(p)          # warm (JIT for numba)
        record['targets_seconds'], _ = median_time(lambda: target.targets(p), max(1, min(samples, 5)))
    record['peak_rss_bytes'] = peak_rss()
    record['import_rss_bytes'] = rss_imports
    record['load_after'] = os.getloadavg()
    return record


def fit(name, topology, loop, fits):
    """End-to-end neural batches: 17 PDCFR+ rounds, targets and the unchanged 128-step fits."""
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = dict(game=name, topology=topology, loop=loop, load_before=os.getloadavg())
    path = None if topology == 'materialized' else chart(name)
    start = perf_counter()
    if loop == 'closed':
        from closed_loop_cfr import ClosedLoop, Experiment
        run = ClosedLoop(Experiment(name, 0, 'sparse', 128, topology=topology, adam='persistent'), path)
    else:
        from closed_loop_cfr import Experiment
        from nnue_loop import NNUELoop, Setup
        run = NNUELoop(Experiment(name, 0, 'sparse', 128, topology=topology, adam='persistent'), Setup('B'), path)
    record['construction_seconds'] = perf_counter() - start
    rows = []
    for k in range(fits):
        before = dict(training=run.training_seconds, fit=getattr(run, 'fit_seconds', 0.),
                      playing=getattr(getattr(run, 'fitter', None), 'seconds', 0.))
        start = perf_counter()
        run.update()
        update = perf_counter() - start
        start = perf_counter()
        if loop == 'closed':
            metrics = run.metrics()
        else:
            metrics = run.backend.exploit(np.asarray(run.snapshot.policy_target))
        evaluation = perf_counter() - start
        rows.append(dict(update_seconds=update, evaluation_seconds=evaluation,
                         training_seconds=run.training_seconds - before['training'],
                         proposal_fit_seconds=getattr(run, 'fit_seconds', 0.) - before['fit'],
                         playing_fit_seconds=(getattr(getattr(run, 'fitter', None), 'seconds', 0.)
                                              - before['playing']),
                         exploit=metrics['deployed'] if loop == 'closed' else metrics))
    record['fits'] = rows
    for key in ('update_seconds', 'evaluation_seconds', 'training_seconds', 'proposal_fit_seconds',
                'playing_fit_seconds'):
        record[f'median_{key}'] = float(np.median([r[key] for r in rows[1:] or rows]))
    record['median_batch_seconds'] = record['median_update_seconds'] + record['median_evaluation_seconds']
    record['peak_rss_bytes'] = peak_rss()
    record['load_after'] = os.getloadavg()
    return record


def paired(name, iterations):
    """Interleaved rounds of numba, C++ materialized and C++ procedural in one process: each iteration times one
    PDCFR+ round and one exploitability evaluation of every backend back to back, so slow host phases hit all
    backends alike. Reports medians of times and of per-iteration ratios."""
    from cfr_optimizer import SCHEDULES, advance
    from cpp_backend import load
    from four_quadrant_cfr import exploit, initial, materialized
    from generic_neural_tree import policy
    schedule = SCHEDULES['pdcfr+']
    g = materialized(name)
    tree = g.data
    module = load()
    backends = {'numba': None, 'cpp-materialized': module.Game(name, 'materialized'),
                'cpp-procedural': module.Game(name, 'procedural')}
    states = {b: initial(g.counts, tree[-1]) for b in backends}
    advance(states['numba'], tree, schedule, 0, 0)        # JIT
    exploit(states['numba'][0], tree)
    times = {b: dict(round=[], exploit=[]) for b in backends}
    load_before = os.getloadavg()
    for t in range(1, iterations + 1):
        for b, game in backends.items():
            state = states[b]
            start = perf_counter()
            if game is None:
                advance(state, tree, schedule, t - 1, t)
            else:
                game.advance(*state, t - 1, t)
            times[b]['round'].append(perf_counter() - start)
            p = policy(state[2], g.counts)
            start = perf_counter()
            exploit(p, tree) if game is None else game.exploit(p)
            times[b]['exploit'].append(perf_counter() - start)
    for b in backends:     # identical trajectories (bitwise parity) make the workloads identical
        assert all(np.array_equal(x, y) for x, y in zip(states[b], states['numba']))
    record = dict(game=name, iterations=iterations, load_before=load_before, load_after=os.getloadavg())
    for b in backends:
        for kind in ('round', 'exploit'):
            record[f'{b}/{kind}_seconds'] = float(np.median(times[b][kind]))
    for kind in ('round', 'exploit'):
        base = np.asarray(times['numba'][kind])
        for b in ('cpp-materialized', 'cpp-procedural'):
            record[f'{b}/{kind}_ratio_to_numba'] = float(np.median(np.asarray(times[b][kind]) / base))
        record[f'procedural_over_materialized/{kind}'] = float(np.median(
            np.asarray(times['cpp-procedural'][kind]) / np.asarray(times['cpp-materialized'][kind])))
    return record


def native(game, topology, rounds, samples, preset='gcc-release'):
    binary = ROOT / 'cpp' / 'build' / preset / 'negamix_bench'
    load_before = os.getloadavg()
    out = subprocess.run([str(binary), game, topology, str(rounds), str(samples)], check=True,
                         capture_output=True, text=True).stdout
    record = json.loads(out)
    record.update(load_before=load_before, load_after=os.getloadavg(), preset=preset)
    return record


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def sweep(output, repeats, fits):
    """Every configuration in a fresh process, sequentially (one heavy process at a time)."""
    me = [sys.executable, str(Path(__file__).resolve())]
    for _ in range(repeats):
        for game in GAMES:
            rounds = {'ld6': 4, 'leduc': 64, 'kuhn13': 256}[game]
            for topology in ('procedural', 'materialized'):
                append(output / 'native.jsonl', native(game, topology, rounds, 15))
            for backend in BACKENDS:
                samples = 3 if (backend == 'python-procedural' and game == 'ld6') else 15
                subprocess.run(me + ['exact', '--game', game, '--backend', backend, '--samples', str(samples),
                                     '--output', str(output / 'exact.jsonl')], check=True)
    for game in GAMES:
        subprocess.run(me + ['paired', '--game', game, '--samples', '200' if game == 'ld6' else '2000',
                             '--output', str(output / 'paired.jsonl')], check=True)
    for game in ('ld6', 'leduc'):
        for topology in ('materialized', 'procedural', 'cpp-materialized', 'cpp-procedural'):
            n = 2 if (topology == 'procedural' and game == 'ld6') else fits
            for loop in ('closed', 'nnue'):
                if loop == 'nnue' and topology == 'procedural' and game == 'ld6':
                    continue        # three-headed LD6 has no Python procedural adapter
                subprocess.run(me + ['fit', '--game', game, '--topology', topology, '--loop', loop,
                                     '--fits', str(n), '--output', str(output / 'fit.jsonl')], check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('exact', 'fit', 'native', 'paired', 'all'))
    parser.add_argument('--game', choices=GAMES + ('pennies', 'rps', 'perturbed', 'kuhn'), default='ld6')
    parser.add_argument('--backend', choices=BACKENDS, default='cpp-procedural')
    parser.add_argument('--topology', default='cpp-procedural')
    parser.add_argument('--loop', choices=('closed', 'nnue'), default='closed')
    parser.add_argument('--samples', type=int, default=15)
    parser.add_argument('--fits', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cpp-procedural')
    args = parser.parse_args()
    if args.task == 'exact':
        append(args.output, exact(args.game, args.backend, args.samples))
    elif args.task == 'fit':
        append(args.output, fit(args.game, args.topology, args.loop, args.fits))
    elif args.task == 'paired':
        append(args.output, paired(args.game, args.samples))
    elif args.task == 'native':
        append(args.output, native(args.game, args.topology.removeprefix('cpp-'), 4, args.samples))
    else:
        sweep(args.output_dir, args.repeats, args.fits)


if __name__ == '__main__':
    main()
