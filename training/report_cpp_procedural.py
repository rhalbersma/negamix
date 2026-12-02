# SPDX-License-Identifier: BSL-1.0
"""Summarize results/cpp-procedural/*.jsonl into summary.json and Markdown tables. BSL-1.0."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ORDER = ('numba', 'python-procedural', 'cpp-materialized', 'cpp-procedural')
LABEL = {'numba': '(1) numba materialized', 'python-procedural': '(2) Python procedural',
         'cpp-materialized': '(3) C++ materialized', 'cpp-procedural': '(4) C++ procedural',
         'materialized': 'Python materialized (numba)', 'procedural': 'Python procedural'}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def med(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def fmt_time(s):
    if s is None:
        return 'n/a'
    if s >= 1:
        return f'{s:.3g} s'
    if s >= 1e-3:
        return f'{s*1e3:.3g} ms'
    return f'{s*1e6:.3g} µs'


def fmt_bytes(b):
    if b is None:
        return 'n/a'
    for unit, scale in (('GiB', 2**30), ('MiB', 2**20), ('KiB', 2**10)):
        if b >= scale:
            return f'{b/scale:.3g} {unit}'
    return f'{int(b)} B'


def summarize(directory):
    exact, native, fits, pairs = (rows(directory / f'{n}.jsonl') for n in ('exact', 'native', 'fit', 'paired'))
    summary = dict(exact={}, native={}, fit={}, paired={r['game']: r for r in pairs})
    groups = defaultdict(list)
    for r in exact:
        groups[(r['game'], r['backend'])].append(r)
    for (game, backend), rs in groups.items():
        keys = ('init_seconds', 'warmup_seconds', 'first_round_seconds', 'round_seconds', 'ns_per_history_per_round',
                'best_response_seconds', 'targets_seconds', 'target_init_seconds', 'peak_rss_bytes',
                'import_rss_bytes', 'topology_bytes', 'strategic_bytes')
        summary['exact'][f'{game}/{backend}'] = dict(
            samples=len(rs), histories=rs[0]['histories'], **{k: med([r.get(k) for r in rs]) for k in keys},
            load=[med([r['load_before'][0] for r in rs]), med([r['load_after'][0] for r in rs])],
            exploit=rs[0]['exploit'])
    groups = defaultdict(list)
    for r in native:
        groups[(r['game'], r['topology'])].append(r)
    for (game, topology), rs in groups.items():
        keys = ('discovery_seconds', 'materialize_seconds', 'first_round_seconds', 'round_seconds',
                'ns_per_history_per_round', 'ns_per_history_pass', 'successor_seconds', 'successor_ns_per_history',
                'best_response_seconds', 'public_tables_seconds', 'inputs_seconds', 'targets_seconds',
                'topology_bytes', 'representation_bytes', 'public_table_bytes', 'strategic_bytes', 'scratch_bytes',
                'allocations_training', 'allocations_best_response', 'allocations_successors',
                'allocations_targets_per_call', 'peak_rss_bytes')
        summary['native'][f'{game}/{topology}'] = dict(
            samples=len(rs), **{k: med([r.get(k) for r in rs]) for k in keys},
            load=[med([r['load_before'][0] for r in rs]), med([r['load_after'][0] for r in rs])])
    for r in fits:
        key = f"{r['game']}/{r['loop']}/{r['topology']}"
        summary['fit'][key] = {k: v for k, v in r.items() if k != 'fits'}
        summary['fit'][key]['n_fits'] = len(r['fits'])
    return summary


def tables(summary):
    out = []
    for game in ('ld6', 'leduc', 'kuhn13'):
        e = {b: summary['exact'].get(f'{game}/{b}') for b in ORDER}
        if not any(e.values()):
            continue
        n = {t: summary['native'].get(f'{game}/{t}') for t in ('materialized', 'procedural')}
        out.append(f'\n### {game}\n')
        out.append('| Measure | ' + ' | '.join(LABEL[b] for b in ORDER) + ' |')
        out.append('|---|' + '---:|' * len(ORDER))

        def line(label, key, f):
            out.append(f'| {label} | ' + ' | '.join(f(e[b].get(key)) if e[b] else 'n/a' for b in ORDER) + ' |')

        line('Initialization / topology construction', 'init_seconds', fmt_time)
        line('JIT warmup', 'warmup_seconds', fmt_time)
        line('PDCFR+ round (median)', 'round_seconds', fmt_time)
        out.append('| Rounds / s | ' + ' | '.join(f"{1/e[b]['round_seconds']:.4g}" if e[b] else 'n/a'
                                                  for b in ORDER) + ' |')
        line('ns per history per round', 'ns_per_history_per_round', lambda x: f'{x:.4g}' if x else 'n/a')
        line('Exact best response (exploitability)', 'best_response_seconds', fmt_time)
        line('Belief / value / CFV targets', 'targets_seconds', fmt_time)
        line('Target adapter construction', 'target_init_seconds', fmt_time)
        line('Topology arrays', 'topology_bytes', fmt_bytes)
        line('Strategic state', 'strategic_bytes', fmt_bytes)
        line('Peak RSS (process)', 'peak_rss_bytes', fmt_bytes)
        loads = [e[b]['load'] for b in ORDER if e[b]]
        out.append(f"\nHost 1-min load during these runs: {min(l[0] for l in loads):.2f}–{max(l[1] for l in loads):.2f} "
                   f"on 4 cores; medians of {max(e[b]['samples'] for b in ORDER if e[b])} process repeats.\n")
        if all(n.values()):
            out.append('Native driver (`negamix_bench`, no Python):\n')
            out.append('| Measure | C++ materialized | C++ procedural |')
            out.append('|---|---:|---:|')
            for label, key, f in (
                    ('Discovery (public tree, information sets)', 'discovery_seconds', fmt_time),
                    ('Materialization (history arrays)', 'materialize_seconds', fmt_time),
                    ('First round (cold)', 'first_round_seconds', fmt_time),
                    ('PDCFR+ round (median)', 'round_seconds', fmt_time),
                    ('ns per history per round', 'ns_per_history_per_round', lambda x: f'{x:.4g}'),
                    ('ns per history per pass', 'ns_per_history_pass', lambda x: f'{x:.4g}'),
                    ('Successor generation, full tree', 'successor_seconds', fmt_time),
                    ('Successor generation, ns per history', 'successor_ns_per_history', lambda x: f'{x:.4g}'),
                    ('Best response', 'best_response_seconds', fmt_time),
                    ('Public tables (beliefs) construction', 'public_tables_seconds', fmt_time),
                    ('Reach (inputs)', 'inputs_seconds', fmt_time),
                    ('Targets', 'targets_seconds', fmt_time),
                    ('Topology arrays', 'topology_bytes', fmt_bytes),
                    ('Implicit representation (public tree, info table)', 'representation_bytes', fmt_bytes),
                    ('Public belief tables', 'public_table_bytes', fmt_bytes),
                    ('Strategic state', 'strategic_bytes', fmt_bytes),
                    ('Traversal scratch', 'scratch_bytes', fmt_bytes),
                    ('Allocations in timed rounds / best responses', 'allocations_training', lambda x: f'{x:.0f}'),
                    ('Allocations per target call (output arrays)', 'allocations_targets_per_call',
                     lambda x: f'{x:.0f}'),
                    ('Peak RSS (process)', 'peak_rss_bytes', fmt_bytes)):
                out.append(f'| {label} | {f(n["materialized"][key])} | {f(n["procedural"][key])} |')
    if summary['paired']:
        out.append('\n### Paired, interleaved measurement (one process, backends alternate every round)\n')
        out.append('| Game | Iterations | numba round | C++ materialized round | C++ procedural round | '
                   'C++ mat. / numba | C++ proc. / numba | C++ proc. / C++ mat. | numba BR | C++ mat. BR | '
                   'C++ proc. BR | proc. / mat. BR | Load |')
        out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
        for game in ('ld6', 'leduc', 'kuhn13'):
            r = summary['paired'].get(game)
            if r is None:
                continue
            out.append(f"| {game} | {r['iterations']} | {fmt_time(r['numba/round_seconds'])} | "
                       f"{fmt_time(r['cpp-materialized/round_seconds'])} | {fmt_time(r['cpp-procedural/round_seconds'])} | "
                       f"{r['cpp-materialized/round_ratio_to_numba']:.3g} | {r['cpp-procedural/round_ratio_to_numba']:.3g} | "
                       f"{r['procedural_over_materialized/round']:.3g} | {fmt_time(r['numba/exploit_seconds'])} | "
                       f"{fmt_time(r['cpp-materialized/exploit_seconds'])} | {fmt_time(r['cpp-procedural/exploit_seconds'])} | "
                       f"{r['procedural_over_materialized/exploit']:.3g} | "
                       f"{r['load_before'][0]:.2f}–{r['load_after'][0]:.2f} |")
    if summary['fit']:
        out.append('\n### End-to-end neural batches\n')
        out.append('| Game | Loop | Topology | Construction | Batch (update + evaluation) | Strategic rounds | '
                   'Targets + fits | Evaluation | Peak RSS | Fits |')
        out.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for key, r in summary['fit'].items():
            update = r['median_update_seconds']
            rest = update - r['median_training_seconds']
            out.append(f"| {r['game']} | {r['loop']} | {r['topology']} | {fmt_time(r['construction_seconds'])} | "
                       f"{fmt_time(r['median_batch_seconds'])} | {fmt_time(r['median_training_seconds'])} | "
                       f"{fmt_time(rest)} | {fmt_time(r['median_evaluation_seconds'])} | "
                       f"{fmt_bytes(r['peak_rss_bytes'])} | {r['n_fits']} |")
    return '\n'.join(out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'results/cpp-procedural')
    args = parser.parse_args()
    summary = summarize(args.directory)
    (args.directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(tables(summary))


if __name__ == '__main__':
    main()
