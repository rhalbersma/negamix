"""Summarize LD6 Q3 runs against the KP13 and Leduc Q3 archives. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from quadrant_matrix import gate, read_trace


WINDOW = 32
LEVELS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
HISTORIES = dict(ld6=352945, kuhn13=1405, leduc=1936)
KEYS = ('rounds', 'adam_steps', 'seconds', 'fit_seconds', 'training_seconds', 'evaluation_seconds',
        'training_history_passes', 'evaluation_history_passes', 'deployed', 'peak_rss_bytes')


def point(row, histories, batch=17):
    out = {k: row[k] for k in KEYS}
    out['fits'] = row['rounds'] // batch
    out['training_history_visits'] = row['training_history_passes'] * histories
    out['evaluation_history_visits'] = row['evaluation_history_passes'] * histories
    return out


def summarize(path, game):
    rows = read_trace(path)
    fits = rows[1:]
    histories = HISTORIES[game]
    first, sustained = {}, {}
    for level in LEVELS:
        hit = next((r for r in fits if r['deployed'] < level), None)
        first[str(level)] = None if hit is None else point(hit, histories)
        row, _ = gate(fits, level, WINDOW)
        sustained[str(level)] = None if row is None else point(row, histories)
    tail = [r['deployed'] for r in fits[-WINDOW:]]
    worst = max(tail) if len(tail) == WINDOW else None
    last = rows[-1]
    n = len(fits)
    return dict(
        game=game, path=str(path), fits=n, last=last, histories=histories,
        first_crossing=first, first_sustained_gate=sustained, final_window_worst_deployed=worst,
        final_window_sustains=[level for level in LEVELS if worst is not None and worst < level],
        best_sustained_threshold=min((level for level in LEVELS if worst is not None and worst < level),
                                     default=None),
        final_window_worst=dict(current=max(r['current'] for r in fits[-WINDOW:]),
                                exact_proposal=max(r['exact_proposal'] for r in fits[-WINDOW:]),
                                exact_average=max(r['exact_average'] for r in fits[-WINDOW:]),
                                average_max_tv=max(r['average_max_tv'] for r in fits[-WINDOW:])),
        per_fit_seconds=dict(fit=last['fit_seconds'] / n, training=last['training_seconds'] / n,
                             evaluation=last['evaluation_seconds'] / n, total=last['seconds'] / n),
        network_parameters_per_net=last['network_bytes'] // 16,
        memory=dict(strategic_bytes=last['strategic_bytes'], topology_array_bytes=last['topology_array_bytes'],
                    network_parameter_bytes=last['network_bytes'], peak_rss_bytes=last['peak_rss_bytes']))


def windows(root, q3):
    """Q4 parity windows, plus agreement of each window's Q3 side with the long Q3 trace."""
    fields = ('rounds', 'adam_steps', 'current', 'deployed', 'exact_proposal', 'exact_average',
              'current_mean_tv', 'current_max_tv', 'average_mean_tv', 'average_max_tv')
    out = {}
    for path in sorted(root.glob('ld6-*.json')):
        w = json.loads(path.read_text())
        trace = {r['rounds']: r for r in read_trace(q3 / f"ld6-{w['seed']}" / 'trace.jsonl.gz')}
        matched = [r for r in w['rows'] if r['rounds'] in trace]
        out[path.stem] = dict(
            {k: w[k] for k in ('seed', 'start', 'fits', 'end_rounds', 'compared_events', 'mismatches',
                               'evaluator_rows_differing', 'final', 'bitwise', 'q3_seconds', 'q4_seconds')},
            q4_seconds_per_fit=w['q4_seconds'] / w['fits'], q3_seconds_per_fit=w['q3_seconds'] / w['fits'],
            rows_in_long_q3_trace=len(matched),
            long_q3_trace_identical=all(r[f] == trace[r['rounds']][f] for r in matched for f in fields),
            deployed_range=[min(r['deployed'] for r in w['rows']), max(r['deployed'] for r in w['rows'])])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--ld6', type=Path, default=Path('results/ld6-four-quadrant/q3'))
    parser.add_argument('--archive', type=Path,
                        default=Path('results/four-quadrant-completion/q3-persistent'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', type=Path, help='Q4 window directory; writes <output>.windows.json')
    args = parser.parse_args()
    if args.windows is not None:
        result = windows(args.windows, args.ld6)
        args.output.write_text(json.dumps(result, indent=1) + '\n')
        for name, w in result.items():
            print(name, w['bitwise'], w['compared_events'], w['long_q3_trace_identical'],
                  w['rows_in_long_q3_trace'], round(w['q4_seconds_per_fit'], 1), flush=True)
        return
    runs = {}
    for seed in (0, 42):
        runs[f'ld6-{seed}'] = summarize(args.ld6 / f'ld6-{seed}' / 'trace.jsonl', 'ld6')
        for game in ('kuhn13', 'leduc'):
            runs[f'{game}-{seed}'] = summarize(args.archive / f'{game}-{seed}' / 'trace.jsonl.gz', game)
    args.output.write_text(json.dumps(runs, indent=1) + '\n')
    for name, r in runs.items():
        cross = {k: (None if v is None else v['rounds']) for k, v in r['first_crossing'].items()}
        gated = {k: (None if v is None else v['rounds']) for k, v in r['first_sustained_gate'].items()}
        print(name, r['fits'], r['last']['deployed'], 'first', cross, 'sustained', gated,
              'best', r['best_sustained_threshold'], flush=True)


if __name__ == '__main__':
    main()
