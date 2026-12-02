# SPDX-License-Identifier: BSL-1.0
"""S5 tables: outcome instrumentation (S5-0), historical replay (S5a), compact commitments (S5b), scaling (S5c).

Usage: python training/report_native_search_s5.py results/native-search
"""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

from report_native_search import fmt, load_runs, milli, size, table

COMPARED = ('exploit_deployed', 'exploit_resolve', 'exploit_current')


def certificate(row):
    c = dict(row['certificate'] or {})
    c.pop('first_certified_improvement_seconds', None)  # wall time
    return c


def s5_0(root):
    runs = load_runs(root / 's5' / 's5-0' / 'raw')
    s4 = load_runs(root / 's4' / 'raw')
    body = []
    for k, rows in runs.items():
        ref = s4.get(k)
        same = None
        if ref is not None:
            same = len(ref) == len(rows) and all(
                all(a[f] == b[f] for f in COMPARED) and certificate(a) == certificate(b)
                and a['work']['total_histories'] == b['work']['total_histories']
                and a['diagnostics'] == b['diagnostics']
                for a, b in zip(ref, rows))
        last = rows[-1]
        o = last['evaluation_outcomes']
        c = o['counts']
        ex, un, ac = o['exhausted'], o['untested'], o['accepted']
        body.append([k, 'identical' if same else ('-' if same is None else 'DIFFERENT'), o['evaluations'],
                     c['reuse_accepted'], c['early_accepted'], c['max_satisfied'], c['max_exhausted'], c['max_untested'],
                     c['unreached'], c['cache'], f"{c['max_exhausted'] / o['evaluations']:.3f}",
                     '-' if ex is None else f"{fmt(ex['q50'], 2)} / {fmt(ex['q90'], 2)} / {fmt(ex['q99'], 2)} / {fmt(ex['max'], 2)}",
                     '-' if un is None else f"{fmt(un['q50'], 2)} / {fmt(un['q90'], 2)} / {fmt(un['max'], 2)}",
                     '-' if ac is None else fmt(ac['max'], 2), fmt(milli(last['exploit_deployed']))])
    return ['## S5-0: tolerance satisfied vs budget exhausted (S4 reference rows re-run)', '',
            table(['Run', 'Trajectory vs S4 trace', 'Evaluations', 'Reuse accepted', 'Early accepted',
                   'Max, gap ≤ τ', 'Max, exhausted (gap > τ)', 'Max, no τ', 'Unreached', 'Cache',
                   'Exhausted share', 'Exhausted residual gap q50 / q90 / q99 / max',
                   'Untested gap q50 / q90 / max', 'Accepted gap max', 'Deployed (final)'], body), '']


def s5a(root):
    p = root / 's5' / 's5a' / 'replay.json'
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    body = []
    for r in rows:
        body.append([f"{r['game']} {r['horizon']}", r['rounds'], f"{r['rows_below']} / {r['rows']}",
                     'bitwise' if r['parity'] else 'DIFFERENT', size(r['prefix_strategic']), size(r['continuation_policies']),
                     size(r['oracle']), size(r['replay_log']), f"{r['replay_log'] / max(r['rounds'], 1):.0f}",
                     size(r['checkpoint_evaluator']), f"{r['solves']} / {r['updates']}", fmt(r['replay_seconds'], 3),
                     fmt(r['search_seconds'], 3), size(r['full_strategic']),
                     '-' if 'query_rerun_seconds' not in r else f"{fmt(r['query_rerun_seconds'], 3)} s, {size(r['query_accumulator_bytes'])}"])
    return ['## S5a: exact historical replay (fixed reference rule)', '',
            table(['Game, cut', 'Rounds', 'Rows below / rows', 'Replay vs oracle', 'Prefix strategic',
                   'Last continuation per state (reuse)', 'Oracle average', 'Replay log', 'Log bytes per round',
                   'Checkpoint (evaluator)', 'Logged solves / updates', 'Replay seconds', 'Search seconds',
                   'Full-depth strategic', 'Query-time re-run (one state): time, accumulator'], body), '']


def report(root):
    root = Path(root)
    lines = ['# S5 results', '']
    if (root / 's5' / 's5-0' / 'raw').exists():
        lines += s5_0(root)
    lines += s5a(root)
    for extra in ('s5a.md', 's5b.md', 's5c.md'):
        p = root / 's5' / extra
        if p.exists():
            lines += [p.read_text()]
    (root / 's5' / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', default='results/native-search')
    args = parser.parse_args()
    report(args.root)


if __name__ == '__main__':
    main()
