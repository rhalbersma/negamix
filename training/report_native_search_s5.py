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


def s5b(root):
    p = root / 's5' / 's5b' / 'witnesses.json'
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    names = ('oracle', 'resolve', 'gadget-exact', 'gadget-run', 'trunk-LP')
    body, safety, deter = [], [], []
    for r in rows:
        w = r['witnesses']
        body.append([f"{r['game']} {r['horizon']}", r['rounds'], f"{r['rows_below']} / {r['rows']}",
                     size(r['oracle_bytes']), size(r['commitment_bytes'])]
                    + [fmt(milli(w[n]['exploit'])) if n in w else '-' for n in names]
                    + [fmt(milli(r['running_certificate']['exploit'])),
                       f"{fmt(r['lp']['gadget-exact']['seconds'], 2)} / {fmt(r['lp']['trunk-LP']['seconds'], 2)}",
                       f"{r['search_seconds']:.2f} / {r['search_seconds_with_commitments']:.2f}"])
        probe = r['tiny_probe']
        safety.append([f"{r['game']} {r['horizon']}", 'yes' if r['trajectory_unchanged'] else 'NO',
                       'bitwise' if r['replay_bitwise'] else 'DIFFERENT', f"{r['zero_mass']} / {r['tiny_mass']} / {r['pairs']}",
                       f"{r['bound_minus_exact']['min']:.1e} / {r['bound_minus_exact']['max']:.1e}"]
                      + [f"{w[n]['violation']:.1e}" if n in w else '-' for n in ('resolve', 'gadget-exact', 'gadget-run', 'trunk-LP')]
                      + [f"{max((x['violation_relative'] for x in probe if x['normalize'] and 'violation_relative' in x), default=0.):.1e} / "
                         f"{max((x['violation_relative'] for x in probe if not x['normalize'] and 'violation_relative' in x), default=0.):.1e}"])
        for n in names:
            d = w[n]['diagnostics'] if n in w else None
            if d:
                deter.append([f"{r['game']} {r['horizon']}", n] + [
                    f"{d[o]['margin_brcont']:+.4f} / {d[o]['forced_margin_brcont']:+.4f} / {milli(d[o]['gain']):.2f}"
                    for o in sorted(d, key=int)])
    return ['## S5b: compact commitments, exact LP witnesses at the deployed prefix', '',
            table(['Game, cut', 'Rounds', 'Rows below / rows', 'Oracle bytes', 'Commitment bytes (running bound)',
                   'Oracle', 'Re-solve (S2)', 'Gadget, exact CFVs', 'Gadget, running bound', 'Trunk-conditioned LP',
                   'Running-bound certificate', 'LP seconds: gadgets / trunk LP', 'Search seconds: plain / with bound'],
                  body), '',
            'Exploitability in milli-units (Leduc: mBB). Gadget witnesses: max-margin LP per (boundary state, seat).', '',
            table(['Game, cut', 'Trajectory unchanged', 'Replay', '(state, seat) zero / tiny mass / all',
                   'Running bound − exact CFV min / max', 'Per-type excess over the commitment: re-solve',
                   'gadget exact', 'gadget running', 'trunk LP', 'Tiny-range probe (×1e-9) relative excess: normalized / raw'],
                  safety), '',
            table(['Game, cut', 'Witness', 'obs 50 (or 2): margin BR-cont / forced / gain mBB', 'obs 53'], deter), '']


def s5c(root):
    p = root / 's5' / 's5c' / 'scaling.json'
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    full = {r['game']: r['full_strategic'] for r in data['memory'] if r['horizon'] == 'full'}
    body = []
    for r in data['memory']:
        if r['horizon'] == 'full':
            body.append([r['game'], 'full', r['rows'], r['rows'], 0, 0, 0, 0, size(r['full_strategic']), '-', '-', '-', '-', '-', '-'])
            continue
        w8 = r['width'] * 8
        implemented = r['prefix_strategic'] + r['solver_tables'] + r['rows_below'] * w8 + r['oracle']
        minimal = r['prefix_strategic'] + 2 * r['rows_below'] * w8
        persistent = r['prefix_strategic'] + r['commitments']
        transient = 5 * r['max_state_rows'] * w8
        f = full[r['game']]
        body.append([r['game'], r['horizon'], r['rows'], r['prefix_rows'], r['rows_below'], r['boundary_states'], r['types'],
                     r['max_state_rows'], size(f), size(implemented), size(minimal), size(persistent), size(transient),
                     f"{f / (persistent + transient):.2f}",
                     f"{size(r['evaluator_topology_procedural'])} / {size(r['evaluator_topology_materialized'])}"])
    work = []
    for a in data['always']:
        x, y = a['always'], a['fixed']
        work.append([f"{a['game']} {a['horizon']}", a['rounds'], f"{x['total_histories'] / y['total_histories']:.1f}",
                     f"{x['seconds']:.2f} / {y['seconds']:.2f}", fmt(milli(y['exploit_oracle'])),
                     fmt(milli(y['exploit_gadget_running'])), fmt(milli(y['certificate'])), fmt(milli(x['exploit_oracle'])),
                     fmt(milli(x['exploit_gadget_running'])), fmt(milli(x['certificate']))])
    return ['## S5c: asymptotic memory', '',
            table(['Game', 'Cut', 'N rows', 'P prefix', 'B below', 'States', 'T types', 'max_b rows', 'Full depth 4Nw',
                   'As implemented (oracle, reuse)', 'Minimal with oracle and reuse 4Pw + 2Bw',
                   'Always-solve + commitment: persistent 4Pw + 8(T + 2 states)', 'transient 5 max_b w', 'Full ÷ peak',
                   'Evaluator topology procedural / materialized'], body), '',
            table(['Game, cut', 'Rounds', 'Always-solve ÷ fixed-rule histories', 'Seconds always / fixed',
                   'Fixed: oracle', 'Fixed: gadget (running)', 'Fixed: certificate', 'Always: oracle',
                   'Always: gadget (running)', 'Always: certificate'], work), '']


def report(root):
    root = Path(root)
    lines = ['# S5 results', '']
    if (root / 's5' / 's5-0' / 'raw').exists():
        lines += s5_0(root)
    lines += s5a(root)
    lines += s5b(root)
    lines += s5c(root)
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
