# SPDX-License-Identifier: BSL-1.0
"""Tables for results/lp3-consistent-gpi: python summarize.py DIR [DIR ...] > tables.md

Reads every DIR/<run>/log.jsonl(.gz). Exploitability is NashConv/2 in tree payoff units (#145/#156 unit).
* first crossing: first evaluated generation at or below the threshold (evaluation every generation here);
* sustained (repo gate, quadrant_matrix.gate / docs/ld6-four-quadrant.md): the generation that ends the first run
  of 32 consecutive evaluations at or below the threshold; '-' if none;
* matched wall: value at the last evaluation whose train_wall (self-play + search + fit, evaluation excluded) is
  <= the smallest final train_wall among the arms compared; matched rows likewise with NNUE search forward rows.
"""

import gzip
import json
from pathlib import Path
import sys

import numpy as np

METRICS = ('expl_zero_ply', 'expl_search_average', 'expl_deployed', 'expl_step_sampled', 'expl_round_average',
           'expl_round_sampled')
SHORT = dict(expl_zero_ply='zp', expl_search_average='search(step avg)', expl_deployed='deployed',
             expl_step_sampled='step smp', expl_round_average='round avg', expl_round_sampled='round smp')
THRESH = (0.3, 0.2, 0.1)
WINDOW = 32


def load(run):
    f = run / 'log.jsonl.gz'
    op = gzip.open if f.exists() else open
    f = f if f.exists() else run / 'log.jsonl'
    with op(f, 'rt') as fh:
        return [json.loads(x) for x in fh]


def first_cross(rows, key, thr):
    for r in rows:
        if key in r and r['gen'] > 0 and r[key] <= thr:
            return r['gen']
    return None


def sustained(rows, key, thr, window=WINDOW):
    run = 0
    for r in rows:
        if key not in r or r['gen'] == 0:
            continue
        run = run + 1 if r[key] <= thr else 0
        if run >= window:
            return r['gen']
    return None


def at(rows, axis, limit, key):
    cand = [r for r in rows if key in r and r.get(axis, 0) <= limit + 1e-9]
    return cand[-1][key] if cand else float('nan')


def fmt(x, nd=3):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def main(dirs):
    runs = {}
    for d in dirs:
        for run in sorted(Path(d).iterdir()):
            if run.is_dir() and (any(run.glob('log.jsonl*'))):
                rows = load(run)
                if len(rows) > 2:                      # skip runs that have barely started
                    runs[f'{Path(d).name}/{run.name}'] = rows
    arms = {}
    for name, rows in runs.items():
        arms.setdefault(name.rsplit('_s', 1)[0], []).append((name, rows))
    print('## Final generation and late windows (per seed)\n')
    print('| run | gens | games | ' + ' | '.join(SHORT[m] + ' final' for m in METRICS)
          + ' | deployed mean last 10 | deployed max last 3 | zp max last 3 | train wall s | search NNUE rows |')
    print('|' + '---|' * (5 + len(METRICS) + 3))
    for name, rows in runs.items():
        last = rows[-1]
        dep = [r['expl_deployed'] for r in rows if 'expl_deployed' in r and r['gen'] > 0]
        zp = [r['expl_zero_ply'] for r in rows if r['gen'] > 0]
        print(f"| {name} | {last['gen']} | {last['games']} | "
              + ' | '.join(fmt(last.get(m)) for m in METRICS)
              + f" | {fmt(float(np.mean(dep[-10:])) if dep else None)} | {fmt(max(dep[-3:]) if dep else None)}"
              f" | {fmt(max(zp[-3:]))} | {last.get('train_wall', 0):.0f} | {last.get('forward_rows_total', 0)} |")
    print('\n## Arm means over seeds\n')
    print('| arm | seeds | ' + ' | '.join(SHORT[m] for m in METRICS) + ' | deployed @3200 games | zp @3200 games'
          ' | zp mean last 10 | deployed mean last 10 | round avg mean last 10 |')
    print('|' + '---|' * (2 + len(METRICS) + 5))
    for arm, members in arms.items():
        vals = [np.mean([rows[-1].get(m, np.nan) for _, rows in members]) for m in METRICS]
        d32 = np.mean([at(rows, 'games', 3200, 'expl_deployed') for _, rows in members])
        z32 = np.mean([at(rows, 'games', 3200, 'expl_zero_ply') for _, rows in members])
        late = [np.mean([np.mean([r[m] for r in rows if m in r and r['gen'] > 0][-10:]) for _, rows in members])
                for m in ('expl_zero_ply', 'expl_deployed', 'expl_round_average')]
        print(f'| {arm} | {len(members)} | ' + ' | '.join(fmt(float(v)) for v in vals)
              + f' | {fmt(float(d32))} | {fmt(float(z32))} | ' + ' | '.join(fmt(float(v)) for v in late) + ' |')
    print(f'\n## Crossings (first / sustained = end of the first {WINDOW} consecutive evaluations at or below)\n')
    print('| run | metric | ' + ' | '.join(f'<= {t} first / sustained' for t in THRESH) + ' |')
    print('|' + '---|' * (2 + len(THRESH)))
    for name, rows in runs.items():
        for m in ('expl_zero_ply', 'expl_deployed'):
            print(f'| {name} | {SHORT[m]} | ' + ' | '.join(
                f'{fmt(first_cross(rows, m, t))} / {fmt(sustained(rows, m, t))}' for t in THRESH) + ' |')
    print(f'\n## Best sustained level: min over windows of {WINDOW} consecutive evaluations of the window max\n')
    print('| run | zp | deployed | round avg | search(step avg) |')
    print('|---|---|---|---|---|')
    for name, rows in runs.items():
        cells = []
        for m in ('expl_zero_ply', 'expl_deployed', 'expl_round_average', 'expl_search_average'):
            v = [r[m] for r in rows if m in r and r['gen'] > 0]
            cells.append(fmt(min(max(v[i:i + WINDOW]) for i in range(len(v) - WINDOW + 1))
                             if len(v) >= WINDOW else None))
        print(f'| {name} | ' + ' | '.join(cells) + ' |')
    for axis, label in (('train_wall', 'matched train wall time'), ('forward_rows_total', 'matched NNUE search rows')):
        limit = min(rows[-1].get(axis, 0) for rows in runs.values())
        print(f'\n## At {label} (limit = smallest final across runs: {limit:.0f})\n')
        print('| arm | ' + ' | '.join(f'{SHORT[m]}' for m in ('expl_zero_ply', 'expl_deployed')) + ' | games reached |')
        print('|---|---|---|---|')
        for arm, members in arms.items():
            z = np.mean([at(rows, axis, limit, 'expl_zero_ply') for _, rows in members])
            dpl = np.mean([at(rows, axis, limit, 'expl_deployed') for _, rows in members])
            gm = np.mean([at(rows, axis, limit, 'games') for _, rows in members])
            print(f'| {arm} | {fmt(float(z))} | {fmt(float(dpl))} | {gm:.0f} |')
    print('\n## Curves (arm mean over seeds; every 5 generations)\n')
    print('| arm | gen | games | train wall s | NNUE rows | zp | deployed | search(step avg) | zero-range BR targets/gen |')
    print('|---|---|---|---|---|---|---|---|---|')
    for arm, members in arms.items():
        n = min(len(rows) for _, rows in members)
        for i in range(0, n, 5):
            rs = [rows[i] for _, rows in members]
            def mean(k):
                v = [r[k] for r in rs if k in r]
                return float(np.mean(v)) if v else None
            print(f"| {arm} | {rs[0]['gen']} | {rs[0]['games']} | {fmt(mean('train_wall'), 0)} | "
                  f"{fmt(mean('forward_rows_total'), 0)} | {fmt(mean('expl_zero_ply'))} | "
                  f"{fmt(mean('expl_deployed'))} | {fmt(mean('expl_search_average'))} | "
                  f"{fmt(mean('search_zero_range_value_targets'), 0)} |")
    print('\n## Work per generation (arm mean over seeds and generations)\n')
    keys = ('search_searches', 'search_full_depth', 'root_records', 'internal_records', 'outcome_targets',
            'frac_value_targets_terminal_return', 'forward_rows_search', 'search_expanded_nodes')
    print('| arm | ' + ' | '.join(keys) + ' |')
    print('|' + '---|' * (1 + len(keys)))
    for arm, members in arms.items():
        vals = [np.mean([r.get(k, 0) for _, rows in members for r in rows if r['gen'] > 0]) for k in keys]
        print(f'| {arm} | ' + ' | '.join(f'{v:.3g}' for v in vals) + ' |')


if __name__ == '__main__':
    main(sys.argv[1:])
