# SPDX-License-Identifier: BSL-1.0
"""S4 tables: adaptive continuation budgets, acceptance and error control.

Usage: python training/report_native_search_s4.py results/native-search/s4
Exploitability in mBB/hand (Leduc) or milli-units (LD6) of the deployed profile (exact complete-strategy average).
Work = search histories (prefix backups, setup, nested solves and checks, provisional re-evaluations including the
rejected ones); deployment solves are excluded. Persistent = prefix optimizer state + continuation-average oracle
(constant-factor saving against full depth, no asymptotic saving: the oracle scales with the full-game rows below the
horizon); transient = nested solver tables + evaluator and traversal scratch.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from report_native_search import fmt, load_runs, milli, size, table


def margins(row, kind='deployed'):
    out = []
    for d in (row['diagnostics'] or {}).get(kind, []):
        forced = d.get('forced', {}).get('max_margin_brcont')
        out.append(f"{d['observation']}: {fmt(d['max_margin_brcont'], 2)} / {fmt(forced, 2)}")
    return '; '.join(out) if out else '-'


def setting_table(runs, prefix, budgets):
    keys = sorted(k for k in runs if k.startswith(prefix))
    base = runs.get(prefix + 'always')
    body = []
    for k in keys:
        rows = runs[k]
        last = rows[-1]
        w = last['work']
        best = min(rows, key=lambda r: r['exploit_deployed'])
        cells = [k.removeprefix(prefix)]
        for b in budgets:
            r = [x for x in rows if x['rounds'] == b]
            cells.append(fmt(milli(r[-1]['exploit_deployed'])) if r else '-')
        cert = last['certificate'] or {}
        cells += [fmt(milli(last['exploit_current'])), fmt(milli(cert.get('pinned_loss'))), fmt(w['total_histories']),
                  f"{w['total_histories'] / base[-1]['work']['total_histories']:.2f}" if base else '-',
                  fmt(w['nested_iterations']), fmt(w['nested_solves']),
                  f"{w.get('provisional_accepted', 0)} / {w.get('provisional_evaluations', 0)}",
                  fmt(w.get('early_accepted', 0)), fmt(w.get('provisional_wasted', 0)),
                  fmt(w.get('tremble_rejections', 0)), fmt(w.get('accepted_error', 0.), 3),
                  fmt(last['seconds']['search'] + last['seconds']['setup'], 3), size(last['persistent_bytes']),
                  size(last['memory_peak']['evaluator_strategic'] - last['memory_peak']['continuation_average']
                       + last['memory_peak']['evaluator_working'] + last['memory_peak']['working']),
                  margins(last)]
        body.append(cells)
    return table(['Configuration'] + [f'deployed @{b}' for b in budgets] +
                 ['current', 'pinned loss', 'work', 'work / always', 'nested iterations', 'fresh solves',
                  'reuse accepted / tried', 'early accepted', 'rejected provisional work', 'typed rejections',
                  'accepted error (gap x mass)', 'seconds', 'persistent (constant-factor)', 'peak transient',
                  'obs margin: BR cont. / deviator-forced'], body)


def matched(runs, prefix, levels):
    body = []
    for k in sorted(k for k in runs if k.startswith(prefix)):
        cells = [k.removeprefix(prefix)]
        for level in levels:
            hit = [r for r in runs[k] if r['exploit_deployed'] <= level]
            cells.append(f"{fmt(hit[0]['work']['total_histories'])} (r{hit[0]['rounds']})" if hit else '-')
        body.append(cells)
    return table(['Configuration'] + [f'work to deployed ≤ {fmt(milli(x))}' for x in levels], body)


def report(directory):
    directory = Path(directory)
    runs = load_runs(directory / 'raw')
    lines = ['# S4 results: adaptive continuation budgets, acceptance and error control', '', __doc__.split('\n\n', 1)[1], '']
    for name, prefix, budgets, levels in (('Leduc round', 'leduc-round-', (64, 256, 1024), (.03, .01, .007)),
                                          ('Leduc d2', 'leduc-d2-', (64, 256, 1024), (.03, .01, .006)),
                                          ('Leduc d4', 'leduc-d4-', (64, 256, 1024), (.1, .05, .025)),
                                          ('LD6 d4 (nested 32)', 'ld6-d4-', (8, 16, 32), (.05, .01, .006))):
        if not any(k.startswith(prefix) for k in runs):
            continue
        lines += [f'## {name}', '', setting_table(runs, prefix, budgets), '',
                  'Search work to first reach a deployed exploitability level:', '', matched(runs, prefix, levels), '']
    for k in ('leduc-full', 'ld6-full'):
        if k in runs:
            r = runs[k][-1]
            lines.append(f"- `{k}`: deployed {fmt(milli(r['exploit_deployed']))} after {r['rounds']} rounds, work "
                         f"{fmt(r['work']['total_histories'])}, {fmt(r['seconds']['search'], 3)} s, persistent "
                         f"{size(r['persistent_bytes'])}.")
    lines.append('')
    typed = directory / 'typed-errors.json'
    if typed.exists():
        data = json.loads(typed.read_text())
        body = []
        for c in data['controls']:
            body.append([c['control'], c['epsilon'], c.get('present', c.get('iterations')), fmt(c['reuse_gap'], 3),
                         fmt(c['floored_gap'], 3), fmt(c['uniform_tremble_gap'], 3),
                         fmt(c.get('reused_B_value', c.get('reused_K_deviation')), 4),
                         fmt(c.get('positive_range_limit', c.get('lp_positive_range_limit')), 3),
                         fmt(c['typed_error_reused'], 3)])
        lines += ['## S4b controls: reused continuation at a tiny positive range', '',
                  table(['Control', 'eps', 'present / iterations', 'ranged gap', 'floored-range gap (typed criterion)',
                         'uniform-tremble gap', 'typed value used', 'positive-range limit', 'typed error'], body), '']
        agg = {}
        for s in data['trajectories']:
            key = (s['config'], s['horizon'])
            a = agg.setdefault(key, dict(n=0, gap=0., pos=0., low=0., zero=0., zout=0., lowc=0, zeroc=0, dep=None, abs=0.))
            a['n'] += 1
            a['gap'] = max(a['gap'], s['max_gap'])
            a['abs'] += s['sum_absolute_gap']
            a['pos'] = max(a['pos'], s['positive_max_error'])
            a['low'] = max(a['low'], s['low_max_error'])
            a['zero'] = max(a['zero'], s['zero_max_error'])
            a['zout'] = max(a['zout'], s['zero_max_outside'])
            a['lowc'] += s['low_count']
            a['zeroc'] += s['zero_count']
            a['dep'] = s['deployed']
        body = [[c, h, a['n'], fmt(a['gap'], 3), fmt(a['abs'] / a['n'], 3), fmt(a['pos'], 3), f"{fmt(a['low'], 3)} ({a['lowc']})",
                 f"{fmt(a['zero'], 3)} ({a['zeroc']})", fmt(a['zout'], 3), fmt(milli(a['dep']))]
                for (c, h), a in agg.items()]
        lines += ['## S4b trajectories: errors of the evaluations actually committed (sampled every 32 rounds, 256 rounds)',
                  '', table(['Configuration', 'Cut', 'Samples', 'max ranged gap', 'mean Σ gap x mass',
                             'max typed error, positive range', 'low range (count)', 'zero range (count)',
                             'zero range: outside LP witness interval', 'deployed @256'], body), '']
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default='results/native-search/s4')
    args = parser.parse_args()
    report(args.directory)


if __name__ == '__main__':
    main()
