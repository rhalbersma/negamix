"""Generate optimizer comparison tables and figures. SPDX-License-Identifier: BSL-1.0."""

import argparse
import csv
import gzip
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


TARGETS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
METHODS = {'cfr+': '#353b74', 'dcfr': '#875299', 'dcfr+': '#cf6109',
           'pdcfr+': '#007d75', 'dcfr+-reference-code': '#9b8e3b'}


def load_tree(root):
    runs = {}
    for folder in ('matched', 'warm', 'neural'):
        for file in sorted((root / folder).glob('*.jsonl.gz')):
            with gzip.open(file, 'rt') as stream:
                data = [json.loads(line) for line in stream]
            for regime, rows in groupby(data, key=lambda x: x.get('regime', 'analytic')):
                rows = list(rows)
                first = rows[0]
                runs[(folder, first['game'], first['seed'], first['method'], regime)] = rows
    return runs


def first_sustained(rows, key, gate):
    bad = [i for i, row in enumerate(rows) if row[key] > gate]
    start = bad[-1] + 1 if bad else 0
    return rows[start] if start + 3 <= len(rows) else None


def cost(row, column):
    if column == 'total_seconds':
        return row['seconds'] + row.get('certificate_seconds', 0.)
    return row.get(column, row.get('tree_passes'))


def tabulate(runs):
    for (group, game, seed, method, regime), rows in runs.items():
        fields = ['average', 'current']
        if regime == 'fallback':
            fields += ['deployed']
        for field in fields:
            for gate in TARGETS:
                first = next((r for r in rows if r[field] <= gate), None)
                stable = first_sustained(rows, field, gate)
                result = dict(group=group, game=game, seed=seed, method=method, regime=regime,
                              metric=field, target=gate, last_iteration=rows[-1]['iteration'],
                              end_exploit=rows[-1][field], peak_exploit=max(r[field] for r in rows),
                              initial=rows[0].get('initial'), final_seconds=cost(rows[-1], 'total_seconds'))
                for label, item in (('first', first), ('sustained', stable)):
                    for k in ('iteration', 'tree_passes', 'critic_calls', 'total_seconds'):
                        result[f'{label}_{k}'] = None if item is None else cost(item, k)
                yield result


def compare(runs, table):
    for row in table:
        if row['game'] != 'leduc' or row['metric'] != 'average':
            continue
        if row['group'] == 'warm' and row['regime'] != 'fresh':
            continue
        base = next((other for other in table if
                     tuple(other[k] for k in ('group','game','seed','regime','metric','target','method')) ==
                     (*[row[k] for k in ('group','game','seed','regime','metric','target')], 'cfr+')), None)
        if base is None or base['sustained_tree_passes'] is None:
            continue
        key = (row['group'], row['game'], row['seed'], row['method'], row['regime'])
        data = runs[key]
        within = [r for r in data if r['tree_passes'] <= base['sustained_tree_passes']]
        limited = within[-1] if within else data[0]
        cfr_at_variant = None
        if row['sustained_tree_passes']:
            work = base['sustained_tree_passes'] / row['sustained_tree_passes']
            wall = base['sustained_total_seconds'] / row['sustained_total_seconds']
            reference = runs[(row['group'], row['game'], row['seed'], 'cfr+', row['regime'])]
            samples = [r for r in reference if r['tree_passes'] <= row['sustained_tree_passes']]
            if samples:
                cfr_at_variant = samples[-1]['average']
        else:
            work = wall = None
        yield dict(**row, cfr_at_variant_budget=cfr_at_variant,
                   cfr_passes=base['sustained_tree_passes'], pass_speedup=work,
                   wall_speedup=wall, matched_pass_average=limited['average'],
                   matched_passes=limited['tree_passes'],
                   work_censored=limited is data[-1] and limited['tree_passes'] < base['sustained_tree_passes'])


def local_exponents(runs):
    for (group, game, seed, method, regime), rows in runs.items():
        if game != 'leduc':
            continue
        for high, low in zip(TARGETS[2:], TARGETS[3:]):
            a = first_sustained(rows, 'average', high)
            b = first_sustained(rows, 'average', low)
            if a is None or b is None:
                continue
            subset = [r for r in rows if max(1,a['iteration']) <= r['iteration'] <= b['iteration']]
            if len(subset) < 3 or any(r['average'] <= 2e-15 for r in subset):
                exponent = None
            else:
                x = np.log([r['iteration'] for r in subset])
                y = np.log([r['average'] for r in subset])
                exponent = -float(np.polyfit(x,y,1)[0])
            yield dict(group=group,seed=seed,method=method,regime=regime,threshold_from=high,
                       threshold_to=low,delta_iterations=b['iteration']-a['iteration'],
                       delta_tree_passes=b['tree_passes']-a['tree_passes'],
                       delta_seconds=cost(b,'total_seconds')-cost(a,'total_seconds'),
                       average_loglog_exponent=exponent)


def residual_summary(runs):
    for (group, game, seed, method, regime), rows in runs.items():
        if game != 'leduc':
            continue
        for row in rows:
            if 'residual' not in row:
                continue
            d = row['residual']
            loss = np.maximum(0., d['row_response_delta'])
            for seat in (0, 1):
                for rank in range(3):
                    indices = np.flatnonzero((np.asarray(d['seat']) == seat) &
                                             (np.asarray(d['private_rank']) == rank))
                    best = indices[np.argmax(loss[indices])]
                    yield dict(group=group, seed=seed, method=method, regime=regime,
                               iteration=row['iteration'], average=row['average'], seat=seat,
                               private_rank=rank, best_row=int(best),
                               best_row_repair=float(loss[best]), own_reach=d['own_reach'][best],
                               depth=d['public_depth'][best], positive_rows=int(np.count_nonzero(loss[indices])),
                               nonadditive_repair_sum=float(loss[indices].sum()))

def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(runs, folder, regime, output):
    fig, grid = plt.subplots(2, 2, figsize=(10.7, 7.4), sharey=True, layout='constrained')
    for axis, (metric, x) in zip(grid.flat, [('average','tree_passes'), ('average','total_seconds'),
                                             ('current','tree_passes'), ('current','total_seconds')]):
        for (group, game, seed, method, actual), rows in runs.items():
            if game != 'leduc' or group != folder or actual != regime:
                continue
            rows = [r for r in rows if r['iteration']]
            axis.plot([cost(r,x) for r in rows], [max(1e-16,r[metric])*1e6 for r in rows],
                      color=METHODS[method], alpha=1 if seed == 0 else .45,
                      label=method if seed == 0 else None)
        axis.axhline(1, color='black', linewidth=.7, linestyle=':')
        axis.set(xscale='log', yscale='log', ylabel=f'{metric.title()} (µBB/hand)',
                 xlabel='Complete tree passes' if x == 'tree_passes' else 'Measured optimizer time (s)')
        axis.grid(alpha=.22, which='both')
    grid[0,0].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'Standard Leduc · {folder} · {regime} · seeds 0 and 42')
    fig.savefig(output, dpi=145)
    plt.close(fig)


def small_ladder(runs, output):
    fig, grid = plt.subplots(2, 2, figsize=(10.7, 7.4), sharey=True, layout='constrained')
    games = [('pennies', 'Matching Pennies'), ('rps', 'RPS'),
             ('perturbed', 'Perturbed RPS'), ('kuhn', 'Kuhn poker')]
    for axis, (target, title) in zip(grid.flat, games):
        for (group, game, seed, method, _), rows in runs.items():
            if game != target or group != 'matched':
                continue
            data = [r for r in rows if r['iteration']]
            axis.plot([r['tree_passes'] for r in data], [max(1e-16,r['average']) for r in data],
                      color=METHODS[method], alpha=1 if seed == 0 else .45,
                      label=method if seed == 0 else None)
        axis.axhline(1e-6, color='black', linewidth=.7, linestyle=':')
        axis.set(xscale='log', yscale='log', title=title, xlabel='Complete tree passes',
                 ylabel='Average exploitability (native payoff/hand)')
        axis.grid(alpha=.22, which='both')
    grid[0,0].legend(fontsize=8, loc='upper right')
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archived', type=Path, nargs='*')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data = load_tree(args.raw)
    if args.archived:
        for index,file in enumerate(args.archived):
            seed = (0,42)[index]
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            for row in rows:
                row.update(seconds=row['elapsed'], tree_passes=row['traversals'],
                           critic_calls=2*row['iteration'])
            data[('neural','leduc',seed,'cfr+','analytic')] = rows
    tab = list(tabulate(data))
    write_csv(args.output/'time-to-target.csv', tab)
    write_csv(args.output/'matched-compute.csv', compare(data, tab))
    write_csv(args.output/'regime-exponents.csv', local_exponents(data))
    write_csv(args.output/'residual-attribution.csv', residual_summary(data))
    small_ladder(data,args.output/'small-ladder.png')
    plot(data,'matched','matched',args.output/'tabular-leduc.png')
    plot(data,'warm','fallback',args.output/'warm-leduc.png')
    plot(data,'neural','analytic',args.output/'analytic-leduc.png')


if __name__ == '__main__':
    main()
