"""Archive the seeded Leduc curves and exact-work controls. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


BUDGETS = (0, 33, 100, 300, 1000)
COLORS = ('#666666', '#a74126', '#9764b3', '#276ea4', '#24866b')


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return [json.loads(line) for line in stream]
    return [json.loads(line) for line in path.read_text().splitlines()]


def emit(rows, target):
    text = ''.join(json.dumps(row) + '\n' for row in rows)
    target.write_bytes(gzip.compress(text.encode(), mtime=0))


def main_figure(data, destination):
    fig, grid = plt.subplots(1, 2, figsize=(11.6, 4.7), layout='constrained')
    main = sorted(data['iterate'], key=lambda row: row['training']['steps'])
    for budget, color in zip(BUDGETS, COLORS, strict=True):
        rows = [r for r in main if r['simulations'] == budget]
        if not rows:
            continue
        x = [r['training']['steps'] for r in rows]
        score = np.array([r['scores'] for r in rows])
        mean = [r['mean'] for r in rows]
        deployed = [r['mixture'] for r in rows]
        for trajectory in score.T:
            grid[0].plot(x, trajectory, color=color, alpha=.055, lw=.5)
        grid[0].fill_between(x, score.min(axis=1), score.max(axis=1), color=color, alpha=.12)
        grid[0].plot(x, mean, 'o-', color=color, label=f'{budget} simulations')
        grid[1].plot(x, deployed, 'o-', color=color)
    for i, ax in enumerate(grid):
        ax.set(yscale='log', xlabel='Adam updates',
               ylabel='Exploitability (milli-chips/hand)')
        ax.set_title(('Per-seed mean and min–max', 'Exact deployed seed mixture')[i])
        ax.grid(alpha=.22)
    for ax in grid:
        ax.set_xticks([0, 512, 2048])
    labels, titles = grid[0].get_legend_handles_labels()
    fig.legend(labels, titles, frameon=False, loc='outside upper center', ncols=5, fontsize=9)
    fig.savefig(destination/'figure-3-analogue.png', dpi=160)
    plt.close(fig)


def paired(data):
    other = {(r['checkpoint'], r['simulations']): r for r in data['profile']}
    rng = np.random.default_rng(42)
    rows = []
    for r in sorted(data['iterate'], key=lambda row: (row['checkpoint'], row['simulations'])):
        pair = other.get((r['checkpoint'], r['simulations']))
        if pair is None:
            continue
        if r['seed_ids'] != pair['seed_ids']:
            raise ValueError('paired comparison requires identical seeds')
        delta = np.asarray(r['scores'])-np.asarray(pair['scores'])
        resampled = rng.choice(delta, (8192, len(delta)), replace=True).mean(axis=-1)
        rows.append(dict(checkpoint=r['checkpoint'], steps=r['training']['steps'],
                         simulations=r['simulations'], iterate_mean=r['mean'], profile_mean=pair['mean'],
                         iterate_exact=r['mixture'], profile_exact=pair['mixture'],
                         signs=(int((delta < 0.).sum()), int((delta == 0.).sum()), int((delta > 0.).sum())),
                         paired_mean_difference=float(delta.mean()),
                         bootstrap_95=np.quantile(resampled, [.025, .975]).tolist()))
    return rows


def match(rows, old58, old67):
    selected = []
    for r in rows:
        work = r['work']
        n = len(r['scores'])
        evaluation = (work['visits']+work['expansion'])/n
        training = r.get('training_search_visits')
        if training is not None:
            for name, old in old58.items():
                samples = [o for o in old if o['work'] <= training]
                before = samples[-1] if samples else None
                if before:
                    selected.append(dict(reference=name, match='training_history_work',
                                         checkpoint=r['checkpoint'], simulations=r['simulations'],
                                         this_work=training, old_work=before['work'], old_budget=before['episode'],
                                         this_score=r['mean'], this_exact_mixture=r['mixture'],
                                         old_score=2000.*(before['blueprint'] if r['simulations'] == 0 else before['searched']),
                                         old_evaluation_work=before['eval_work'], this_evaluation_work=evaluation,
                                         right_censored=old[-1]['work'] < training))
        for name, old in old67.items():
            samples = [o for o in old if o['setup_visits']+o['search_visits'] <= evaluation]
            if samples:
                before = samples[-1]
                end = old[-1]['setup_visits']+old[-1]['search_visits']
                selected.append(dict(reference=name, match='one_seed_construction_work',
                                     checkpoint=r['checkpoint'], simulations=r['simulations'],
                                     this_work=evaluation, old_work=before['setup_visits']+before['search_visits'],
                                     old_budget=before['rounds'], this_score=r['mean'],
                                     this_exact_mixture=r['mixture'], old_score=2000.*before['exploitability'],
                                     old_boundary_lp_calls=before['boundary_lp_calls'],
                                     old_elapsed_seconds=before['elapsed_seconds'],
                                     this_measured_eval_seconds=r['evaluation_seconds']/n,
                                     right_censored=end < evaluation))
    return selected


def table(data, destination):
    rows = sorted(data['iterate'], key=lambda r: (r['checkpoint'], r['simulations']))
    paired_rows = paired(data)
    other = {(r['checkpoint'], r['simulations']): r for r in paired_rows}
    lines = [
        '# Student of Games Leduc measurements', '',
        'All scores are milli-chips per hand. The deployed column scores the agent that draws '
        'uniformly from the fixed seed list. Mean and range describe individually scored seeds.',
        '',
        '| Episodes | Adam steps | Simulations | Mean | Seed range | Deployed | Average-profile cap mean |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        key = row['checkpoint'], row['simulations']
        count, budget = key
        cap = other.get(key)
        control = f"{cap['profile_mean']:.2f}" if cap else 'pending'
        x = row['training']['steps']
        lines.append(f"| {count} | {x} | {budget} | {row['mean']:.2f} | "
                     f"{row['minimum']:.2f}–{row['maximum']:.2f} | {row['mixture']:.2f} | {control} |")
    lines += [
        '', '[Figure 3 analogue](figure-3-analogue.png) · [Paired cap uncertainty](paired-caps.json) · '
        '[Matched-work comparisons](matched-work.json) · [Raw traces](raw/) · '
        '[Method and limitations](../../docs/sog-leduc-reference.md)', '',
    ]
    (destination/'README.md').write_text('\n'.join(lines))



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--pr58', type=Path, required=True)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    raw = args.destination/'raw'
    raw.mkdir(exist_ok=True)
    data = {'iterate': [], 'profile': []}
    training = read(args.source/'neural-finite'/'trace.jsonl')
    trained = {r['checkpoint']: r for r in training}
    for path in sorted(args.source.glob('*/trace.jsonl')):
        rows = read(path)
        case = path.parent.name
        emit(rows, raw/(case+'.jsonl.gz'))
        if case.startswith('published-'):
            caps = case.split('-')[1]
            for r in rows:
                work = trained.get(r['checkpoint'])
                if work is not None:
                    recorded = work['selfplay_work']
                    r['training_search_visits'] = recorded['visits']+recorded['expansion']+work['training']['teacher_visits']
            data[caps] += rows
    old58 = {p.name: read(p) for p in sorted(args.pr58.glob('old-*.jsonl.gz'))}
    old67 = {name: read(Path('results/depth-limited-recursive-reference/raw')/(name+'.jsonl.gz'))
             for name in ('leduc-full', 'leduc-equilibrium-round', 'leduc-caps-round')}
    for cap, runs in data.items():
        by_key = {}
        for row in runs:
            key = row['checkpoint'], row['simulations']
            if key in by_key and by_key[key]['scores'] != row['scores']:
                raise ValueError(f'nondeterministic duplicate curve entry: {cap}, {key}')
            by_key[key] = row
        data[cap] = list(by_key.values())
    expected = {(n, budget) for n in (0, 128, 512) for budget in BUDGETS}
    for cap, rows in data.items():
        actual = {(r['checkpoint'], r['simulations']) for r in rows}
        if args.require_complete and actual != expected:
            raise ValueError(f'missing Figure 3 conditions for {cap}: {expected-actual}')
        for row in rows:
            x = row['scores']
            if row['seed_ids'] != list(range(50)) or len(x) != 50:
                raise ValueError('incorrect evaluation seeds')
            if not np.isfinite(x).all() or abs(row['mean']-np.mean(x)) > 1e-10:
                raise ValueError('invalid per-seed results')
            if row['minimum'] != min(x) or row['maximum'] != max(x) or row['mixture'] > row['mean']+1e-10:
                raise ValueError('invalid aggregate or mixture score')
    main_figure(data, args.destination)
    table(data, args.destination)
    for name, entries in [('paired-caps', paired(data)),
                          ('matched-work', match(data['iterate'], old58, old67))]:
        (args.destination/(name+'.json')).write_text(json.dumps(entries, indent=2)+'\n')


if __name__ == '__main__':
    main()
