"""Tables and figures for search-distillation self-play.

SPDX-License-Identifier: BSL-1.0.

usage: python report_distill.py --input DIR --output DIR

Reads the stage directories written by run_distill.py (tabular, neural, schedule, window) and writes
summary.json, crossings.csv, curves-<stage>.png and effort.png. The uninterrupted tabular PDCFR+
reference (same seeded random start as the tabular control) is recomputed here for matched updates.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cfr_optimizer import SCHEDULES, advance
from distill import Config, Student
from selfplay_game import Chart, LABELS
from selfplay_train import normalize

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc')
DECADES = ('0.1', '0.01', '0.001', '0.0001', '1e-05', '1e-06')


def load(stage_dir):
    runs = {}
    for f in sorted(Path(stage_dir).glob('*.jsonl.gz')):
        tag = f.name[:-len('.jsonl.gz')]
        rows = []
        try:
            with gzip.open(f, 'rt') as s:
                rows = [json.loads(l) for l in s if l.strip()]
        except EOFError:
            pass
        final = Path(stage_dir)/f'{tag}.json'
        runs[tag] = dict(rows=rows, final=json.loads(final.read_text()) if final.exists() else None,
                         config=rows[0]['config'] if rows else None)
    return runs


def reference(game, horizon=32768, seed=0):
    """Uninterrupted tabular PDCFR+ from the tabular control's seeded start: (updates, exploitability)."""
    c = Chart(game)
    p = Student(Config(game=game, mode='tabular', seed=seed)).policy()
    state = (p.copy(), np.zeros_like(p), np.zeros_like(p), np.zeros_like(p))
    out, t = [], 0
    for mark in sorted(set(np.unique(np.geomspace(1, horizon, 64).astype(int)))):
        advance(state, c.tree, SCHEDULES['pdcfr+'], t, mark)
        t = mark
        out.append((t, c.exploit(normalize(c, state[2]))))
    return out


def curves(runs, stage, refs, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=False)
    for ax, game in zip(axes.flat, GAMES):
        sel = {t: r for t, r in runs.items() if t.startswith(game + '-') and r['rows']}
        cmap = plt.get_cmap('viridis')
        ks = sorted({r['config']['iterations'] for r in sel.values()})
        for tag, r in sorted(sel.items()):
            cfg = r['config']
            pts = [(x['updates'], x['exploit']) for x in r['rows'] if x['round'] > 0 and x['exploit'] > 0]
            if not pts:
                continue
            k = cfg['iterations']
            style = dict(none=':', fixed='--').get(cfg['warm'] if cfg['warm'] == 'none' else
                                                   ('fixed' if cfg['growth'] == 'fixed' else 'cum'), '-')
            ax.loglog(*zip(*pts), style, color=cmap(ks.index(k)/max(1, len(ks) - 1)), lw=1.2,
                      label=f'K={k}' if cfg['seed'] == 0 and style == '-' else None)
        if game in refs:
            ref = [(u, e) for u, e in refs[game] if e > 0]
            if ref:
                ax.loglog(*zip(*ref), color='0.4', lw=1, label='tabular PDCFR+ (uninterrupted)')
        ax.axhline(1e-3, color='crimson', lw=.6, ls='--')
        ax.set_title(LABELS[game])
        ax.set_xlabel('strategic updates')
        ax.set_ylabel('exploitability')
        ax.legend(fontsize=7)
    fig.suptitle(f'search distillation, stage {stage}: unsearched student exploitability'
                 + (' (solid cumulative warm start, dashed fixed W=15, dotted cold teacher)' if stage == 'tabular' else ''))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary(runs):
    out = {}
    for tag, r in runs.items():
        if not r['final']:
            continue
        f = r['final']
        rows = r['rows']
        tail = [x['exploit'] for x in rows[-4:]]
        out[tag] = dict(config={k: r['config'].get(k) for k in ('game', 'mode', 'warm', 'growth', 'average', 'iterations',
                                                                'seed', 'steps', 'lr', 'halve_every', 'window',
                                                                'weighting')},
                        rounds=f['rounds'], final=f['exploit'], sustained_best=f['best'], tail_max=max(tail),
                        updates=f['updates'], traversals=f['traversals'], adam=f['adam'],
                        teacher_seconds=f['teacher_seconds'], fit_seconds=f['fit_seconds'], crossed=f['crossed'],
                        peak_rss_mb=f['peak_rss_mb'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    refs = {g: reference(g) for g in GAMES}
    report = dict(reference={g: v for g, v in refs.items()})
    rows = []
    for stage in ('tabular', 'neural', 'schedule', 'liftoff', 'effort', 'weighting'):
        d = args.input/stage
        if not d.exists():
            continue
        runs = load(d)
        curves(runs, stage, refs, args.output/f'curves-{stage}.png')
        report[stage] = summary(runs)
        for tag, s in report[stage].items():
            row = dict(stage=stage, tag=tag, **s['config'], rounds=s['rounds'], final=s['final'],
                       sustained_best=s['sustained_best'], updates=s['updates'], adam=s['adam'],
                       seconds=s['teacher_seconds'] + s['fit_seconds'])
            for d_ in DECADES:
                x = s['crossed'].get(d_)
                row[f'round_{d_}'] = x['round'] if x else ''
                row[f'updates_{d_}'] = x['updates'] if x else ''
                row[f'adam_{d_}'] = x['adam'] if x else ''
            rows.append(row)
    (args.output/"summary.json").write_text(json.dumps(report, indent=1, default=float))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.output/'crossings.csv', 'w', newline='') as s:
            w = csv.DictWriter(s, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
