"""Heatmaps, iso-accuracy contours and summary tables for the training x search matrix.

SPDX-License-Identifier: BSL-1.0.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
FAMILIES = ('cfr+', 'cfr+-current', 'pdcfr+', 'certified', 'nested-d1', 'nested-d2')
TARGETS = (1e-2, 3e-3, 1e-3)
LABELS = dict(pennies='MP', rps='RPS', perturbed='RPS*', kuhn='KP', leduc='LP')
UNITS = dict(leduc='BB/hand')
TRAIN_PASSES = 7                        # tree passes per analytic training iteration (Codex's accounting)


def load(runs):
    rows = []
    for p in sorted(Path(runs).glob('matrix-*.jsonl.gz')):
        try:
            with gzip.open(p, 'rt') as s:
                rows += [json.loads(l) for l in s if l.strip()]
        except EOFError:
            pass
    return rows


def cube(rows, game, method, policy, family, key='exploit'):
    """(seeds, train, search) array; missing entries NaN."""
    seeds = sorted({r['seed'] for r in rows if r['game'] == game})
    out = np.full((len(seeds), len(BUDGETS), len(BUDGETS)), np.nan)
    for r in rows:
        if (r['game'], r['method'], r['policy'], r['family']) != (game, method, policy, family):
            continue
        i, j = seeds.index(r['seed']), BUDGETS.index(r['train'])
        for c in r['cells']:
            out[i, j, BUDGETS.index(c['k'])] = c[key]
    return out


def geo(x, axis=0):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.exp(np.nanmean(np.log(np.maximum(x, 1e-16)), axis=axis))


def summarise(rows):
    out = {}
    for game in LABELS:
        if not any(r['game'] == game for r in rows):
            continue
        n = next(r['histories'] for r in rows if r['game'] == game)
        res = {}
        for method in ('pdcfr+', 'cfr+'):
            for policy in ('average', 'current'):
                key = f'{method}/{policy}'
                base = cube(rows, game, method, policy, 'cfr+')
                if np.all(np.isnan(base)):
                    continue
                entry = dict(learning=[float(v) for v in geo(base[:, :, 0])], families={})
                for fam in FAMILIES:
                    e = cube(rows, game, method, policy, fam)
                    w = cube(rows, game, method, policy, fam, 'work')
                    if np.all(np.isnan(e)):
                        continue
                    blue = e[:, :, :1]
                    worse = e > blue*(1 + 1e-9) + 1e-12
                    targets = {}
                    for tau in TARGETS:
                        # Cheapest (train, search) pair by combined history visits, per seed then median.
                        costs = []
                        for s in range(e.shape[0]):
                            best = None
                            for j, ti in enumerate(BUDGETS):
                                for k in range(len(BUDGETS)):
                                    if e[s, j, k] <= tau:
                                        c = TRAIN_PASSES*n*ti + w[s, j, k]
                                        if best is None or c < best[0]:
                                            best = (c, ti, BUDGETS[k])
                            costs.append(best)
                        reached = [c for c in costs if c is not None]
                        targets[f'{tau:g}'] = dict(reached=len(reached), of=len(costs),
                                                   median_cost=float(np.median([c[0] for c in reached])) if reached else None,
                                                   pairs=[c[1:] for c in reached])
                        # Pure learning cost for comparison.
                        pure = [next((TRAIN_PASSES*n*ti for j, ti in enumerate(BUDGETS) if e[s, j, 0] <= tau), None)
                                for s in range(e.shape[0])]
                        targets[f'{tau:g}']['pure_learning_cost'] = [x for x in pure]
                    entry['families'][fam] = dict(
                        matrix=[[float(v) for v in row] for row in geo(e)],
                        worse_fraction=float(np.nanmean(worse[:, :, 1:])),
                        worst_ratio=float(np.nanmax(e[:, :, 1:]/np.maximum(blue, 1e-16))),
                        targets=targets,
                        work=[[float(v) for v in row] for row in np.nanmedian(w, axis=0)])
                res[key] = entry
        out[game] = res
    return out


def questions(summary):
    """Answers to the five research questions from the matrices (PDCFR+ checkpoints, average policy)."""
    out = {}
    for game, res in summary.items():
        e = res.get('pdcfr+/average')
        if not e:
            continue
        learn = np.array(e['learning'])
        q = {}
        # Q1/Q2: rows with blueprint near 10 mBB, and weak rows (>= 30 mBB): budget to reach 1 mBB / 10 mBB.
        for name, lo, hi, tau in (('10mBB->1mBB', 3e-3, 3e-2, 1e-3), ('weak->single-digit', 3e-2, np.inf, 1e-2)):
            rows = [j for j, v in enumerate(learn) if lo <= v < hi]
            q[name] = {fam: [next((BUDGETS[k] for k, v in enumerate(f['matrix'][j]) if v <= tau), None) for j in rows]
                       for fam, f in e['families'].items()}
            q[name]['rows'] = [BUDGETS[j] for j in rows]
            q[name]['blueprint'] = [float(learn[j]) for j in rows]
        q['deterioration'] = {fam: dict(worse_fraction=f['worse_fraction'], worst_ratio=f['worst_ratio'])
                              for fam, f in e['families'].items()}
        out[game] = q
    return out


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    for game, res in summary.items():
        for method in ('pdcfr+', 'cfr+'):
            keys = [k for k in (f'{method}/average', f'{method}/current') if k in res]
            if not keys:
                continue
            fams = [f for f in FAMILIES if f in res[keys[0]]['families']]
            fig, axes = plt.subplots(len(keys), len(fams), figsize=(3.1*len(fams), 3.0*len(keys)), squeeze=False)
            for r, key in enumerate(keys):
                for c, fam in enumerate(fams):
                    ax = axes[r, c]
                    m = np.array(res[key]['families'][fam]['matrix'])
                    im = ax.imshow(np.maximum(m, 1e-14), origin='lower', norm=LogNorm(1e-8, 1.), cmap='viridis',
                                   aspect='auto')
                    x = np.arange(len(BUDGETS))
                    cs = ax.contour(x, x, np.log10(np.maximum(m, 1e-16)), levels=np.log10(sorted(TARGETS)),
                                    colors=['w', 'orange', 'r'], linewidths=1.)
                    ax.clabel(cs, fmt={np.log10(t): f'{t*1e3:g}m' for t in TARGETS}, fontsize=6)
                    ax.set_xticks(x[::2])
                    ax.set_xticklabels(BUDGETS[::2], fontsize=6)
                    ax.set_yticks(x[::2])
                    ax.set_yticklabels(BUDGETS[::2], fontsize=6)
                    ax.set_title(f'{fam} ({key.split("/")[1]})', fontsize=8)
                    if c == 0:
                        ax.set_ylabel('training iterations', fontsize=7)
                    if r == len(keys) - 1:
                        ax.set_xlabel('search iterations', fontsize=7)
            fig.colorbar(im, ax=axes, shrink=.6, label=f'exploitability ({UNITS.get(game, "native")})')
            fig.suptitle(f'{LABELS[game]}: NNUE {method} checkpoints x frozen-network search (geometric mean of 2 seeds)',
                         fontsize=9)
            fig.savefig(output/f'matrix-{game}-{method}.png', dpi=130, bbox_inches='tight')
            plt.close(fig)


def markdown(summary):
    lines = []
    for game, res in summary.items():
        for key in ('pdcfr+/average', 'pdcfr+/current'):
            if key not in res:
                continue
            e = res[key]
            lines.append(f'\n**{LABELS[game]}, NNUE {key}** (rows: training iterations; columns: search iterations; '
                         f'exploitability, geometric mean of seeds)\n')
            lines.append('| family / train | ' + ' | '.join(str(b) for b in BUDGETS) + ' |')
            lines.append('|---|' + '---|'*len(BUDGETS))
            lines.append('| no search (learning) | ' + ' | '.join(f'{v:.1e}' for v in e['learning']) + ' |')
            for fam, f in e['families'].items():
                last = [row[-1] for row in f['matrix']]
                lines.append(f'| {fam} @1024 search | ' + ' | '.join(f'{v:.1e}' for v in last) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs)
    summary = summarise(rows)
    (args.output/'matrix-summary.json').write_text(json.dumps(dict(summary=summary, questions=questions(summary)),
                                                              indent=1))
    (args.output/'matrix-tables.md').write_text(markdown(summary))
    plot(summary, args.output)


if __name__ == '__main__':
    main()
