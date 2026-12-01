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
FAMILIES = ('cfr+', 'cfr+-current', 'pdcfr+', 'certified', 'nested-d1', 'nested-d2', 'resume', 'resume-certified')
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
LABELS = {'pennies': 'MP', 'rps': 'RPS', 'perturbed': 'RPS*', 'kuhn': 'KP-3', 'kuhn13': 'KP-13', 'leduc': 'LP',
          'kuhn-generic': 'KP-3 (generic learner)', 'leduc-generic': 'LP (generic learner)'}
UNITS = dict(leduc='BB/hand')
TRAIN_PASSES = 7                        # tree passes per analytic training iteration (Codex's accounting)


def load(runs):
    rows = []
    for d in runs:
        for p in sorted(Path(d).glob('matrix-*.jsonl.gz')):
            try:
                with gzip.open(p, 'rt') as s:
                    rows += [json.loads(l) for l in s if l.strip()]
            except EOFError:
                pass
    for r in rows:
        # The generic learner's KP-3 / LP rows are a cross-check, kept apart from Codex's learner.
        if r.get('learner') == 'generic-analytic' and r['game'] != 'kuhn13':
            r['game'] = r['game'] + '-generic'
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
                    levels = np.log10(sorted(TARGETS))
                    cs = ax.contour(x, x, np.log10(np.maximum(m, 1e-16)), levels=levels,
                                    colors=['w', 'c', 'y', 'orange', 'r'], linewidths=.9)
                    ax.clabel(cs, fmt={np.log10(t): f'{t:g}' for t in TARGETS}, fontsize=5)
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


CORE = ('cfr+', 'pdcfr+', 'certified', 'nested-d2', 'resume', 'resume-certified')


def substitution(summary):
    """Training/search substitution per game: frontiers, halving budgets, relative reductions."""
    out = {}
    for game, res in summary.items():
        for key, e in res.items():
            if not key.startswith('pdcfr+'):
                continue
            entry = {}
            for fam in CORE:
                if fam not in e['families']:
                    continue
                m = np.array(e['families'][fam]['matrix'])
                frontier = {}
                for tau in TARGETS:
                    frontier[f'{tau:g}'] = [next((BUDGETS[k] for k in range(len(BUDGETS)) if m[j, k] <= tau), None)
                                            for j in range(len(BUDGETS))]
                halving = [next((BUDGETS[k] for k in range(1, len(BUDGETS)) if m[j, k] <= m[j, 0]/2), None)
                           for j in range(len(BUDGETS))]
                tenfold = [next((BUDGETS[k] for k in range(1, len(BUDGETS)) if m[j, k] <= m[j, 0]/10), None)
                           for j in range(len(BUDGETS))]
                ratio = (m/np.maximum(m[:, :1], 1e-16)).tolist()
                # Economic cutoff: first budget after which one more doubling improves by under 10%.
                cutoff = []
                for j in range(len(BUDGETS)):
                    c = None
                    for k in range(1, len(BUDGETS) - 1):
                        if all(m[j, kk+1] >= .9*m[j, kk] for kk in range(k, len(BUDGETS) - 1)):
                            c = BUDGETS[k]
                            break
                    cutoff.append(c)
                entry[fam] = dict(frontier=frontier, halving=halving, tenfold=tenfold, ratio=ratio, cutoff=cutoff)
            out[f'{game}/{key}'] = entry
    return out


def write_csv(summary, output):
    """Publish every numerical matrix as CSV (rows: training iterations, columns: search iterations)."""
    d = output/'matrices'
    d.mkdir(exist_ok=True)
    for game, res in summary.items():
        for key, e in res.items():
            for fam, f in e['families'].items():
                name = f'{game}-{key.replace("/", "-")}-{fam}.csv'
                lines = ['train\\search,' + ','.join(str(b) for b in BUDGETS)]
                lines += [f'{BUDGETS[j]},' + ','.join(f'{v:.6e}' for v in row) for j, row in enumerate(f['matrix'])]
                (d/name).write_text('\n'.join(lines) + '\n')


def plot_curves(summary, output):
    """Exploitability against search work per checkpoint, and against training work per search budget."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for game, res in summary.items():
        key = 'pdcfr+/average'
        if key not in res:
            continue
        fams = [f for f in ('cfr+', 'certified', 'resume', 'nested-d2') if f in res[key]['families']]
        fig, axes = plt.subplots(2, len(fams), figsize=(3.6*len(fams), 6.4), squeeze=False)
        cmap = plt.get_cmap('viridis')
        for c, fam in enumerate(fams):
            f = res[key]['families'][fam]
            m = np.array(f['matrix'])
            w = np.array(f['work'])
            for j, t in enumerate(BUDGETS):
                axes[0, c].plot(np.maximum(w[j, 1:], 1), np.maximum(m[j, 1:], 1e-16), color=cmap(j/11), lw=1,
                                label=f'train {t}' if j % 3 == 0 else None)
                axes[0, c].scatter([1], [max(m[j, 0], 1e-16)], color=cmap(j/11), s=6)
            for k, b in enumerate(BUDGETS):
                axes[1, c].plot(np.array(BUDGETS[1:]), np.maximum(m[1:, k], 1e-16), color=plt.get_cmap('plasma')(k/11),
                                lw=1, label=f'search {b}' if k % 3 == 0 else None)
            for ax in axes[:, c]:
                ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=.3, which='both')
                for tau in TARGETS:
                    ax.axhline(tau, color='k', lw=.4, ls=':')
            axes[0, c].set_title(f'{fam}', fontsize=8)
            axes[0, c].set_xlabel('search work (history visits)', fontsize=7)
            axes[1, c].set_xlabel('training iterations', fontsize=7)
        axes[0, 0].set_ylabel('exploitability (per checkpoint)', fontsize=7)
        axes[1, 0].set_ylabel('exploitability (per search budget)', fontsize=7)
        axes[0, 0].legend(fontsize=5)
        axes[1, 0].legend(fontsize=5)
        fig.suptitle(f'{LABELS.get(game, game)}: PDCFR+ NNUE average policy', fontsize=9)
        fig.tight_layout()
        fig.savefig(output/f'curves-{game}.png', dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs)
    summary = summarise(rows)
    (args.output/'matrix-summary.json').write_text(json.dumps(dict(summary=summary, questions=questions(summary)),
                                                              indent=1))
    (args.output/'matrix-tables.md').write_text(markdown(summary))
    (args.output/'substitution.json').write_text(json.dumps(substitution(summary), indent=1))
    write_csv(summary, args.output)
    plot(summary, args.output)
    plot_curves(summary, args.output)


if __name__ == '__main__':
    main()
