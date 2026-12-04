# SPDX-License-Identifier: BSL-1.0
"""Tables (markdown) and log-log plots for docs/neurd-operators.md from results/calibration/neurd-operators/."""
import sys

import numpy as np

from neurd_ops import VAR_REF
from neurd_ops_experiments import ARM, ROOT, load


def fmt(x):
    if x is None:
        return '—'
    if isinstance(x, float) and np.isnan(x):
        return 'n/a'
    return f'{x:.3g}'


def cross(s, w, th, unit, kind='sustained'):
    if w not in s:
        return None
    return s[w]['cross'][unit][f'{th:g}'][kind]


def worst(vals, lower_better=True):
    if any(v is None for v in vals):
        return None
    return max(vals)


def table(name, unit='games', deploys=('current', 'average', 'polyak', 'imit')):
    rows = load(name)
    groups = {}
    for r in rows:
        j = r['job']
        groups.setdefault((j['game'], j['rep'], j['op']), []).append(r)
    head = ['game', 'rep', 'arm', 'hyper']
    for w in deploys:
        head += [f'{w} final (m)', f'{w} 1m sus.', f'{w} ref sus.']
    head += ['max abs logit', f'{unit} total', 'train s']
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for (g, rep, op), rs in sorted(groups.items()):
        h = rs[0]['job']['hyper']
        line = [g, rep, f"{ARM[op]} {op}", ' '.join(f'{k}={v:g}' for k, v in h.items())]
        for w in deploys:
            if w not in rs[0]['summary']:
                line += ['n/a'] * 3
                continue
            key = {'current': 'current', 'polyak': 'polyak', 'imit': 'imit', 'average': 'average_observer'}[w]
            fin = max(r['summary']['reloaded'].get(key, r['summary'][w]['final']) for r in rs)
            line += [fmt(1e3 * fin), fmt(worst([cross(r['summary'], w, 1e-3, unit) for r in rs])),
                     fmt(worst([cross(r['summary'], w, VAR_REF[g], unit) for r in rs]))]
        line += [fmt(max(r['summary']['max_logit'] for r in rs)),
                 fmt(rs[0]['summary']['games' if unit == 'games' else 'iterations']),
                 fmt(max(r['summary']['seconds'] for r in rs))]
        out.append('| ' + ' | '.join(line) + ' |')
    return '\n'.join(out)


def budget_table(name, budgets=(10_000, 100_000, 1_000_000), deploys=('current', 'average', 'polyak', 'imit')):
    """Worse-seed exploitability (m) at the first checkpoint with games >= budget (pilot budgets read off one run)."""
    rows = load(name)
    groups = {}
    for r in rows:
        j = r['job']
        groups.setdefault((j['game'], j['rep'], j['op']), []).append(r)
    head = ['game', 'rep', 'arm'] + [f'{w} @{b:g}' for w in deploys for b in budgets]
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for (g, rep, op), rs in sorted(groups.items()):
        line = [g, rep, ARM[op]]
        for w in deploys:
            for b in budgets:
                v = []
                for r in rs:
                    x = np.array(r['trace']['games']); y = np.array(r['trace'].get(w, [np.nan] * len(x)), float)
                    k = np.searchsorted(x, b)
                    v.append(y[min(k, len(y) - 1)])
                line.append(fmt(1e3 * max(v)))
        out.append('| ' + ' | '.join(line) + ' |')
    return '\n'.join(out)


def warm_table(name, unit):
    rows = load(name)
    out = ['| game | rep | arm | seed | start (m) | peak cur (m) | peak at iter | final cur (m) | tail32 max cur (m) '
           '| final avg (m) | final polyak (m) | final imit (m) |', '|' + '---|' * 12]
    for r in sorted(rows, key=lambda r: (r['job']['game'], r['job']['rep'], r['job']['op'], r['job']['seed'])):
        j, s = r['job'], r['summary']
        out.append('| ' + ' | '.join([j['game'], j['rep'], ARM[j['op']], str(j['seed']), fmt(1e3 * j['warm_start_hnc']),
                                      fmt(1e3 * s['current']['peak']), str(s['current']['peak_iter']),
                                      fmt(1e3 * s['current']['final']), fmt(1e3 * s['current']['tail32_max']),
                                      fmt(1e3 * s['average']['final']), fmt(1e3 * s['polyak']['final']),
                                      fmt(1e3 * s['imit']['final']) if 'imit' in s else 'n/a']) + ' |')
    return '\n'.join(out)


def adam_table():
    rows = load('adam-check')
    out = ['| rep | optimiser | lr | final cur (m) | final avg (m) | realised/intended (median, p10–p90) | cos | '
           'bias b=β_K−3α_J late mean (cur) | b final (avg) | max abs logit |', '|' + '---|' * 10]
    for r in rows:
        j, s = r['job'], r['summary']
        u = s.get('update_ratio')
        out.append('| ' + ' | '.join([j['rep'], j['opt'], fmt(s['lr']), fmt(1e3 * s['current']['final']),
                                      fmt(1e3 * s['average']['final']),
                                      f"{u['median']:.3g} ({u['p10']:.3g}–{u['p90']:.3g})" if u else '1 (by definition)',
                                      f"{u['cos_median']:.3g}" if u else '1', f"{s['bias']['current_mean_late']:+.3g}",
                                      f"{s['bias']['average_final']:+.3g}", fmt(s['max_logit'])]) + ' |')
    return '\n'.join(out)


def plots(name, x='games'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = load(name)
    games = sorted({r['job']['game'] for r in rows})
    reps = sorted({r['job']['rep'] for r in rows})
    for w in ('current', 'polyak', 'imit'):
        fig, ax = plt.subplots(len(reps), len(games), figsize=(4.2 * len(games), 3.4 * len(reps)), squeeze=False)
        for r in rows:
            j, tr = r['job'], r['trace']
            if j['seed'] != 0 or w not in tr:
                continue
            a = ax[reps.index(j['rep'])][games.index(j['game'])]
            xs = np.array(tr[x], float); ys = np.array(tr[w], float)
            ok = (xs > 0) & (ys > 0)
            a.loglog(xs[ok], ys[ok], label=f"{ARM[j['op']]} {j['op']}", lw=1)
            a.set_title(f"{j['game']} {j['rep']} — {w} (seed 0)", fontsize=9)
        for i, rep in enumerate(reps):
            for k, g in enumerate(games):
                a = ax[i][k]
                a.axhline(1e-3, color='k', ls=':', lw=.8); a.axhline(VAR_REF[g], color='r', ls=':', lw=.8)
                a.set_xlabel(x); a.set_ylabel('half-NashConv')
        ax[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(ROOT / f'{name}-{w}-vs-{x}.png', dpi=80)
        plt.close(fig)


if __name__ == '__main__':
    kind = sys.argv[1]
    if kind == 'table':
        print(table(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'games'))
    elif kind == 'warm':
        print(warm_table(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'games'))
    elif kind == 'budget':
        print(budget_table(sys.argv[2]))
    elif kind == 'adam':
        print(adam_table())
    elif kind == 'plot':
        plots(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'games')
