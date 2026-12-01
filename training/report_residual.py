"""Summaries and plots for safe residual refinement. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc', 'kuhn13')
GROUPS = ('weak', 'strong', 'nash', 'flip', 'leak')
KINDS = ('anchor', 'candidate', 'bundle', 'rowwise', 'trust', 'raw')
PLOT = ('blueprint', 'cfr+/raw', 'dcfr/raw', 'mmd-moving/raw', 'cfr+-prior/raw', 'cfr+/strict',
        'full/union@1e-05', 'bundle/absolute@1e-05')


def group(r):
    s = r['source']
    if s.endswith('+flip'):
        return 'flip'
    if s.endswith('+leak'):
        return 'leak'
    if s == 'nash':
        return 'nash'
    return 'weak' if r['stage'] in ('early', 'intermediate') else 'strong'


def worse(d, base):
    return d > base + 1e-12 + 1e-9*abs(base)


def better(d, base):
    return d < base - 1e-12 - 1e-9*abs(base)


def load(runs):
    rows = []
    for path in sorted(Path(runs).glob('*.jsonl.gz')):
        try:
            with gzip.open(path, 'rt') as s:
                for line in s:
                    if line.strip():
                        rows.append(json.loads(line))
        except EOFError:
            pass                                   # partially written shard
    return rows


def at(points, b):
    """Deployed point at budget b (last decision with work <= b; carried forward past the end)."""
    sel = [p for p in points if p[0] <= b]
    return sel[-1] if sel else points[0]


def settle(points, target):
    """First work after which Delta stays <= target; None if never."""
    w = None
    for p in points:
        if p[1] <= target:
            if w is None:
                w = p[0]
        else:
            w = None
    return w


def grid(budget):
    return [10**(e/2) for e in range(4, 2*int(round(np.log10(budget)))+1)]


def summarise(rows):
    out = {}
    for g in GAMES:
        sel = [r for r in rows if r['game'] == g]
        if not sel:
            continue
        budget = sel[0]['budget']
        bs = grid(budget)
        methods = list(dict.fromkeys(r['method'] for r in sel))
        res = {}
        for grp in GROUPS:
            gs = [r for r in sel if group(r) == grp]
            if not gs:
                continue
            blue = {}
            for r in gs:
                blue[(r['source'], r['optimizer'], r['seed'], r['stage'], r['kind'])] = r['blueprint_delta']
            entry = {'n': len(blue), 'blueprint_median': float(np.median(list(blue.values()))),
                     'blueprint_p90': float(np.quantile(list(blue.values()), .9)), 'methods': {}}
            for m in methods:
                ms = [r for r in gs if r['method'] == m]
                if not ms:
                    continue
                curve = []
                for b in bs:
                    pts = [(r['blueprint_delta'], at(r['points'], b)) for r in ms]
                    d = np.array([p[1] for _, p in pts])
                    base = np.array([x for x, _ in pts])
                    curve.append(dict(
                        budget=b, median=float(np.median(d)), p90=float(np.quantile(d, .9)), max=float(d.max()),
                        degraded=float(np.mean([worse(x, y) for x, y in zip(d, base)])),
                        improved=float(np.mean([better(x, y) for x, y in zip(d, base)])),
                        removed=float(np.mean([max(0., (y-x)/y) if y > 1e-12 else 0. for x, y in zip(d, base)])),
                        upper_median=float(np.median([p[2] for _, p in pts])),
                        global_median=float(np.median([p[3] for _, p in pts]))))
                transient = [max(p[1] for p in r['points']) - r['blueprint_delta'] for r in ms]
                freq = [np.mean([worse(at(r['points'], b)[1], r['blueprint_delta']) for b in bs]) for r in ms]
                tt = {}
                for name, f in (('tenth', lambda r: r['blueprint_delta']/10), ('hundredth', lambda r: r['blueprint_delta']/100),
                                ('1e-6', lambda r: 1e-6)):
                    ws = [settle(r['points'], f(r)) for r in ms if f(r) > 1e-12]
                    reached = [w for w in ws if w is not None]
                    tt[name] = dict(reached=len(reached), of=len(ws),
                                    median_work=float(np.median(reached)) if reached else None)
                total = [sum(r['work_split'].values()) for r in ms]
                # Everything except generation (G, B) and the raw baseline's readout is certification.
                cert = [1. - sum(r['work_split'].get(b, 0) for b in ('G', 'B', 'eval'))
                        / max(1, sum(r['work_split'].values())) if r['rule'] != 'raw' else 0. for r in ms]
                kinds = defaultdict(int)
                for r in ms:
                    kinds[KINDS[r['points'][-1][4]]] += 1
                entry['methods'][m] = dict(
                    n=len(ms), curve=curve, max_deterioration=float(max(transient)),
                    median_transient=float(np.median(transient)),
                    deteriorated_runs=int(sum(t > 1e-12 + 1e-9 for t in transient)),
                    degradation_frequency=float(np.mean(freq)), settle=tt,
                    certification_share=float(np.median(cert)), seconds=float(np.median([r['seconds'] for r in ms])),
                    memory=int(np.median([r['memory'] for r in ms])), work=float(np.median(total)),
                    anchors=float(np.mean([r['anchors'] for r in ms])), final_kinds=dict(kinds),
                    bundle_evaluations=float(np.median([r['bundle_evaluations'] for r in ms])))
                if grp in ('flip', 'leak'):
                    row = [r for r in ms]
                    tl = defaultdict(list)
                    for r in row:
                        k = r['row']
                        tl['blueprint'].append(r['types']['blueprint'][k])
                        for b, v in r['types'].items():
                            if b != 'blueprint':
                                tl[b].append(v[k])
                    entry['methods'][m]['corrupted_row_marginal'] = {b: float(np.median(v)) for b, v in tl.items()}
                if grp in ('weak', 'strong'):
                    mx = defaultdict(list)
                    for r in ms:
                        base = max(r['types']['blueprint'])
                        for b, v in r['types'].items():
                            if b != 'blueprint':
                                mx[b].append(max(v) > base + 1e-12 + 1e-9*abs(base))
                    entry['methods'][m]['type_tail_worse'] = {b: float(np.mean(v)) for b, v in mx.items()}
            res[grp] = entry
        out[g] = res
    return out


def safety(path):
    if not Path(path).exists():
        return None
    rows = json.loads(Path(path).read_text())
    out = {}
    for g in ('kuhn', 'leduc'):
        R = [r for r in rows if r['game'] == g]
        if not R:
            continue
        a = np.array([[r['delta_bp'], r['delta_frozen'], r['F_bp'], r['F_frozen'], r['F_pinned_opt_bp_cont']]
                      for r in R])
        res = dict(n=len(R),
                   frozen_worse=int(sum(worse(x, y) for x, y in zip(a[:, 1], a[:, 0]))),
                   frozen_better=int(sum(better(x, y) for x, y in zip(a[:, 1], a[:, 0]))),
                   frozen_worse_by_10x=int(sum(x > 10*y + 1e-12 for x, y in zip(a[:, 1], a[:, 0]))),
                   frozen_max_ratio=float(np.max((a[:, 1] + 1e-15)/(a[:, 0] + 1e-15))),
                   frozen_F_never_worse=bool(np.all(a[:, 3] <= a[:, 2] + 1e-12)),
                   pinned_opt_complete_worse=int(sum(worse(x, y) for x, y in zip(a[:, 4], a[:, 2]))),
                   by_group={})
        for grp in GROUPS:
            sel = [r for r in R if group(r) == grp]
            if sel:
                res['by_group'][grp] = dict(n=len(sel),
                                            frozen_worse=int(sum(worse(r['delta_frozen'], r['delta_bp']) for r in sel)),
                                            frozen_better=int(sum(better(r['delta_frozen'], r['delta_bp']) for r in sel)))
        for kind in ('resolve', 'maxmargin'):
            G = [x for r in R for x in r['gadgets'] if x['kind'] == kind]
            res[kind] = dict(n=len(G), exact_min_margin=float(min(x['exact_min_margin'] for x in G)),
                             trace=[dict(iterations=T,
                                         violated=float(np.mean([next(t for t in x['trace'] if t['iterations'] == T)
                                                                 ['violated'] > 0 for x in G])),
                                         median_min_margin=float(np.median([next(t for t in x['trace']
                                                                                 if t['iterations'] == T)['min_margin']
                                                                            for x in G])),
                                         worst=float(min(next(t for t in x['trace'] if t['iterations'] == T)['min_margin']
                                                         for x in G)))
                                    for T in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)])
        out[g] = res
    return out


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'blueprint': ('k', '-'), 'cfr+/raw': ('C0', '-'), 'dcfr/raw': ('C9', '-'), 'mmd-moving/raw': ('C4', '-'),
              'cfr+-prior/raw': ('C8', '-'), 'cfr+/strict': ('C1', '--'), 'full/union@1e-05': ('C3', '-'),
              'bundle/absolute@1e-05': ('C2', ':')}
    for game in ('kuhn', 'leduc', 'kuhn13'):
        if game not in summary:
            continue
        groups = [g for g in GROUPS if g in summary[game]]
        fig, axes = plt.subplots(2, len(groups), figsize=(3.6*len(groups), 6.6), squeeze=False)
        for col, grp in enumerate(groups):
            e = summary[game][grp]
            for m in PLOT:
                c, ls = colors[m]
                if m == 'blueprint':
                    axes[0, col].axhline(max(e['blueprint_median'], 1e-17), color=c, lw=.8, alpha=.6, label='blueprint')
                    continue
                if m not in e['methods']:
                    continue
                cv = e['methods'][m]['curve']
                x = [p['budget'] for p in cv]
                axes[0, col].plot(x, [max(p['median'], 1e-17) for p in cv], ls, color=c, marker='o', ms=2, label=m)
                axes[1, col].plot(x, [p['degraded'] for p in cv], ls, color=c, marker='o', ms=2, label=m)
            axes[0, col].set_xscale('log'); axes[0, col].set_yscale('log'); axes[1, col].set_xscale('log')
            axes[0, col].set_title(f'{game}, {grp} (n={e["n"]})')
            axes[1, col].set_xlabel('charged work')
            axes[0, col].set_ylabel('median actual Δ(deployed)')
            axes[1, col].set_ylabel('fraction worse than blueprint')
            for ax in axes[:, col]:
                ax.grid(alpha=.3, which='both')
        axes[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(output/f'{game}-residual.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs)
    summary = dict(anytime=summarise(rows), safety=safety(args.runs/'safety.json'))
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    (args.output/'tables.md').write_text(markdown(summary))
    plot(summary['anytime'], args.output)



TABLE = ('cfr+/raw', 'dcfr/raw', 'cfr+-prior/raw', 'mmd-moving/raw', 'cfr+/strict', 'full/strict',
         'bundle/absolute@1e-05', 'full/union@1e-05', 'full/ledger@1e-05', 'mmd-full/union@1e-05')


def markdown(summary):
    """Report tables: median actual Delta (fraction degraded) at decade budgets, worst deterioration."""
    lines = []
    for g in GAMES:
        if g not in summary['anytime']:
            continue
        for grp, e in summary['anytime'][g].items():
            if grp == 'nash' and g != 'leduc':
                continue
            ms = [m for m in TABLE if m in e['methods']]
            budgets = [p['budget'] for p in e['methods'][ms[0]]['curve']
                       if abs(np.log10(p['budget']) % 1) < 1e-9 and p['budget'] >= 1e3]
            lines.append(f'\n**{g}, {grp}** (n = {e["n"]}, blueprint median Δ = {e["blueprint_median"]:.1e}, '
                         f'p90 = {e["blueprint_p90"]:.1e})\n')
            lines.append('| method | ' + ' | '.join(f'{b:.0e}' for b in budgets) +
                         ' | worst deterioration | settle ≤ Δ_bp/10 | certification share |')
            lines.append('|---|' + '---|'*(len(budgets)+3))
            for m in ms:
                v = e['methods'][m]
                cells = []
                for b in budgets:
                    p = next(p for p in v['curve'] if p['budget'] == b)
                    cells.append(f'{max(p["median"], 0.):.1e} ({p["degraded"]:.2f})')
                t = v['settle']['tenth']
                tt = f'{t["reached"]}/{t["of"]} at {t["median_work"]:.0e}' if t['median_work'] else f'{t["reached"]}/{t["of"]}'
                lines.append(f'| {m} | ' + ' | '.join(cells) +
                             f' | {v["max_deterioration"]:.1e} | {tt} | {v["certification_share"]:.2f} |')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
