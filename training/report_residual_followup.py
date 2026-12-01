"""Summaries for the residual-refinement follow-up studies. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GENERATION = ('G', 'B')
CERT = ('P', 'pin', 'cert_candidate', 'cert_lower', 'derived', 'types')


def jsonl(path):
    out = []
    if not Path(path).exists():
        return out
    try:
        with gzip.open(path, 'rt') as s:
            for line in s:
                if line.strip():
                    out.append(json.loads(line))
    except EOFError:
        pass
    return out


def first(points, pred):
    for p in points:
        if pred(p):
            return p[0]
    return None


def settle(points, pred):
    w = None
    for p in points:
        if pred(p):
            w = p[0] if w is None else w
        else:
            w = None
    return w


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def split(ws):
    total = max(1, sum(ws.values()))
    gen = sum(ws.get(b, 0) for b in GENERATION)
    return dict(generation=gen/total, certification=sum(ws.get(b, 0) for b in CERT)/total,
                by_bucket={b: ws.get(b, 0)/total for b in GENERATION + CERT})


def types(rows):
    """Rare-error repair: [work, Delta, M_rare, blunder mass, collateral shift, upper, U_rare]."""
    out = defaultdict(dict)
    for name in sorted({r['game'] for r in rows}):
        for fixture in sorted({(r['base'], r['corruption']) for r in rows if r['game'] == name}):
            sel = [r for r in rows if r['game'] == name and (r['base'], r['corruption']) == fixture]
            res = {}
            for r in sel:
                pts = r['points']
                d0, m0 = r['blueprint']
                res[r['method']] = dict(
                    blueprint_delta=d0, blueprint_marginal=m0, prior=r['prior'],
                    conditional_blueprint=m0/r['prior'],
                    repair_90=settle(pts, lambda p: p[3] <= .1*pts[0][3] + 1e-12),
                    repair_exact=settle(pts, lambda p: p[3] <= 1e-6),
                    marginal_tenth=settle(pts, lambda p: p[2] <= .1*m0 + 1e-15),
                    certified_type=first(pts, lambda p: p[6] is not None and p[6] <= 1e-6),
                    final_delta=pts[-1][1], final_marginal=pts[-1][2], final_blunder=pts[-1][3],
                    max_collateral=float(max(p[4] for p in pts)), work=pts[-1][0],
                    split=split(r['work_split']), seconds=r['seconds'])
            out[name]['/'.join(fixture)] = res
    return out


def tolerance(rows):
    """Certification requirements versus the permitted risk eps."""
    out = {}
    for game in sorted({r['game'] for r in rows}):
        res = defaultdict(list)
        for method in sorted({r['method'] for r in rows if r['game'] == game}):
            for eps in sorted({r['epsilon'] for r in rows if r['game'] == game}):
                sel = [r for r in rows if r['game'] == game and r['method'] == method and r['epsilon'] == eps]
                if not sel:
                    continue
                change, tenth, realized, kept, cert, final = [], [], [], [], [], []
                for r in sel:
                    base, pts = r['blueprint_delta'], r['points']
                    change.append(first(pts, lambda p: abs(p[1] - base) > 1e-12 + 1e-9*abs(base)))
                    if base > 1e-9:
                        tenth.append(settle(pts, lambda p: p[1] <= base/10))
                    realized.append(max(p[1] for p in pts) - base)
                    kept.append(float(np.mean([p[1] <= base + 1e-12 + 1e-9*abs(base) for p in pts])))
                    cert.append(split(r['work_split'])['certification'])
                    final.append(pts[-1][1])
                res[method].append(dict(
                    epsilon=eps, n=len(sel), first_change=med(change),
                    changed=sum(c is not None for c in change),
                    tenth=med(tenth), tenth_reached=sum(t is not None for t in tenth), tenth_of=len(tenth),
                    max_realized=float(max(realized)), realized_over_eps=float(max(realized)/eps) if eps > 0 else None,
                    deteriorated=int(sum(x > 1e-12 for x in realized)), certification_share=med(cert),
                    final_median=med(final)))
        out[game] = dict(res)
    return out


def traces(paths):
    """Archive statistics for the control/risk-head traces."""
    out = {}
    for path in paths:
        rows = jsonl(path)
        if not rows:
            continue
        game = Path(path).name.split('-')[1].split('.')[0]
        recs = [x for r in rows for x in r['records']]
        slates = [s for x in recs for s in x['slate']]
        gains = defaultdict(list)
        for x in recs:
            for s in x['slate']:
                before = x['state']['oracle']['deployed']
                gains[s['op']].append((before - s['oracle']['deployed'])/max(1, s['cost']))
        risky = [x for x in recs if x['oracle']['deployed'] > rows[0]['blueprint_delta'] + 1e-12]
        out[game] = dict(trajectories=len(rows), decisions=len(recs), forked_operations=len(slates),
                         schema=rows[0]['schema'],
                         feature_keys=sorted(recs[0]['features']) if recs else [],
                         median_gain_per_work={k: float(np.median(v)) for k, v in gains.items()},
                         positive_gain_fraction={k: float(np.mean([g > 0 for g in v])) for k, v in gains.items()},
                         decisions_worse_than_blueprint=len(risky))
    return out


def allowance(path):
    if not Path(path).exists() or not Path(path).stat().st_size:
        return None                               # not written yet
    rows = json.loads(Path(path).read_text())
    out = {}
    for game in sorted({r['game'] for r in rows}):
        res = {}
        for mode, levels in sorted({(r['mode'], r['levels']) for r in rows if r['game'] == game}):
            for s in sorted({r['slack'] for r in rows}):
                sel = [r for r in rows if r['game'] == game and r['mode'] == mode and r['levels'] == levels
                       and r['slack'] == s]
                ex = [x['excess'] for r in sel for x in r['samples']]
                if not ex:
                    continue
                res[f'{mode}/{levels}/{s:g}'] = dict(
                    blueprints=len(sel), samples=len(ex), max_excess=float(max(ex)),
                    violations=int(sum(e > s + 1e-10 for e in ex)),
                    max_utilisation=float(max(ex)/s) if s > 0 else None,
                    median_leaves=float(np.median([r['leaves'] for r in sel])))
        out[game] = res
    return out


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tol = summary['tolerance']
    games = [g for g in ('kuhn', 'leduc', 'kuhn13') if g in tol]
    if games:
        fig, axes = plt.subplots(2, len(games), figsize=(4.2*len(games), 7), squeeze=False)
        for col, g in enumerate(games):
            for m, curve in tol[g].items():
                pos = [c for c in curve if c['epsilon'] > 0]
                x = [c['epsilon'] for c in pos]
                axes[0, col].plot(x, [c['tenth'] or np.nan for c in pos], marker='o', ms=3, label=m)
                axes[1, col].plot(x, [max(c['max_realized'], 1e-17) for c in pos], marker='o', ms=3, label=m)
            xs = [c['epsilon'] for c in next(iter(tol[g].values())) if c['epsilon'] > 0]
            axes[1, col].plot(xs, xs, 'k:', lw=.8, label='permitted ε')
            for ax in axes[:, col]:
                ax.set_xscale('log')
                ys = [y for line in ax.get_lines() for y in line.get_ydata() if np.isfinite(y) and y > 0]
                if ys:
                    ax.set_yscale('log')
                ax.grid(alpha=.3, which='both')
            axes[0, col].set_title(g)
            axes[0, col].set_ylabel('median work until Δ ≤ Δ_bp/10 (settled)')
            axes[1, col].set_ylabel('max realised deterioration')
            axes[1, col].set_xlabel('permitted risk ε')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output/'tolerance.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tol_rows = []
    seen = set()
    for g in ('kuhn', 'leduc', 'kuhn13'):
        for path in sorted(args.runs.glob(f'tolerance-{g}*.jsonl.gz')):
            for r in jsonl(path):
                key = (g, r['source'], r['optimizer'], r['seed'], r['stage'], r['kind'], r['method'], r['epsilon'])
                if key in seen:
                    continue                     # restarted shards may repeat a blueprint
                seen.add(key)
                r['game'] = g
                tol_rows.append(r)
    summary = dict(types=types(jsonl(args.runs/'types.jsonl.gz')), tolerance=tolerance(tol_rows),
                   traces=traces(sorted(args.runs.glob('traces-*.jsonl.gz'))),
                   allowance=allowance(args.runs/'allowance.json'))
    (args.output/'followup.json').write_text(json.dumps(summary, indent=1))
    (args.output/'followup-tables.json').write_text(json.dumps(markdown(summary), indent=1))
    plot(summary, args.output)



def fmt(w):
    return '—' if w is None else f'{w:.1e}'


def markdown(summary):
    out = {}
    # Rare-error repair (Kuhn-13 with a rare type; uniform Kuhn-13 Nash flip as a common-type control).
    rows = ['| fixture | method | blueprint Δ (conditional) | M_rare ≤ M₀/10 at | blunder mass ≤ 1e-6 at | '
            'rare type certified ≤ 1e-6 at | final Δ | final conditional M_rare | final blunder | collateral | types share |',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    keep = ('cfr+/raw', 'dcfr/raw', 'cfr+/strict', 'bundle/absolute@1e-05', 'bundle/absolute@1e-05+types@1e-06',
            'full/union@1e-05', 'full/union@1e-05+types@1e-06')
    for g, fx in summary['types'].items():
        for f, res in fx.items():
            if g == 'kuhn13' and f != 'nash/flip':
                continue
            for m in keep:
                if m not in res:
                    continue
                v = res[m]
                rows.append(f'| {g} {f} | {m} | {v["blueprint_delta"]:.1e} ({v["conditional_blueprint"]:.2f}) | '
                            f'{fmt(v["marginal_tenth"])} | {fmt(v["repair_exact"])} | {fmt(v["certified_type"])} | '
                            f'{max(v["final_delta"], 0.):.1e} | {max(v["final_marginal"], 0.)/v["prior"]:.1e} | '
                            f'{v["final_blunder"]:.2f} | {v["max_collateral"]:.2f} | {v["split"]["by_bucket"]["types"]:.2f} |')
    out['TYPES_TABLE'] = '\n'.join(rows)
    # Allowance.
    rows = ['| game | allocation | levels | slack s | blueprints × samples | violations | max excess | max excess / s |',
            '|---|---|---|---|---|---|---|---|']
    for g, res in (summary['allowance'] or {}).items():
        for key, v in res.items():
            mode, levels, s = key.split('/')
            util = '—' if v['max_utilisation'] is None else f"{v['max_utilisation']:.2f}"
            rows.append(f'| {g} | {mode} | {levels} | {s} | {v["samples"]} | {v["violations"]} | {v["max_excess"]:.1e} | '
                        f'{util} |')
    out['ALLOWANCE_TABLE'] = '\n'.join(rows)
    # Tolerance.
    rows = []
    for g, res in summary['tolerance'].items():
        rows.append(f'\n**{g}**\n')
        rows.append('| method | ε | changed (of n) | median first change | settle ≤ Δ_bp/10 | max realised deterioration | realised/ε | certification share | final median Δ |')
        rows.append('|---|---|---|---|---|---|---|---|---|')
        for m, curve in res.items():
            for c in curve:
                ratio = '—' if c['realized_over_eps'] is None else f"{c['realized_over_eps']:.2g}"
                rows.append(f'| {m} | {c["epsilon"]:g} | {c["changed"]}/{c["n"]} | {fmt(c["first_change"])} | '
                            f'{c["tenth_reached"]}/{c["tenth_of"]} at {fmt(c["tenth"])} | {c["max_realized"]:.1e} | '
                            f'{ratio} | '
                            f'{c["certification_share"]:.2f} | {c["final_median"]:.1e} |')
    out['TOL_TABLE'] = '\n'.join(rows)
    # Traces.
    rows = ['| game | trajectories | decisions | forked operations | decisions worse than blueprint | P(gain > 0): G / P / B |',
            '|---|---|---|---|---|---|']
    for g, v in summary['traces'].items():
        pg = v['positive_gain_fraction']
        rows.append(f'| {g} | {v["trajectories"]} | {v["decisions"]} | {v["forked_operations"]} | '
                    f'{v["decisions_worse_than_blueprint"]} | {pg.get("G", 0):.2f} / {pg.get("P", 0):.2f} / {pg.get("B", 0):.2f} |')
    out['TRACE_TABLE'] = '\n'.join(rows)
    return out


if __name__ == '__main__':
    main()
