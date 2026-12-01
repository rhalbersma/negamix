"""Summaries and plots for the nested-composition experiments. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')
STAGES = ('early', 'intermediate', 'late', 'frozen-final')


def load(runs):
    rows = []
    for path in sorted(Path(runs).rglob('*-nested.jsonl.gz')):
        with gzip.open(path, 'rt') as s:
            rows += [json.loads(line) for line in s]
    seen, unique = set(), []
    for r in rows:
        key = json.dumps({k: v for k, v in r.items() if 'seconds' not in k and k not in
                          ('sweeps', 'training', 'phase_seconds', 'records')}, sort_keys=True)
        if r['stage'].startswith('nash') and key in seen:
            continue
        seen.add(key)
        unique.append(r)
    return unique


def seconds(r):
    for k in ('total_seconds', 'warm_seconds'):
        if k in r:
            return r[k]
    return None


def material(r):
    base, after = r['baseline_micro'], r['deployed_micro']
    return base - after > max(1e-3, .01*base)


def win(r):
    """Material improvement and cheaper than both measured training crossings."""
    t, cost = r.get('training'), seconds(r)
    if not t or cost is None or not material(r):
        return False
    return all(not t[a]['censored'] and t[a]['seconds'] > cost for a in ('neural', 'tabular'))


SIZES = {}


def histories(game):
    if game not in SIZES:
        from generic_leduc_games import load_game
        SIZES[game] = len(load_game(game).data[1])
    return SIZES[game]


def work(r):
    v = r.get('visits')
    return None if v is None else float(sum(v.values()))


def work_win(r):
    """Material improvement with fewer history/coefficient visits than both training crossings.

    One training update is charged two full-tree seat traversals (neural
    projection work is not charged, which favours training).
    """
    t, w = r.get('training'), work(r)
    if not t or w is None or not material(r):
        return False
    per = 2*histories(r['game'])
    return all(not t[a]['censored'] and t[a]['updates']*per > w for a in ('neural', 'tabular'))


def work_multiplier(r):
    t, w = r.get('training'), work(r)
    if not t or not w or not material(r) or t['neural']['censored']:
        return None
    return t['neural']['updates']*2*histories(r['game'])/w


def label(r):
    m = r['method']
    if m == 'nested':
        return f"nested-{r['mode']}-{r['order']}"
    if m == 'persistent':
        return f"persistent-{r['transfer']}"
    if m == 'deepening':
        return f"deepening-{r['transfer']}"
    return m


def safety(rows):
    out = {}
    for g in GAMES:
        sel = [r for r in rows if r['game'] == g and r['method'] not in ('followup', 'nested-raw')]
        raw = [r for r in rows if r['game'] == g and r['method'] == 'nested-raw']
        nash = [r for r in sel if r['stage'].startswith('nash')]
        if not sel:
            continue
        out[g] = dict(configurations=len(sel),
                      worst_increase_micro=max(r['deployed_micro']-r['baseline_micro'] for r in sel),
                      nash_cases=len(nash),
                      worst_certified_nash_micro=max([r['deployed_micro'] for r in nash] or [0.]),
                      raw_cases=len(raw),
                      raw_worse=sum(r['deployed_micro'] > r['baseline_micro']+1e-6 for r in raw),
                      worst_raw_micro=max([r['deployed_micro'] for r in raw] or [0.]),
                      raw_nash_worst_micro=max([r['deployed_micro'] for r in raw
                                                if r['stage'].startswith('nash')] or [0.]))
    return out


def best_table(rows):
    """Best deployed exploitability per method family, per game/stage/kind (median over runs)."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['method'] in ('followup', 'nested-raw') or r['stage'].startswith('nash'):
            continue
        key = (r['game'], r['stage'], r['kind'], r['optimizer'], r['seed'])
        groups[key][label(r)].append(r)
    table = defaultdict(lambda: defaultdict(list))
    for (g, st, kind, algo, seed), methods in groups.items():
        base = next(iter(methods.values()))[0]['baseline_micro']
        for m, rs in methods.items():
            best = min(rs, key=lambda r: (r['deployed_micro'], seconds(r) or 0.))
            table[(g, st, kind)][m].append(dict(ratio=best['deployed_micro']/base if base > 0 else 1.,
                                                seconds=seconds(best), base=base,
                                                after=best['deployed_micro']))
        table[(g, st, kind)]['_base'].append(dict(ratio=1., seconds=0., base=base, after=base))
    out = {}
    for key, methods in table.items():
        out['/'.join(key)] = {m: dict(median_ratio=float(np.median([v['ratio'] for v in vs])),
                                      median_seconds=float(np.median([v['seconds'] for v in vs])),
                                      median_base=float(np.median([v['base'] for v in vs])),
                                      median_after=float(np.median([v['after'] for v in vs])),
                                      n=len(vs)) for m, vs in methods.items()}
    return out


def wins(rows, rule=win):
    out = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r['method'] in ('followup', 'nested-raw') or r['stage'].startswith('nash'):
            continue
        key = f"{r['game']}/{'converged' if r['stage'] == 'frozen-final' else 'earlier'}-{r['kind']}"
        totals[key][label(r)] += 1
        out[key][label(r)] += rule(r)
    return {k: {m: [out[k][m], totals[k][m]] for m in totals[k]} for k in totals}


def censored_bound(r):
    """Lower bound on the work multiplier when neither training arm reached the quality."""
    t, w = r.get('training'), work(r)
    if not t or not w or not material(r):
        return None
    if not all(t[a]['censored'] for a in ('neural', 'tabular')):
        return None
    return min(t[a]['horizon_updates'] for a in ('neural', 'tabular'))*2*histories(r['game'])/w


def multipliers(rows):
    out = defaultdict(list)
    censored = defaultdict(int)
    lower = defaultdict(list)
    for r in rows:
        if r['method'] in ('followup', 'nested-raw', 'trajectory') or r['stage'].startswith('nash'):
            continue
        key = f"{r['game']}/{'converged' if r['stage'] == 'frozen-final' else 'earlier'}-{r['kind']}/{label(r)}"
        m = work_multiplier(r)
        if m is not None:
            out[key].append(m)
        elif material(r):
            censored[key] += 1
            b = censored_bound(r)
            if b is not None:
                lower[key].append(b)
    keys = set(out) | set(lower)
    return {k: dict(n=len(out[k]), median=float(np.median(out[k])) if out[k] else None,
                    best=float(max(out[k])) if out[k] else None, censored_material=censored[k],
                    censored_lower_bounds_above_one=int(sum(b > 1 for b in lower[k])),
                    best_censored_lower_bound=float(max(lower[k])) if lower[k] else None)
            for k in keys}


def repeated_wins(rows, rule=win):
    """Configurations that win for all three seeds at a fixed game/optimizer/stage/kind."""
    by = defaultdict(dict)
    for r in rows:
        if r['method'] in ('followup', 'nested-raw') or r['stage'].startswith('nash'):
            continue
        conf = (r['game'], r['optimizer'], r['stage'], r['kind'], label(r), r.get('depth'),
                r.get('budget'))
        by[conf][r['seed']] = by[conf].get(r['seed'], False) or rule(r)
    return [dict(zip(('game', 'optimizer', 'stage', 'kind', 'method', 'depth', 'budget'), c))
            for c, s in by.items() if len(s) == 3 and all(s.values())]


def persistence(rows):
    """Median ratio to blueprint after each sweep, by transfer rule."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['method'] != 'persistent' or r['stage'].startswith('nash'):
            continue
        base = r['baseline_micro']
        if base <= 0.:
            continue
        key = f"{r['game']}/d{r['depth']}/{'converged' if r['stage'] == 'frozen-final' else 'earlier'}-{r['kind']}"
        out[key][r['transfer']].append([s['micro']/base for s in r['sweeps']])
    return {k: {t: dict(median=np.median(np.array(v), axis=0).tolist(), n=len(v))
                for t, v in d.items()} for k, d in out.items()}


def scout(rows):
    out = {}
    for g in GAMES:
        sc = [r for r in rows if r['game'] == g and r['method'] == 'nested-scout']
        if not sc:
            continue
        ref = {(r['stage'], r['kind'], r['optimizer'], r['seed'], r['depth'], r['budget']): r
               for r in rows if r['game'] == g and r['method'] == 'nested' and r['mode'] == 'gap'
               and r['order'] == 'bottom-up'}
        acc, rej, inc = (sum(r['scout'][k] for r in sc) for k in range(3))
        pairs = [(r, ref.get((r['stage'], r['kind'], r['optimizer'], r['seed'], r['depth'],
                              r['budget']))) for r in sc]
        pairs = [(a, b) for a, b in pairs if b is not None]
        out[g] = dict(decisions=acc+rej+inc, accept=acc, reject=rej, inconclusive=inc,
                      decided_fraction=(acc+rej)/max(1, acc+rej+inc),
                      evaluation_ratio=float(np.median([a['evaluations']/max(1, b['evaluations'])
                                                        for a, b in pairs])),
                      certify_time_ratio=float(np.median([a['phase_seconds'].get('certify', 0.)
                                                          / max(1e-9, b['phase_seconds'].get('certify', 0.))
                                                          for a, b in pairs])),
                      quality_ratio=float(np.median([(a['deployed_micro']+1e-9)/(b['deployed_micro']+1e-9)
                                                     for a, b in pairs])),
                      false_accepts=0)
    return out


def trajectory(rows):
    out = {}
    for g in GAMES:
        tr = [r for r in rows if r['game'] == g and r['method'] == 'trajectory']
        if not tr:
            continue
        out[g] = {f"d{d}": dict(median_per_region_ms=1e3*float(np.median([r['per_region_seconds'] for r in tr
                                                                          if r['depth'] == d])),
                                median_regions=float(np.median([r['regions_on_path'] for r in tr
                                                                if r['depth'] == d])),
                                median_cold_ms=1e3*float(np.median([r['cold_seconds'] for r in tr
                                                                    if r['depth'] == d])),
                                median_warm_ms=1e3*float(np.median([r['warm_seconds'] for r in tr
                                                                    if r['depth'] == d])),
                                improved_fraction=float(np.mean([material(r) for r in tr
                                                                 if r['depth'] == d])))
                  for d in sorted({r['depth'] for r in tr})}
    return out


def plot(rows, persist, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in zip(axes, ('leduc/d1/converged-average', 'kuhn/d2/converged-average')):
        if key not in persist:
            continue
        for t, style in (('restart', ':'), ('discount', '--'), ('keep', '-')):
            if t in persist[key]:
                m = persist[key][t]['median']
                ax.plot(range(1, len(m)+1), m, style, marker='o', ms=3, label=f'persistent {t}')
        ax.set_yscale('log')
        ax.set_xlabel('certified sweeps (4 local iterations each)')
        ax.set_ylabel('median exploitability / blueprint')
        ax.set_title(key.replace('/', ', '))
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'persistence.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    follow = {(r['game'], r['optimizer'], r['seed'], r['stage']): r['records'] for r in rows
              if r['method'] == 'followup'}
    for row, game in enumerate(('kuhn', 'leduc')):
        for col, kind in enumerate(('average', 'current')):
            ax = axes[row, col]
            n2 = 2*histories(game)
            for algo, color in (('cfr+', 'C0'), ('dcfr', 'C3')):
                key = (game, algo, 0, 'frozen-final')
                sel = [r for r in rows if r['game'] == game and r['optimizer'] == algo and r['seed'] == 0
                       and r['stage'] == 'frozen-final' and r['kind'] == kind]
                if not sel:
                    continue
                base = sel[0]['baseline_micro']
                if key in follow:
                    for arm, style in (('neural', '-'), ('tabular', '--')):
                        rec = follow[key][arm]
                        x = [max(1, (r['step']-rec[0]['step'])*n2) for r in rec]
                        ax.plot(x, [r[f'{kind}_micro']/base for r in rec], style, color=color, lw=1,
                                alpha=.7, label=f'{algo} {arm} training')
                for r in sel:
                    if r['method'] == 'persistent' and r['transfer'] == 'keep' and r['depth'] == 1:
                        ax.plot([s['visits'] for s in r['sweeps']], [s['micro']/base for s in r['sweeps']],
                                'o-', color=color, ms=3, lw=1.5, label=f'{algo} persistent keep, depth 1')
                pts = [(work(r), r['deployed_micro']/base) for r in sel if r['method'] == 'root']
                if pts:
                    ax.scatter(*zip(*pts), marker='x', color=color, s=18, label=f'{algo} PR #30 root')
                pts = [(work(r), r['deployed_micro']/base) for r in sel if r['method'] == 'nested']
                if pts:
                    ax.scatter(*zip(*pts), marker='.', color=color, s=14, alpha=.6,
                               label=f'{algo} nested, one sweep')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('history and coefficient visits')
            ax.set_ylabel('exploitability / blueprint')
            ax.set_title(f'{game}, converged {kind}, seed 0')
            ax.grid(alpha=.3, which='both')
            if row == 0 and col == 0:
                ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output/'quality-compute.png', dpi=150)
    plt.close(fig)


def selective(runs):
    out = {}
    for path in sorted(Path(runs).glob('*-selective.jsonl.gz')):
        with gzip.open(path, 'rt') as s:
            rows = [json.loads(line) for line in s]
        if not rows:
            continue
        g = rows[0]['game']
        res = {}
        for budget in (4, 16):
            for depth in (1, 2):
                full = {(r['optimizer'], r['seed'], r['stage'], r['kind']): r for r in rows
                        if r['reduced'] is None and r['budget'] == budget and r['depth'] == depth}
                for reduced in (1, 0):
                    pairs = [(r, full[(r['optimizer'], r['seed'], r['stage'], r['kind'])]) for r in rows
                             if r['reduced'] == reduced and r['budget'] == budget and r['depth'] == depth]
                    res[f'b{budget}-d{depth}-reduced{reduced}'] = dict(
                        n=len(pairs),
                        traversal_ratio=float(np.median([a['traversals']/max(1, b['traversals'])
                                                         for a, b in pairs])),
                        time_ratio=float(np.median([a['seconds']/b['seconds'] for a, b in pairs])),
                        quality_ratio=float(np.median([(a['deployed_micro']+1e-9)/(b['deployed_micro']+1e-9)
                                                       for a, b in pairs])),
                        no_worse_fraction=float(np.mean([a['deployed_micro'] <= b['deployed_micro']*1.001+1e-9
                                                         for a, b in pairs])),
                        researches=int(sum(a['researches'] for a, _ in pairs)),
                        reductions=int(sum(a['reductions'] for a, _ in pairs)))
        out[g] = res
    return out


def ceiling(runs, rows):
    """Exact per-region LP sweeps versus CFR nested sweeps on the same blueprints."""
    out = {}
    for path in sorted(Path(runs).glob('*-ceiling.jsonl.gz')):
        with gzip.open(path, 'rt') as s:
            lp = [json.loads(line) for line in s]
        if not lp:
            continue
        g = lp[0]['game']
        cfr = defaultdict(lambda: 1e99)
        for r in rows:
            if r['game'] == g and r['method'] == 'nested' and r['budget'] == 16:
                key = (r['optimizer'], r['seed'], r['stage'], r['kind'], r['depth'], r['mode'])
                cfr[key] = min(cfr[key], r['deployed_micro'])
        res = {}
        for stage in ('early', 'frozen-final'):
            for depth in (1, 2):
                for mode in ('tight', 'gap'):
                    for sweeps in (1, 4):
                        sel = [r for r in lp if r['stage'] == stage and r['depth'] == depth
                               and r['mode'] == mode and r['sweeps'] == sweeps]
                        if not sel:
                            continue
                        pairs = [(r, cfr.get((r['optimizer'], r['seed'], r['stage'], r['kind'], depth, mode)))
                                 for r in sel]
                        res[f'{stage}-d{depth}-{mode}-s{sweeps}'] = dict(
                            n=len(sel),
                            lp_ratio=float(np.median([r['deployed_micro']/r['baseline_micro'] for r in sel])),
                            lp_vs_cfr16=float(np.median([(a['deployed_micro']+1e-9)/(b+1e-9)
                                                         for a, b in pairs if b is not None and b < 1e98])),
                            lp_seconds=float(np.median([r['lp_seconds'] for r in sel])))
        out[g] = res
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs)
    persist = persistence(rows)
    summary = dict(safety=safety(rows), best=best_table(rows), wins=wins(rows),
                   repeated_wins=repeated_wins(rows), work_wins=wins(rows, work_win),
                   repeated_work_wins=repeated_wins(rows, work_win), work_multipliers=multipliers(rows),
                   persistence=persist, scout=scout(rows),
                   trajectory=trajectory(rows), selective=selective(args.runs),
                   ceiling=ceiling(args.runs, rows))
    for name in ('reach-probe.json', 'approx-probe.json'):
        p = args.runs/name
        if p.exists():
            data = json.loads(p.read_text())
            summary[name.split('.')[0]] = data['summary'] if isinstance(data, dict) else data
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    plot(rows, persist, args.output)
    print(json.dumps(dict(safety=summary['safety'], scout=summary['scout'],
                          trajectory=summary['trajectory']), indent=1))


if __name__ == '__main__':
    main()
