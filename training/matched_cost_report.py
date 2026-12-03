# SPDX-License-Identifier: BSL-1.0
"""Reporting of matched-cost records (design 9, 10): per game and arm, Pareto sets of exploitability against wall
time, total history visits and memory (absolute counted peak; engine-accounted bytes, labelled, when uncounted, with
and without the network), matched accuracy targets with censoring (`work_accounting.work_at`: measured points only,
no interpolation), and the paired view by training seed.

A verdict is given only when every record of a cell is certifiable; otherwise the cell is reported as inactive, so
smoke records never produce a claim.

    python matched_cost_report.py RECORD_DIR [OUTPUT.json]
"""

import json
import sys
from pathlib import Path

from work_accounting import pareto, work_at

TARGETS = {'kp3': (10., 1., .1, .01), 'kp13': (10., 1., .1, .01), 'lp3': (30., 10., 3., 1., .3),
           'lp13': (30., 10., 3., 1., .3), 'ld6': (10., 5., 3., 1.), 'mia': (30., 10., 3., 1.)}
PRIMARY = {g: 1. for g in TARGETS}


def axes(r):
    c = r['cost']
    m = c['memory']
    counted = m.get('absolute_peak_allocated_bytes')
    engine = sum(v for k, v in m['engine_accounted'].items() if k != 'network')
    return dict(wall_ns=c['wall_ns']['total'], history_visits=c['work']['history_visits']['total'],
                memory=counted if counted is not None else engine + m['network_parameter_bytes'],
                memory_without_network=(counted - m['network_parameter_bytes']) if counted is not None else engine,
                memory_kind='counted' if counted is not None else 'engine-accounted')


def load(directory):
    return [json.loads(p.read_text()) for p in sorted(Path(directory).glob('*.json'))]


def summarize(records):
    cells = {}
    for r in records:
        net = (r['arm'].get('network') or {}).get('id', r['arm']['allocation'])
        key = (r['hypothesis'], r['game'], r['arm']['allocation'], net, r['seeds']['training_seed'])
        cells.setdefault(key, []).append(r)
    out = []
    for (hyp, game, allocation, net, seed), rs in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0]))):
        points = {a: [] for a in ('wall_ns', 'history_visits', 'memory', 'memory_without_network')}
        for r in rs:
            ax = axes(r)
            for a in points:
                points[a].append((ax[a], r['deployed']['exploitability']))
        targets = {str(t): {a: work_at(points[a], t) for a in ('wall_ns', 'history_visits', 'memory')}
                   for t in TARGETS.get(game, ())}
        certifiable = all(r['certifiable'] for r in rs)
        out.append(dict(hypothesis=hyp, game=game, allocation=allocation, network=net, training_seed=seed,
                        points=len(rs), certifiable=certifiable, smoke=any(r['smoke'] for r in rs),
                        memory_kind=axes(rs[0])['memory_kind'],
                        pareto={a: pareto(v) for a, v in points.items()}, targets=targets,
                        censored=[t for t, v in targets.items() if v['wall_ns'] is None],
                        direct_policy=rs[0]['deployed'].get('direct_policy_exploitability'),
                        status='active' if certifiable else 'inactive (not certifiable: no verdict)'))
    return out


def paired(summary, game, primary=None):
    """Per training seed: the arms' wall time to the primary target (None = censored); a verdict only if every arm
    is certifiable and both seeds agree."""
    primary = PRIMARY.get(game) if primary is None else primary
    by_seed = {}
    for cell in summary:
        if cell['game'] == game:
            by_seed.setdefault(cell['training_seed'], {})[cell['network']] = (
                cell['targets'].get(str(primary), {}).get('wall_ns'), cell['certifiable'])
    active = all(c for arms in by_seed.values() for _, c in arms.values()) and len(by_seed) >= 2
    winners = set()
    for arms in by_seed.values():
        reached = {n: t for n, (t, _) in arms.items() if t is not None}
        winners.add(min(reached, key=reached.get) if reached else None)
    verdict = (winners.pop() if active and len(winners) == 1 else None)
    return dict(game=game, primary_target=primary, per_seed={str(s): {n: t for n, (t, _) in a.items()}
                                                             for s, a in by_seed.items()},
                verdict=verdict, status='active' if active else 'inactive (no verdict)')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    summary = summarize(load(argv[0]))
    games = sorted({c['game'] for c in summary})
    report = dict(cells=summary, paired=[paired(summary, g) for g in games])
    text = json.dumps(report, indent=2, default=str)
    if len(argv) > 1:
        Path(argv[1]).write_text(text + '\n')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
