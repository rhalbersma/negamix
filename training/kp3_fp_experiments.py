# SPDX-License-Identifier: BSL-1.0
"""Experiment driver for docs/kp3-first-principles.md. Each stage writes one JSON (gzip) under
results/calibration/kp3-first-principles/<stage>/ with the summary and a thinned trace per run.

Stages are sequential; each changes one factor relative to the previous stage's selection (recorded in the JSON).
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from kp3_fp import Estimator, Tabular, run, summarise

ROOT = Path(__file__).resolve().parents[1] / 'results/calibration/kp3-first-principles'


def thin(tr, n=400):
    k = len(tr['iter'])
    idx = np.unique(np.round(np.geomspace(1, k, n)).astype(int) - 1) if k > n else np.arange(k)
    return {a: b[idx].tolist() for a, b in tr.items()}


def save(stage, name, rows):
    d = ROOT / stage
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f'{name}.json.gz', 'wt') as f:
        json.dump(rows, f, default=float)


def one(label, make_learner, est, iters, seed=0, checkpoints=4096, budget_games=None, **meta):
    L = make_learner()
    t0 = time.perf_counter()
    tr = run(L, est, iters, seed=seed, checkpoints=checkpoints if not budget_games else iters, budget_games=budget_games)
    s = summarise(tr)
    s.update(label=label, seed=seed, wall=time.perf_counter() - t0, **meta)
    print(label, seed, 'cur %.2e avg %.2e' % (s['final']['current'], s['final']['average']),
          'iters', s['iterations'], 'games', s['games'], '%.1fs' % s['wall'], flush=True)
    return dict(summary=s, trace=thin(tr))


# ---------------------------------------------------------------- stage 2: deterministic full-width ceiling
S0_GRID = {
    'cfr+': [dict()],
    'pdcfr+': [dict()],
    'hedge': [dict(eta=e) for e in (.5, 1, 2, 4, 8)],
    'ohedge': [dict(eta=e) for e in (.5, 1, 2, 4, 8)],
    'rd': [dict(eta=e) for e in (.5, 1, 2)],
    'mmd': [dict(eta=e, alpha=al, gamma=ga) for e in (1, 4) for al, ga in ((.1, 0.), (.02, 0.), (.1, .01),
                                                                            (.1, .05), (1., .1))],
}


def stage_s0(iters):
    rows = []
    for rule, grid in S0_GRID.items():
        for h in grid:
            lab = rule + ''.join(f'-{k}{v:g}' for k, v in h.items())
            rows.append(one(lab, lambda: Tabular(rule, avg='pdcfr' if rule == 'pdcfr+' else 'linear', **h),
                            Estimator('S0'), iters, rule=rule, hyper=h, sampling='S0', rep='R0'))
    save('s0-ceiling', f'ceiling-{iters}', rows)


SAMPLED_RULES = {
    'ohedge-eta1': dict(rule='ohedge', eta=1.),
    'ohedge-eta0.25': dict(rule='ohedge', eta=.25),
    'hedge-eta0.25': dict(rule='hedge', eta=.25),
    'mmd-eta1-a.1-g.05': dict(rule='mmd', eta=1., alpha=.1, gamma=.05),
    'mmd-eta.25-a.1-g.01': dict(rule='mmd', eta=.25, alpha=.1, gamma=.01),
    'pdcfr+': dict(rule='pdcfr+'),
    # one factor vs mmd-eta1-a.1-g.05: diminishing step eta_t = eta / (1 + t / tau)^p (gamma scaled alike)
    'mmd-eta1-a.1-g.05-tau1000-p1': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, tau=1000., power=1.),
    'mmd-eta1-a.1-g.05-tau1000-p.5': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, tau=1000., power=.5),
    'ohedge-eta1-tau1000-p.5': dict(rule='ohedge', eta=1., tau=1000., power=.5),
    'cfr+': dict(rule='cfr+'),
}


def stage_sampling(games, batch, seeds=(0, 1), ests=('S1', 'S2', 'S3', 'S4'), rules=None):
    rows = []
    for est in ests:
        for lab, h in SAMPLED_RULES.items():
            if rules and lab not in rules:
                continue
            h = dict(h); rule = h.pop('rule')
            for sd in seeds:
                rows.append(one(f'{est}-{lab}', lambda: Tabular(rule, avg='pdcfr' if rule == 'pdcfr+' else 'linear', **h),
                                Estimator(est, batch, .1), games // batch, seed=sd, rule=rule, hyper=h,
                                sampling=est, rep='R0', batch=batch))
    save('sampling-ladder', f'tabular-{games}-B{batch}' + ('-' + '-'.join(rules) if rules else ''), rows)


def stage_growth(games, growth, seeds=(0, 1)):
    """One factor vs the constant-batch sampling ladder: geometric batch growth B_t = 256 * growth^t."""
    rows = []
    for est in ('S1', 'S3'):
        for lab in ('ohedge-eta1', 'ohedge-eta2', 'mmd-eta1-a.1-g.05', 'pdcfr+'):
            h = dict(SAMPLED_RULES.get(lab, dict(rule='ohedge', eta=2.))); rule = h.pop('rule')
            for sd in seeds:
                rows.append(one(f'{est}-{lab}-grow{growth:g}',
                                lambda: Tabular(rule, avg='pdcfr' if rule == 'pdcfr+' else 'linear', **h),
                                Estimator(est, 256, .1, growth=growth), 10 ** 7, seed=sd, budget_games=games,
                                rule=rule, hyper=h, sampling=est, rep='R0', growth=growth))
    save('sampling-ladder', f'growth{growth:g}-{games}', rows)


REP_ARMS = {
    'mmd-eta1': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr='ntk'),
    'mmd-eta.25': dict(rule='mmd', eta=.25, alpha=.1, gamma=.05, lr='ntk'),
    'ohedge-eta2': dict(rule='ohedge', eta=2., lr='ntk'),
    'ohedge-eta.5': dict(rule='ohedge', eta=.5, lr='ntk'),
    'mmd-eta1-ntkmax': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr='ntkmax'),
    'mmd-adam1e-2': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr=1e-2, opt='adam'),
    # one factor vs the rows above: NeuRD logit threshold (centred logit +-8)
    'mmd-eta1-clip8': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr='ntk', clip=8.),
    'mmd-eta.25-clip8': dict(rule='mmd', eta=.25, alpha=.1, gamma=.05, lr='ntk', clip=8.),
    'ohedge-eta.5-clip8': dict(rule='ohedge', eta=.5, lr='ntk', clip=8.),
    'mmd-eta1-ntkmax-clip8': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr='ntkmax', clip=8.),
    'mmd-adam1e-2-clip8': dict(rule='mmd', eta=1., alpha=.1, gamma=.05, lr=1e-2, opt='adam', clip=8.),
}


def stage_rep(iters, est='S0', batch=1, reps=('R1', 'R2', 'R3', 'R4'), seeds=(0,), arms=None, games=None):
    from kp3_fp_neural import Neural
    rows = []
    for rep in reps:
        for lab, h in REP_ARMS.items():
            if arms and lab not in arms:
                continue
            for sd in seeds:
                rows.append(one(f'{rep}-{est}-{lab}', lambda: Neural(rep, seed=sd, **h), Estimator(est, batch, .1),
                                iters, seed=sd, budget_games=games, rep=rep, sampling=est, hyper=h))
    save('representation-ladder', f'{est}-{"-".join(reps)}-{iters}' + ('-' + '-'.join(arms) if arms else '') + (f'-{games}' if games else ''), rows)


def stage_maint(iters=2000, batch=1024, seeds=(0, 1)):
    """Warm-start maintenance from the LP equilibrium (alpha=1/6; pure actions as centred logits +-8):
    S0 (systematic drift) vs S3 (sampling fluctuation), two strategic steps (floor scaling with eta)."""
    from autonomous_kp3 import reference_equilibrium
    from kp3_fp_neural import Neural
    s = np.clip(reference_equilibrium(), np.exp(-16.), 1.)
    T = np.log(s); T = np.clip(T - T.mean(-1, keepdims=True), -8., 8.)
    rows = []
    for rep in ('R1', 'R3'):
        for lab in ('mmd-eta1-clip8', 'mmd-eta.25-clip8'):
            for est in ('S0', 'S3'):
                for sd in (seeds if est != 'S0' else (0,)):
                    def mk():
                        L = Neural(rep, seed=sd, **REP_ARMS[lab]); L.fit_err = L.warm_start(T); return L
                    r = one(f'warm-{rep}-{est}-{lab}', mk, Estimator(est, batch, .1), iters, seed=sd,
                            checkpoints=iters, rep=rep, sampling=est, hyper=REP_ARMS[lab])
                    rows.append(r)
    save('maintenance', f'warm-{iters}', rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--iters', type=int, default=100_000)
    p.add_argument('--games', type=int, default=1_000_000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--growth', type=float, default=1.01)
    p.add_argument('--est', default='S0')
    p.add_argument('--reps', default='R1,R2,R3,R4')
    p.add_argument('--arms', default='')
    p.add_argument('--seeds', default='0')
    a = p.parse_args()
    if a.stage == 's0':
        stage_s0(a.iters)
    elif a.stage == 'sampling':
        stage_sampling(a.games, a.batch, rules=a.arms.split(',') if a.arms else None)
    elif a.stage == 'rep':
        stage_rep(a.iters, a.est, a.batch, tuple(a.reps.split(',')), games=a.games if a.est != 'S0' else None,
                  arms=a.arms.split(',') if a.arms else None, seeds=tuple(int(x) for x in a.seeds.split(',')))
    elif a.stage == 'maint':
        stage_maint(a.iters)
    elif a.stage == 'growth':
        stage_growth(a.games, a.growth)


if __name__ == '__main__':
    main()
