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


def one(label, make_learner, est, iters, seed=0, checkpoints=4096, **meta):
    L = make_learner()
    t0 = time.perf_counter()
    tr = run(L, est, iters, seed=seed, checkpoints=checkpoints)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--iters', type=int, default=100_000)
    a = p.parse_args()
    {'s0': stage_s0}[a.stage](a.iters)


if __name__ == '__main__':
    main()
