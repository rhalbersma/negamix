# SPDX-License-Identifier: BSL-1.0
"""Experiment driver for docs/neurd-operators.md.  Writes gzip JSON under results/calibration/neurd-operators/.

Protocol (predeclared):
  * step sizes are tuned on pilot seed 1 only, over GRID, separately per (game, representation, signal, batch);
    selection metric: tail-32-checkpoint maximum of the arm's own target, average for A/B (averaging arms),
    current for C/D/E; ties -> smaller eta.  Reported seeds: 0 and 42.
  * identical across arms: architecture, initialisation (per seed), sampling stream (common random numbers per
    seed and batch), exploration (KP3 eps = .1, matrix eps = .02), budgets, 1024 evenly spaced checkpoints.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results/calibration/neurd-operators'
RECIPE = 'v1-imit3'   # v0: no logit threshold (archived, failed on NNUE); v1: NeuRD logit threshold 8 on all arms
ARM = {'hedge': 'A', 'ohedge': 'B', 'hedge-dim': 'C', 'ohedge-dim': 'D', 'mmd': 'E'}
GRID = {
    'hedge': [dict(eta=e) for e in (.1, .3, 1., 3.)],
    'ohedge': [dict(eta=e) for e in (.1, .3, 1., 3.)],
    'hedge-dim': [dict(eta=e, tau=64.) for e in (.3, 1., 3.)],
    'ohedge-dim': [dict(eta=e, tau=64.) for e in (.3, 1., 3.)],
    'mmd': [dict(eta=e, alpha=.1, gamma=ga) for e in (.3, 1.) for ga in (.05, .01)],
}
GAMES = ('MP', 'RPS*', 'KP3')


def thin(tr, n=400):
    k = len(tr['iter'])
    idx = np.unique(np.round(np.geomspace(1, k, n)).astype(int) - 1) if k > n else np.arange(k)
    return {a: (b[idx].tolist() if isinstance(b, np.ndarray) else b) for a, b in tr.items()}


def job(j):
    import torch
    torch.set_num_threads(1)
    from neurd_ops import Learner, evaluate_artefact, make_game, run, summarise
    G = make_game(j['game'])
    L = Learner(G, j['rep'], j['op'], seed=j['seed'], opt=j.get('opt', 'sgd'),
                imitate=j['signal'] == 'sampled', **j['hyper'])
    if j.get('warm'):
        j['warm_start_hnc'] = L.warm_start(G.equilibrium())
    t0 = time.perf_counter()
    tr = run(L, j['signal'], B=j.get('B', 1), budget_games=j.get('games'), iters=j.get('iters'), seed=j['seed'])
    s = summarise(tr, j['game'])
    s['wall'] = time.perf_counter() - t0
    s['recipe'] = RECIPE
    s['lambda_max'] = L.lam
    s['lr'] = L.lr
    if L.ratio:
        r = np.array(L.ratio); c = np.array(L.cos)
        s['update_ratio'] = dict(median=float(np.median(r)), p10=float(np.quantile(r, .1)),
                                 p90=float(np.quantile(r, .9)), cos_median=float(np.median(c)))
    h = len(tr['bias']) // 2
    s['bias'] = dict(current_mean_late=float(tr['bias'][h:].mean()), average_final=float(tr['bias_avg'][-1]),
                     current_final=float(tr['bias'][-1]))
    blob = L.artefact()
    s['reloaded'] = evaluate_artefact(blob, G, j['rep'], j['seed'])
    if not j.get('warm') or True:
        s['reloaded']['average_observer'] = G.hnc_independent(L.average())
    if j.get('save'):
        d = ROOT / 'artefacts'; d.mkdir(parents=True, exist_ok=True)
        (d / (j['label'].replace('*', 'x') + '.pt')).write_bytes(blob)
    print(j['label'], 'cur %.2e avg %.2e pol %.2e imit %s %.0fs' % (
        s['current']['final'], s['average']['final'], s['polyak']['final'],
        '%.2e' % s['imit']['final'] if 'imit' in s else '-', s['wall']), flush=True)
    return dict(job=j, summary=s, trace=thin(tr))


def label(j):
    h = ''.join(f'-{k}{v:g}' for k, v in j['hyper'].items())
    return '{game}-{rep}-{signal}-B{B}-{arm}{op}{h}-{opt}-s{seed}{w}'.format(
        arm=ARM[j['op']] + ':', h=h, w='-warm' if j.get('warm') else '', B=j.get('B', 1), opt=j.get('opt', 'sgd'),
        **{k: j[k] for k in ('game', 'rep', 'signal', 'op', 'seed')})


def execute(jobs, name, procs):
    for j in jobs:
        j['label'] = label(j)
    with mp.get_context('fork').Pool(procs) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    ROOT.mkdir(parents=True, exist_ok=True)
    with gzip.open(ROOT / f'{name}.json.gz', 'wt') as f:
        json.dump(rows, f, default=float)
    return rows


def load(name):
    with gzip.open(ROOT / f'{name}.json.gz', 'rt') as f:
        return json.load(f)


def select(rows):
    """Predeclared selection on pilot seed 1 (see module docstring)."""
    best = {}
    for r in rows:
        j, s = r['job'], r['summary']
        key = (j['game'], j['rep'], j['op'])
        target = 'average' if j['op'] in ('hedge', 'ohedge') else 'current'
        score = (s[target]['tail32_max'], j['hyper']['eta'])
        if key not in best or score < best[key][0]:
            best[key] = (score, j['hyper'])
    return {k: v[1] for k, v in best.items()}


def tune_jobs(reps, signal, B, budget, games=GAMES):
    out = []
    for g in games:
        for rep in reps:
            if rep == 'nnue' and g != 'KP3' and False:
                continue
            for op, grid in GRID.items():
                for h in grid:
                    j = dict(game=g, rep=rep, op=op, hyper=h, signal=signal, B=B, seed=1)
                    j['iters' if signal == 'exact' else 'games'] = budget
                    out.append(j)
    return out


def main_jobs(sel, signal, B, budget, warm=False, save=False, seeds=(0, 42)):
    out = []
    for (g, rep, op), h in sel.items():
        for sd in seeds:
            j = dict(game=g, rep=rep, op=op, hyper=h, signal=signal, B=B, seed=sd, warm=warm, save=save)
            j['iters' if signal == 'exact' else 'games'] = budget
            out.append(j)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--reps', default='tabular,nnue')
    p.add_argument('--B', type=int, default=64)
    p.add_argument('--budget', type=int, default=0)
    p.add_argument('--games', default=','.join(GAMES))
    a = p.parse_args()
    reps = a.reps.split(',')
    gm = tuple(a.games.split(','))
    tag = f"{'-'.join(reps)}-{'-'.join(x.replace('*', 'x') for x in gm)}"
    if a.stage == 'exact':                        # labelled diagnostic, outside (0,0)
        it = a.budget or 2000
        rows = execute(tune_jobs(reps, 'exact', 1, it, gm), f'exact-tune-{tag}', a.procs)
        sel = select(rows)
        execute(main_jobs(sel, 'exact', 1, it), f'exact-main-{tag}', a.procs)
        execute(main_jobs(sel, 'exact', 1, it, warm=True), f'exact-warm-{tag}', a.procs)
    elif a.stage == 'sampled':
        bud = a.budget or 1_000_000
        tn = f'sampled-tune-B{a.B}-{tag}'
        # tuning reads only current/average, so a finished tuning file is reused (its imit column is imitation v1)
        rows = load(tn) if (ROOT / f'{tn}.json.gz').exists() else execute(
            tune_jobs(reps, 'sampled', a.B, bud // 10, gm), tn, a.procs)
        sel = select(rows)
        execute(main_jobs(sel, 'sampled', a.B, bud, save='nnue' in reps), f'sampled-main-B{a.B}-{bud}-{tag}', a.procs)
        execute(main_jobs(sel, 'sampled', a.B, bud // 10, warm=True), f'sampled-warm-B{a.B}-{tag}', a.procs)
    elif a.stage == 'batch':                      # lower-variance signals: retuned at each batch on seed 1
        bud = a.budget or 10_000_000
        tn = f'batch-tune-B{a.B}-{tag}'
        rows = load(tn) if (ROOT / f'{tn}.json.gz').exists() else execute(
            tune_jobs(reps, 'sampled', a.B, bud // 10, gm), tn, a.procs)
        execute(main_jobs(select(rows), 'sampled', a.B, bud), f'batch-main-B{a.B}-{bud}-{tag}', a.procs)
    elif a.stage == 'adam':                       # KP3, exact full width, operator B at its exact-tuned eta
        it = a.budget or 2000
        sel = select(load('exact-tune-tabular-nnue-MP-RPSx-KP3'))
        jobs = []
        for rep in ('tabular', 'nnue'):
            for opt in ('sgd', 'adam', 'adam-b0', 'sgd-mom', 'nsgd'):
                jobs.append(dict(game='KP3', rep=rep, op='ohedge', hyper=sel[('KP3', rep, 'ohedge')], signal='exact',
                                 iters=it, seed=0, opt=opt))
        execute(jobs, 'adam-check', a.procs)


if __name__ == '__main__':
    main()
