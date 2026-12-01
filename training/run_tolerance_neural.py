"""Practical-tolerance certified deployment on frozen neural checkpoints.

SPDX-License-Identifier: BSL-1.0.

Blueprints are the analytic NNUE checkpoints of `matrix_checkpoints.py`
(Codex's learner): naturally occurring neural errors, no injection. The
`residual.Residual` controller refines seat 0's root policy and deploys it
under strict, anchored, absolute or union rules.

Units and semantics. The controller certifies phi (the opponent's best
attainable payoff once seat 0's root policy is pinned and the continuation
is optimal), so its tolerance eps bounds the one-sided *pinned-root*
security loss: phi(deployed) <= phi(reference) + eps. Leduc exploitability
is the half sum of the two seats' best-response values in BB/hand. A
one-sided change of delta in seat 0's security changes exploitability by
delta/2. A practical exploitability tolerance tau (10, 3, 1, 0.3, 0.1 mBB)
is therefore run as eps = 2 tau on phi. Continuation-witness uncertainty
(u - phi) and opponent-witness uncertainty (phi* - l*) are not losses; they
only delay certification. They are recorded separately.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model
from pinned_root import pin_game, root_rows, security_lp
import residual as R

TAUS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)          # exploitability tolerances (BB/hand in Leduc)
ROWS = (4, 16, 64, 256, 1024)
FULL = {'G': .4, 'P': .3, 'B': .3}
BUDGET = {'kuhn': 3e6, 'leduc': 1e7}


def configs():
    yield 'strict', dict(rule='strict', eps=0.)
    for rule in ('union', 'anchored', 'absolute'):
        for tau in TAUS:
            yield f'{rule}@{tau*1e3:g}mBB', dict(rule=rule, eps=2*tau)


def blueprint(game, path, policy):
    ck = load(path)
    net = model(game, ck['cfg'], True)
    net.load_state_dict(ck['net'])
    return rollout(game, net, average=policy == 'average')[0]


def job(args):
    name, method, seed, it, policy, ckdir, out = args
    torch.set_num_threads(1)
    game = Benchmark(name)
    g = game.game
    star = security_lp(g, 0).value
    rows = root_rows(g, 0)
    p = blueprint(game, ckdir/f'nnue-{name}-{method}-s{seed}-it{it}.pt.gz', policy)
    cache = {}

    def delta(root):
        key = root.tobytes()
        if key not in cache:
            q = p.copy()
            q[rows] = root
            cache[key] = security_lp(pin_game(g, 0, rows, q).game, 0).value - star
        return cache[key]

    base_types = R.type_losses(g, p, star)
    results = []
    for label, cfg in configs():
        tick = perf_counter()
        res = R.run(g, p, 'cfr+', cfg['rule'], BUDGET[name], eps=cfg['eps'], weights=FULL)
        pts = []
        for pt in res.points:
            pts.append([pt.work, delta(pt.deployed), delta(pt.candidate), pt.upper, pt.kind, pt.anchors])
        q = p.copy()
        q[rows] = res.points[-1].deployed
        types = R.type_losses(g, q, star)
        results.append(dict(game=name, method=method, seed=seed, train=it, policy=policy, config=label,
                            rule=cfg['rule'], eps=cfg['eps'], blueprint_delta=delta(p[rows]),
                            blueprint_exploit=game.exploit(p), points=pts, work_split=dict(res.work),
                            types_blueprint=base_types.tolist(), types_final=types.tolist(),
                            prior=res.prior.tolist(), seconds=perf_counter() - tick,
                            anchor_delta=delta(res.anchor), anchors=res.anchors))
    with gzip.open(out/f'tol-{name}-{method}-s{seed}-it{it}-{policy}.jsonl.gz', 'wt') as s:
        for r in results:
            s.write(json.dumps(r) + '\n')
    return name, method, seed, it, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['leduc', 'kuhn'])
    parser.add_argument('--methods', nargs='+', default=['pdcfr+'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(g, m, s, it, pol, args.checkpoints, args.output) for g in args.games for m in args.methods
            for s in (0, 42) for it in ROWS for pol in ('average', 'current')]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            print(*f.result(), flush=True)


if __name__ == '__main__':
    main()
