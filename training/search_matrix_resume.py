"""Supplementary matrix family: search warm-started from the frozen network's own memory.

SPDX-License-Identifier: BSL-1.0.

The analytic NNUE stores its strategic optimizer state in weights: the
cumulative-regret and realisation-average readouts (decoded at the zero
context exactly as Codex's trainer does, `nnue_cfr_optimizer.decode`) and the
current (predicted) policy. 'resume' runs k search iterations of the
checkpoint's own recurrence from that decoded state with clocks continuing at
the checkpoint's iteration t, without writing anything back to the network
(frozen weights, search-local state). It deploys the search's realisation
average. 'resume-certified' deploys it per seat only when an exact best
response certifies an improvement over the incumbent (initially the row's
blueprint), as in `search_matrix`.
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
from cfr_optimizer import SCHEDULES, batch
from nnue_cfr_optimizer import decode
from search_matrix import BUDGETS, components, exploit, normalize, pinned_loss


def job(args):
    name, method, seed, ckdir, out, pinned = args
    torch.set_num_threads(1)
    game = Benchmark(name)
    n = len(game.tree[1])
    sch = SCHEDULES[method]
    star = None
    if pinned:
        from pinned_root import security_lp
        star = security_lp(game.game, 0).value
    cache = {}
    tag = f'nnue-{name}-{method}-s{seed}'
    with gzip.open(out/f'matrix-resume-{tag}.jsonl.gz', 'wt') as stream:
        for it in BUDGETS:
            ck = load(ckdir/f'{tag}-it{it}.pt.gz')
            net = model(game, ck['cfg'], True)
            net.load_state_dict(ck['net'])
            if it == 0:
                p = rollout(game, net)[0]
                r, x = .1*p, np.zeros_like(p)
            else:
                p, r, x = decode(game, net, ck['stats']['regret_scale'], ck['stats']['average_mass'])
            state = (p.copy(), r.copy(), x.copy(), np.zeros_like(p))
            snaps, done, clock = {}, 0, 0.
            for k in BUDGETS[1:]:
                tick = perf_counter()
                batch(*state, game.tree, sch.kind, sch.alpha, sch.beta, sch.gamma, sch.damping, it + done, it + k, 0, 0)
                clock += perf_counter() - tick
                done = k
                snaps[k] = (normalize(game, state[2]), clock)
            for policy in ('current', 'average'):
                bp = rollout(game, net, average=policy == 'average')[0]
                if policy == 'average' and it == 0:
                    bp = normalize(game, np.zeros_like(bp))
                base = components(game, bp)
                raw, cert = [], []
                inc, inc_r = bp.copy(), list(base)
                seat_rows = [game.game.seats == s for s in (0, 1)]
                for j, k in enumerate(BUDGETS):
                    q, sec = (bp, 0.) if k == 0 else snaps[k]
                    rq = components(game, q)
                    raw.append(dict(k=k, exploit=exploit(rq), r0=rq[0], r1=rq[1], work=4*n*k, seconds=sec))
                    if k:
                        for s, comp in ((0, 1), (1, 0)):
                            if rq[comp] < inc_r[comp] - 1e-15:
                                inc[seat_rows[s]] = q[seat_rows[s]]
                                inc_r[comp] = rq[comp]
                    rc = components(game, inc)
                    cert.append(dict(k=k, exploit=exploit(rc), r0=rc[0], r1=rc[1], work=4*n*k + 2*n*j, seconds=sec))
                    if pinned:
                        raw[-1]['pinned_loss'] = pinned_loss(game, q, cache, star)
                        cert[-1]['pinned_loss'] = pinned_loss(game, inc, cache, star)
                for fam, cells in (('resume', raw), ('resume-certified', cert)):
                    stream.write(json.dumps(dict(game=name, method=method, seed=seed, train=it, policy=policy,
                                                 family=fam, histories=n, cells=cells)) + '\n')
            stream.flush()
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    jobs = [(g, m, s, args.checkpoints, args.output, g in ('kuhn', 'leduc'))
            for g in ('leduc', 'kuhn', 'perturbed', 'rps', 'pennies') for m in ('pdcfr+', 'cfr+') for s in (0, 42)]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            print(f.result(), flush=True)


if __name__ == '__main__':
    main()
