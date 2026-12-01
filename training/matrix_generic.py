"""Training x search matrix for games outside Codex's three-type learner (KP-13), with cross-checks.

SPDX-License-Identifier: BSL-1.0.

Uses the generic T-type NNUE (`selfplay_net`) with the generalised analytic
projection (`analytic_fit`, Codex's PR #49 construction extended to T types)
and the same predictive DCFR+ / CFR+ recurrences, width 64, variant D. For
KP-3 and LP the same pipeline is a cross-check against Codex's learner.
Checkpoints at 0, 1, ..., 1024 iterations are evaluated with every search
family of `search_matrix` plus the resume families of
`search_matrix_resume`, in the same output format.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cfr_optimizer import SCHEDULES, batch
from search_matrix import BUDGETS, components, exploit, normalize, pinned_loss, search_cells
from selfplay_net import rollout
from selfplay_train import Config, Learner


def resume_cells(chart, state_tuple, it, method, bp):
    sch = SCHEDULES[method]
    n = len(chart.tree[1])
    p, r, x = state_tuple
    state = (p.copy(), r.copy(), x.copy(), np.zeros_like(p))
    raw, cert = [], []
    inc, inc_r = bp.copy(), list(components(chart, bp))
    seat_rows = [chart.game.seats == s for s in (0, 1)]
    done, clock = 0, 0.
    for j, k in enumerate(BUDGETS):
        if k:
            tick = perf_counter()
            batch(*state, chart.tree, sch.kind, sch.alpha, sch.beta, sch.gamma, sch.damping, it + done, it + k, 0, 0)
            clock += perf_counter() - tick
            done = k
            q = normalize(chart, state[2])
        else:
            q = bp
        rq = components(chart, q)
        raw.append(dict(k=k, exploit=exploit(rq), r0=rq[0], r1=rq[1], work=4*n*k, seconds=clock, q=q))
        if k:
            for s, comp in ((0, 1), (1, 0)):
                if rq[comp] < inc_r[comp] - 1e-15:
                    inc[seat_rows[s]] = q[seat_rows[s]]
                    inc_r[comp] = rq[comp]
        rc = components(chart, inc)
        cert.append(dict(k=k, exploit=exploit(rc), r0=rc[0], r1=rc[1], work=4*n*k + 2*n*j, seconds=clock, q=inc.copy()))
    return {'resume': raw, 'resume-certified': cert}


def job(args):
    name, method, seed, out = args
    torch.set_num_threads(1)
    learner = Learner(Config(game=name, mode='analytic', method=method, seed=seed, horizon=1024))
    chart = learner.chart
    from pinned_root import security_lp
    star = security_lp(chart.game, 0).value
    cache = {}
    tag = f'generic-{name}-{method}-s{seed}'
    ckdir = out/'checkpoints'
    ckdir.mkdir(parents=True, exist_ok=True)
    log = []
    with gzip.open(out/f'matrix-{tag}.jsonl.gz', 'wt') as stream:
        for it in BUDGETS:
            while learner.t < it:
                info = learner.iterate()
            learner.save(ckdir/f'{tag}-it{it}.pt.gz')
            current = rollout(chart, learner.net)[0]
            average = rollout(chart, learner.net, average=True)[0] if it else normalize(chart, np.zeros_like(current))
            memory = learner.decode() if it else (current.copy(), .1*current, np.zeros_like(current))
            log.append(dict(iteration=it, current=chart.exploit(current), average=chart.exploit(average),
                            train_seconds=learner.stats['train_seconds'], traversals=learner.stats['traversals']))
            for policy, bp in (('current', current), ('average', average)):
                cells = search_cells(chart, bp)
                cells.update(resume_cells(chart, memory, it, method, bp))
                for fam, row in cells.items():
                    for c in row:
                        q = c.pop('q')
                        c['pinned_loss'] = pinned_loss(chart, q, cache, star)
                    stream.write(json.dumps(dict(game=name, method=method, seed=seed, train=it, policy=policy,
                                                 family=fam, histories=len(chart.tree[1]), learner='generic-analytic',
                                                 cells=row)) + '\n')
            stream.flush()
    (out/f'learning-{tag}.json').write_text(json.dumps(log, indent=1))
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['kuhn13'])
    parser.add_argument('--methods', nargs='+', default=['pdcfr+', 'cfr+'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(g, m, s, args.output) for g in args.games for m in args.methods for s in (0, 42)]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            print(f.result(), flush=True)


if __name__ == '__main__':
    main()
