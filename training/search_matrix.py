"""Training x decision-time search matrix with frozen NNUE weights.

SPDX-License-Identifier: BSL-1.0.

Rows: NNUE checkpoints after 0, 1, 2, ..., 1024 strategic training
iterations (`matrix_checkpoints.py`). Columns: decision-time search budgets of
0, 1, 2, ..., 1024 search iterations. A cell is the exact exploitability of
the complete strategy actually deployed after that search, for both seats.
The network's weights are frozen: it supplies the blueprint (its current
policy by deployment, or its realisation-average readout). Every search
below is search-local and discarded after the decision.

Search families (one search iteration = one strategic refinement update):

* 'cfr+', 'pdcfr+': full-width refinement of the whole game from the
  blueprint (Codex's published recurrences, `cfr_optimizer`): the
  blueprint is the first behaviour, regret pseudomass 0.1 times it, a
  fresh average and fresh clocks. The raw search average is deployed
  (uncertified). 'cfr+-current' deploys the search's current policy.
* 'certified': the 'cfr+' search average, deployed per seat only when an
  exact best response certifies that this seat's strategy concedes less
  than the incumbent's (exploitability is separable by seat, so the deployed
  exploitability is nonincreasing). Certification costs one best response
  per checkpoint of the search.
* 'nested-d1', 'nested-d2': PR #37's recursive nested certified search
  (`negamix_nested.run_nested`), regions of balanced depth 1 or 2, k CFR+
  iterations per region invocation, one depth-first sweep; continuation
  values at region cutoffs are the frozen blueprint's (exact critic
  traversals); windows keep the opponent's best response nonincreasing.

Work is counted in history visits: a full-width iteration is 4|H| (two
reach and two value passes); a best response is 2|H|; the nested search
reports its own visit counters.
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
from cfr_optimizer import SCHEDULES, batch, state_from
from generic_neural_tree import best_responses
import negamix_nested as nn

BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
FAMILIES = ('cfr+', 'cfr+-current', 'pdcfr+', 'certified', 'nested-d1', 'nested-d2')


def normalize(game, x):
    legal = game.legal[game.row_obs]
    x = np.maximum(x, 0.)*legal
    mass = x.sum(1, keepdims=True)
    return np.where(mass > 0., x/np.maximum(mass, 1e-300), legal/legal.sum(1, keepdims=True))


def components(game, p):
    """Per-seat best-response values (r0 against seat 1's strategy, r1 against seat 0's)."""
    r = best_responses(p, game.tree)
    return float(r[0]), float(r[1])


def exploit(r):
    return max(0., (r[0] + r[1])/2.)


def full_width(game, p, method):
    """Snapshots of the full-width search at every budget: (average, current, seconds)."""
    sch = SCHEDULES[method]
    state = state_from(p)
    out = {0: (p.copy(), p.copy(), 0.)}
    done, clock = 0, 0.
    for k in BUDGETS[1:]:
        tick = perf_counter()
        batch(*state, game.tree, sch.kind, sch.alpha, sch.beta, sch.gamma, sch.damping, done, k, 0, 0)
        clock += perf_counter() - tick
        done = k
        out[k] = (normalize(game, state[2]), state[0].copy(), clock)
    return out


def search_cells(game, p):
    """All families for one blueprint; returns {family: [cell per budget]}."""
    n = len(game.tree[1])
    res = {}
    base = components(game, p)
    snaps = {m: full_width(game, p, m) for m in ('cfr+', 'pdcfr+')}
    for fam, (m, idx) in (('cfr+', ('cfr+', 0)), ('cfr+-current', ('cfr+', 1)), ('pdcfr+', ('pdcfr+', 0))):
        cells = []
        for k in BUDGETS:
            q = snaps[m][k][idx]
            r = components(game, q)
            cells.append(dict(k=k, exploit=exploit(r), r0=r[0], r1=r[1], work=4*n*k, seconds=snaps[m][k][2], q=q))
        res[fam] = cells
    # Exact per-seat certified deployment of the cfr+ search average.
    inc, inc_r = p.copy(), list(base)
    seat_rows = [game.game.seats == s for s in (0, 1)]
    cells, checks = [], 0
    for k in BUDGETS:
        cand = snaps['cfr+'][k][0]
        if k:
            r = components(game, cand)
            checks += 1
            # r[1] measures seat 0's strategy, r[0] seat 1's.
            for s, comp in ((0, 1), (1, 0)):
                if r[comp] < inc_r[comp] - 1e-15:
                    inc[seat_rows[s]] = cand[seat_rows[s]]
                    inc_r[comp] = r[comp]
        r = components(game, inc)
        cells.append(dict(k=k, exploit=exploit(r), r0=r[0], r1=r[1], work=4*n*k + 2*n*checks,
                          seconds=snaps['cfr+'][k][2], q=inc.copy()))
    res['certified'] = cells
    for depth in (1, 2):
        cells = []
        for k in BUDGETS:
            if k == 0:
                cells.append(dict(k=0, exploit=exploit(base), r0=base[0], r1=base[1], work=0, seconds=0., q=p.copy()))
                continue
            tick = perf_counter()
            q, session = nn.run_nested(game.game, p, depth, k, certify=True)
            sec = perf_counter() - tick
            r = components(game, q)
            cells.append(dict(k=k, exploit=exploit(r), r0=r[0], r1=r[1], work=int(sum(session.stats.visits().values())),
                              seconds=sec, q=q))
        res[f'nested-d{depth}'] = cells
    return res


def pinned_loss(game, q, cache, star):
    """Seat 0's intrinsic pinned-root loss of the deployed root policy (exact LP)."""
    from pinned_root import pin_game, root_rows, security_lp
    rows = root_rows(game.game, 0)
    key = q[rows].tobytes()
    if key not in cache:
        cache[key] = security_lp(pin_game(game.game, 0, rows, q).game, 0).value - star
    return cache[key]


def job(args):
    name, method, seed, ckdir, out, pinned = args
    torch.set_num_threads(1)
    game = Benchmark(name)
    star = None
    if pinned:
        from pinned_root import security_lp
        star = security_lp(game.game, 0).value
    cache = {}
    tag = f'nnue-{name}-{method}-s{seed}'
    path = out/f'matrix-{tag}.jsonl.gz'
    with gzip.open(path, 'wt') as stream:
        for it in BUDGETS:
            ck = load(ckdir/f'{tag}-it{it}.pt.gz')
            net = model(game, ck['cfg'], True)
            net.load_state_dict(ck['net'])
            for policy in ('current', 'average'):
                p = rollout(game, net, average=policy == 'average')[0]
                if policy == 'average' and it == 0:
                    p = normalize(game, np.zeros_like(p))       # empty average: uniform readout
                cells = search_cells(game, p)
                for fam, row in cells.items():
                    for c in row:
                        q = c.pop('q')
                        if pinned:
                            c['pinned_loss'] = pinned_loss(game, q, cache, star)
                    stream.write(json.dumps(dict(game=name, method=method, seed=seed, train=it, policy=policy,
                                                 family=fam, histories=len(game.tree[1]), cells=row)) + '\n')
                stream.flush()
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['pennies', 'rps', 'perturbed', 'kuhn', 'leduc'])
    parser.add_argument('--methods', nargs='+', default=['pdcfr+', 'cfr+'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(g, m, s, args.checkpoints, args.output, g in ('kuhn', 'leduc'))
            for g in args.games for m in args.methods for s in args.seeds]
    jobs.sort(key=lambda j: j[0] != 'leduc')            # longest first
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            print(f.result(), flush=True)


if __name__ == '__main__':
    main()
