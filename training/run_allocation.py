"""Uniform, root-adaptive, recursive-adaptive and oracle allocation of search operations.

SPDX-License-Identifier: BSL-1.0.

Section 7 of the revised brief, on frozen neural blueprints (naturally
occurring errors). One *operation* refines the public subtree rooted at a
public state o: k local CFR+ iterations on that region with the rest of the
strategy and the opponent's incoming reach fixed (milestone-1
`local_optimize`), followed by exact per-seat certification (a seat's rows
are replaced only if an exact best response shows its contribution to
exploitability falls). Exploitability is therefore monotone for every
policy, and the comparison is about where computation goes.

Policies:
  A 'uniform'    refine the whole game every time;
  B 'root'       decide at the root only: the whole game or one depth-1
                 subtree, by priority density;
  C 'recursive'  descend from the root while the best child holds at least
                 `rho` of its parent's subtree priority, then refine there
                 (a local stopping rule applied at every level);
  D 'oracle'     offline: try every subtree operation and take the largest
                 exact exploitability reduction per unit work (diagnostic).

Priority (deployable): the summed positive instantaneous counterfactual
regret of the current strategy in the subtree, from one traversal per seat;
its cost is charged as controller overhead.
"""

import argparse
from copy import deepcopy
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
from generic_neural_tree import best_responses, evaluate, forward
import negamix_nested as nn

ROWS = (8, 16, 64, 256)
POLICIES = ('uniform', 'root', 'recursive', 'oracle')


class Subtrees:
    def __init__(self, game):
        self.game = game
        g = game.game
        nobs = len(game.seat)
        self.children = [[] for _ in range(nobs)]
        for o in range(nobs):
            prev = game.parent[o, 0]
            if prev >= 0 and o not in self.children[prev]:
                self.children[prev].append(o)
        self.root = int(game.levels[0][0])
        self.topo = nn.Topology.of(g)
        self.desc = {}
        for o in reversed(range(nobs)):
            s = {o}
            for c in self.children[o]:
                s |= self.desc[c]
            self.desc[o] = s
        self.obs_of_row = game.row_obs
        info, owners = g.data[2], g.data[1]
        self.layouts = {}
        for o in range(nobs):
            roots = [int(h) for h, ob, *_ in game.histories if ob == o]
            region = nn.close_region(g, self.topo, roots)
            self.layouts[o] = nn.region_layout(g, self.topo, region, None)
        self.rows = {o: np.flatnonzero(np.isin(self.obs_of_row, list(self.desc[o]))) for o in range(nobs)}


def priority(game, p):
    """Positive instantaneous counterfactual regret per observation (both seats)."""
    g = game.game
    reach = forward(p, g.data)
    pr = np.zeros(len(game.seat))
    for seat in (0, 1):
        q, _ = evaluate(p, reach, g.data, seat)
        for i in np.flatnonzero(g.seats == seat):
            n = g.counts[i]
            base = float(p[i, :n] @ q[i, :n])
            pr[game.row_obs[i]] += float(np.maximum(q[i, :n] - base, 0.).sum())
    return pr


def contributions(game, p):
    r = best_responses(p, game.tree)
    return float(r[0]), float(r[1])


def operate(game, sub, p, o, k, state):
    """Refine subtree o with persistent per-row CFR+ state; certified per seat.

    The state table is shared by all operations (milestone 1's 'keep' rule),
    so repeated operations on a region keep accumulating instead of
    re-deriving the same rejected candidate. Returns (new p, work, accepted).
    """
    g = game.game
    lay = sub.layouts[o]
    n = len(g.data[1])
    if not len(lay.live):
        return p, 0, ()
    _, avg, _ = nn.local_optimize(g, lay, p, np.zeros(n), k, False, True, state)
    work = 2*k*len(lay.nodes) + 2*n
    before = contributions(game, p)
    cand = p.copy()
    cand[lay.live] = avg[lay.live]
    after = contributions(game, cand)
    out = p.copy()
    accepted = []
    for s, comp in ((0, 1), (1, 0)):                 # r[1] measures seat 0's strategy, r[0] seat 1's
        if after[comp] < before[comp] - 1e-15:
            rows = lay.live[g.seats[lay.live] == s]
            out[rows] = cand[rows]
            accepted.append(s)
    return out, work, tuple(accepted)


def choose(policy, game, sub, p, step, rho=.5):
    """Next operation target and controller overhead in history visits.

    'uniform' always refines the whole game (every row equally). 'root'
    decides once, at the root, between the whole game and each depth-1
    subtree by priority density (priority per region node). 'recursive'
    applies a stopping rule at every level: refine the current subtree unless
    one child holds at least `rho` of its priority, in which case descend.
    """
    n = len(game.game.data[1])
    if policy == 'uniform':
        return sub.root, 0
    pr = priority(game, p)
    mass = {o: sum(pr[x] for x in sub.desc[o]) for o in range(len(game.seat))}
    if policy == 'root':
        options = [sub.root] + sub.children[sub.root]
        return max(options, key=lambda o: mass[o]/max(1, len(sub.layouts[o].nodes))), 4*n
    node = sub.root
    while sub.children[node]:
        best = max(sub.children[node], key=lambda o: mass[o])
        if mass[best] < rho*mass[node]:
            break
        node = best
    return node, 4*n


def exploit(game, p):
    r = best_responses(p, game.tree)
    return max(0., float(r.sum())/2.)


def run_policy(game, sub, p0, policy, k, budget):
    p, work, step = p0.copy(), 0, 0
    state = nn.LocalState.empty(p0.shape)
    trace = [(0, exploit(game, p), None)]
    while work < budget:
        if policy == 'oracle':
            best = None
            for o in range(len(game.seat)):
                if o == sub.root and len(sub.children[o]):
                    pass
                trial = deepcopy(state)
                q, w, acc = operate(game, sub, p, o, k, trial)
                if w == 0:
                    continue
                gain = (exploit(game, p) - exploit(game, q))/w
                if best is None or gain > best[0]:
                    best = (gain, q, w, o, trial)
            if best is None:
                break
            _, p, w, o, state = best
            work += w
        else:
            o, overhead = choose(policy, game, sub, p, step)
            p, w, _ = operate(game, sub, p, o, k, state)
            work += w + overhead
        step += 1
        trace.append((work, exploit(game, p), int(o)))
        if step > 400:
            break
    return trace


def job(args):
    name, method, seed, it, pol, ckdir, out, k, budget = args
    torch.set_num_threads(1)
    game = Benchmark(name)
    if method == 'injected':
        # Localised blunders (residual_inputs fixtures): it indexes the fixture, pol names it.
        p0 = np.load(ckdir/f'{name}.npz')['profiles'][it]
    else:
        ck = load(ckdir/f'nnue-{name}-{method}-s{seed}-it{it}.pt.gz')
        net = model(game, ck['cfg'], True)
        net.load_state_dict(ck['net'])
        p0 = rollout(game, net, average=pol == 'average')[0]
    sub = Subtrees(game)
    rows = []
    for policy in POLICIES:
        tick = perf_counter()
        trace = run_policy(game, sub, p0, policy, k, budget)
        rows.append(dict(game=name, method=method, seed=seed, train=it, policy=pol, allocation=policy, k=k,
                         trace=trace, seconds=perf_counter() - tick, histories=len(game.tree[1])))
    with gzip.open(out/f'alloc-{name}-{method}-s{seed}-it{it}-{pol}.jsonl.gz', 'wt') as s:
        for r in rows:
            s.write(json.dumps(r) + '\n')
    return name, it, pol, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['kuhn', 'leduc'])
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fixtures', type=Path, help='residual_inputs directory for injected blunders')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.fixtures:
        for g in args.games:
            n = len(Benchmark(g).tree[1])
            meta = json.loads((args.fixtures/f'{g}.json').read_text())
            for j, m in enumerate(meta):
                if m['source'] in ('nash+flip', 'nash+leak') or (m['source'] in ('frozen+flip', 'frozen+leak')
                                                                  and m['seed'] == 0):
                    label = f"{m['source']}-{m['optimizer']}"
                    jobs.append((g, 'injected', m['seed'], j, label, args.fixtures, args.output, args.k, 4*n*256))
    for g in args.games:
        n = len(Benchmark(g).tree[1])
        budget = 4*n*256                     # matched to 256 full-width search iterations
        jobs += [(g, 'pdcfr+', s, it, pol, args.checkpoints, args.output, args.k, budget)
                 for s in (0, 42) for it in ROWS for pol in ('average', 'current')]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, j) for j in jobs]):
            print(*f.result(), flush=True)


if __name__ == '__main__':
    main()
