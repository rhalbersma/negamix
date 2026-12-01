"""Search-enhanced self-play RL (ReBeL Algorithm 1) with depth-limited predictive DCFR+ and NNUE networks.

SPDX-License-Identifier: BSL-1.0.

usage: python search_rl.py --output DIR --tag NAME --config '{"game": "leduc", "depth": "round", ...}'

Each episode starts at the initial PBS of the game and repeats until a terminal is sampled:
  1. search the PBS with temporary predictive DCFR+ (local_search.Searcher): leaves at the depth limit are
     valued on every iteration by the range-conditioned value network; the first iterate is the
     range-independent blueprint (warm start);
  2. replay targets: the root per-hand counterfactual best-response values (value buffer) and the average
     policy at every information set of the subgame, weighted by its own-range reach (policy buffer);
  3. draw an iteration t (probability proportional to its averaging weight), sample a deal from the exact
     PBS and walk the subgame along pi^t (one seat explores uniformly with probability epsilon) to a leaf;
     the next PBS is the leaf's public observation with the ranges induced by pi^t (CFR-D, ReBeL Sec. 5.2);
  4. Adam steps on both networks from uniformly sampled replay.
The solver's regrets, predictions and averages are discarded after every search.

Diagnostics at log-spaced episodes, exact and never used for training: exploitability of the unsearched
blueprint, of the searched agent (ReBeL's safe test-time procedure, local_search.safe_agent), and the
value network's error on held-out round-2 PBSs against exact solves.
"""

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from local_search import Blueprint, Searcher, Values, compose, safe_agent, sub_reach
from pbs_value import deepstack_range, round_roots, strength_order
from selfplay_game import Chart


@dataclass
class Config:
    game: str = 'leduc'
    depth: object = 'round'          # leaves after `depth` public decisions, or at the next betting round
    iterations: int = 64             # T: strategic updates per search
    leaf: str = 'current'            # 'current': CFR-D (safe test-time agent); 'average': CFR-AVG (composed agent)
    episodes: int = 4096
    epsilon: float = .25             # ReBeL: one agent explores uniformly with probability 0.25
    warm: bool = True                # first solver iterate from the blueprint
    width: int = 64
    seed: int = 0
    lr: float = 3e-4                 # ReBeL (Liar's Dice / HUNL)
    value_steps: int = 8             # Adam steps per episode
    policy_steps: int = 8
    value_batch: int = 256
    policy_batch: int = 512
    value_capacity: int = 100000     # circular replay buffers (ReBeL: circular, sampled uniformly)
    policy_capacity: int = 200000
    eval_branches: int = 16          # iterations representing the safe agent's mixture in evaluation
    eval_points: int = 24
    time_limit: float = 7200.


class Replay:
    def __init__(self, capacity):
        self.capacity, self.items, self.next = capacity, [], 0

    def add(self, item):
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.next] = item
        self.next = (self.next + 1) % self.capacity


def heldout(chart, n=10, seed=777, iterations=512):
    """Exact per-hand values at DeepStack-random ranges on the round-2 roots (value diagnostic only)."""
    if chart.name != 'leduc':
        return None
    rng = np.random.default_rng(seed)
    exact = Searcher(chart, 'game', iterations)
    rows = []
    for s in round_roots(chart):
        order = strength_order(chart, s)
        for _ in range(n):
            r = np.stack([deepstack_range(order, rng), deepstack_range(order, rng)])
            res = exact.run(s.obs, r, None)
            rows.append((s.obs, r, res.values, res.mass))
    return rows


def value_error(values, rows):
    if not rows:
        return None
    obs = np.array([o for o, _, _, _ in rows])
    pred = values(obs, np.stack([r for _, r, _, _ in rows]))
    err, pbs = [], []
    for k, (_, r, v, m) in enumerate(rows):
        ok = m > 0
        err.append(np.abs(pred[k] - v)[ok].mean())
        w = m/np.maximum(m.sum(1, keepdims=True), 1e-300)
        pbs.append(np.abs((w*(pred[k] - v)).sum(1)).mean())
    return dict(hand_mae=float(np.mean(err)), pbs_mae=float(np.mean(pbs)))


def episode(cfg, chart, searcher, values, blueprint, vbuf, pbuf, rng, stats):
    T = chart.types
    sigma = blueprint.policy()
    obs = int(np.flatnonzero(chart.depth == 0)[0])
    r = np.full((2, T), 1./T)
    explorer = int(rng.integers(2))
    children, owners, info, chance = searcher.arrays[:4]
    groups = chart.game.groups
    searches = 0
    while True:
        res = searcher.run(obs, r, values, warm=sigma if cfg.warm else None, rng=rng)
        searches += 1
        stats['work'] += res.work
        stats['leaf_evaluations'] += res.leaf_evaluations
        stats['searches'] += 1
        stats['updates'] += cfg.iterations
        vbuf.add((obs, r.copy(), res.values, res.mass))
        sub = searcher.subgame(obs)
        for i in sub.infosets:
            if res.weights[i] > 0:
                pbuf.add((int(i), res.average[i].copy(), float(res.weights[i])))
        if not len(sub.leaves):
            break
        # sample a deal from the exact PBS and walk along pi^t to a leaf (or a terminal)
        k = sub.root_deal
        p_deal = r[0, k[:, 0]]*r[1, k[:, 1]]*chance[sub.roots]
        if p_deal.sum() <= 0:
            break
        h = int(sub.roots[rng.choice(len(p_deal), p=p_deal/p_deal.sum())])
        # CFR-D walks pi^t and passes its beliefs; CFR-AVG uses the average (ReBeL Sec. 5.2)
        pt = res.average if cfg.leaf == 'average' else res.sample_policy
        while not sub.leafmask[h] and owners[h] != -1:
            kids = [int(c) for c in children[h] if c >= 0]
            if owners[h] == -2:
                probs = np.array([chance[c]/chance[h] for c in kids])
            elif owners[h] == explorer and rng.random() < cfg.epsilon:
                probs = np.full(len(kids), 1./len(kids))
            else:
                probs = np.maximum(pt[info[h], :len(kids)], 0.)
                probs = probs/probs.sum() if probs.sum() > 0 else np.full(len(kids), 1./len(kids))
            h = kids[rng.choice(len(kids), p=probs)]
        if owners[h] == -1:
            break
        reach = sub_reach(pt, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
        ranges, live = searcher.leaf_ranges(sub, reach, r)
        nxt = int(groups[info[h]][0])
        slot = int(np.flatnonzero(sub.leaf_obs == nxt)[0])
        if not live[slot]:
            break
        obs, r = nxt, ranges[slot]
    return searches


def log_points(n, k):
    return sorted({0, n} | set(np.unique(np.geomspace(1, n, k).astype(int)).tolist()))


def run(cfg, output, tag):
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    chart = Chart(cfg.game)
    searcher = Searcher(chart, cfg.depth, cfg.iterations, leaf=cfg.leaf)
    values = Values(chart, cfg.width, cfg.seed, cfg.lr)
    blueprint = Blueprint(chart, cfg.width, cfg.seed, cfg.lr)
    vbuf, pbuf = Replay(cfg.value_capacity), Replay(cfg.policy_capacity)
    probe = heldout(chart)
    stats = dict(episodes=0, searches=0, updates=0, work=0, leaf_evaluations=0, adam=0, search_seconds=0.,
                 train_seconds=0., eval_seconds=0.)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    points = log_points(cfg.episodes, cfg.eval_points)
    clock = perf_counter()
    with gzip.open(out/f'{tag}.jsonl.gz', 'wt') as stream:
        def evaluate(n):
            tick = perf_counter()
            bp = blueprint.policy()
            if cfg.leaf == 'average':
                searched, eval_work = compose(searcher, values, bp, warm=cfg.warm)
            else:
                searched, eval_work = safe_agent(searcher, values, bp, branches=cfg.eval_branches, warm=cfg.warm)
            row = dict(episode=n, blueprint=chart.exploit(bp), searched=chart.exploit(searched),
                       value_error=value_error(values, probe), eval_work=eval_work, **stats)
            stats['eval_seconds'] += perf_counter() - tick
            if n == 0:
                row['config'] = asdict(cfg)
            stream.write(json.dumps(row, default=float) + '\n')
            stream.flush()
            return row

        evaluate(0)
        n = 0
        for n in range(1, cfg.episodes + 1):
            tick = perf_counter()
            episode(cfg, chart, searcher, values, blueprint, vbuf, pbuf, rng, stats)
            stats['search_seconds'] += perf_counter() - tick
            tick = perf_counter()
            if vbuf.items:
                obs, rr, vv, mm = map(np.array, zip(*vbuf.items))
                stats['adam'] += values.train(obs, rr, vv, mm, cfg.value_steps, cfg.value_batch, gen)
            if pbuf.items:
                rows, pol, w = map(np.array, zip(*pbuf.items))
                stats['adam'] += blueprint.train(rows, pol, w, cfg.policy_steps, cfg.policy_batch, gen)
            stats['train_seconds'] += perf_counter() - tick
            stats['episodes'] = n
            if n in points:
                evaluate(n)
            if perf_counter() - clock > cfg.time_limit:
                evaluate(n)
                break
    final = dict(stats, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    torch.save(dict(cfg=asdict(cfg), values=values.model.state_dict(), value_opt=values.optimizer.state_dict(),
                    blueprint=blueprint.net.state_dict(), blueprint_opt=blueprint.optimizer.state_dict(),
                    stats=stats, numpy_rng=rng.bit_generator.state, torch_gen=gen.get_state()), out/f'{tag}.pt')
    (out/f'{tag}.json').write_text(json.dumps(final, indent=1, default=float))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--config', default='{}')
    args = parser.parse_args()
    print(json.dumps(run(Config(**json.loads(args.config)), args.output, args.tag), default=float))


if __name__ == '__main__':
    main()
