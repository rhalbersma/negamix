"""Belief generalisation on held-out range contexts at identical public histories.

SPDX-License-Identifier: BSL-1.0.

The exact joint private-state posterior at a public observation is a public
function of the two range vectors (Bayes with the chance prior), so it is
identifiable from the network's inputs; the strategic targets (policy, value,
CFV, memories) are not: off the trained trajectory they depend on a continuation
strategy that the inputs do not specify. Only the belief head is therefore
tested off-distribution.

For each final checkpoint, contexts are generated with an RNG disjoint from
training (seed 777):
  trajectory   the ranges of the network's own deployed policy (in distribution);
  mix-L        per-seat ranges (1-L) r_traj + L Dirichlet(1), L in {0.1, 0.5, 1};
  policy-tau   ranges induced by a full strategy: the deployed policy tempered
               to the power 1/tau and renormalised (tau in {0.25, 4});
  random-play  ranges induced by Dirichlet(1) random behavioural strategies.
Metrics per family, over observations with positive mass: mean and max TV
between predicted and exact joints, and the 'ignore ranges' baseline (TV
between the exact held-out joint and the exact trajectory joint), which a
network that disregarded its range inputs would score.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from selfplay_net import rollout
from selfplay_train import Config, Learner


def load(path):
    with gzip.open(path, 'rb') as s:
        blob = torch.load(s, weights_only=False)
    cfg = Config(**blob['cfg'])
    learner = Learner(cfg)
    learner.net.load_state_dict(blob['net'])
    return learner


def contexts(chart, p, rng, samples=8):
    T = chart.types
    base_reach = chart.reach(p)
    base = chart.ranges(base_reach).reshape(-1, 2, T)
    fam = {'trajectory': [base_reach]}
    for lam in (.1, .5, 1.):
        fam[f'mix-{lam:g}'] = [(1 - lam)*base + lam*rng.dirichlet(np.ones(T), size=base.shape[:2]) for _ in range(samples)]
    legal = chart.legal[chart.row_obs]
    for tau in (.25, 4.):
        q = np.where(legal > 0, np.maximum(p, 1e-300)**(1/tau), 0.)
        q /= q.sum(1, keepdims=True)
        fam[f'policy-{tau:g}'] = [chart.reach(q)]
    rand = []
    for _ in range(samples):
        q = rng.dirichlet(np.ones(legal.shape[1]), size=len(legal))*legal
        rand.append(chart.reach(q/q.sum(1, keepdims=True)))
    fam['random-play'] = rand
    return fam, chart.posterior(base_reach)[0]


@torch.no_grad()
def evaluate(learner, seed=777):
    c, net = learner.chart, learner.net
    p = rollout(c, net)[0]
    rng = np.random.default_rng(seed)
    fam, traj_joint = contexts(c, p, rng)
    out = {}
    for name, reaches in fam.items():
        tv, tv_max, ignore = [], [], []
        for reach in reaches:
            joint, total = c.posterior(reach)
            ranges = c.ranges(reach)
            pred = net(torch.as_tensor(ranges)).log_belief.exp().numpy()
            ok = total > 0.
            d = .5*np.abs(pred - joint).sum((1, 2))[ok]
            tv.append(d.mean())
            tv_max.append(d.max())
            ignore.append((.5*np.abs(traj_joint - joint).sum((1, 2))[ok]).mean())
        out[name] = dict(tv=float(np.mean(tv)), tv_max=float(np.max(tv_max)), ignore_ranges=float(np.mean(ignore)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.checkpoints:
        learner = load(path)
        if learner.net.belief is None:
            continue
        cfg = learner.cfg
        res = evaluate(learner)
        rows.append(dict(checkpoint=path.name, game=cfg.game, variant=cfg.variant, bayes=cfg.bayes, augment=cfg.augment,
                         width=cfg.width, seed=cfg.seed, families=res))
        print(path.name, ' '.join(f"{k} {v['tv']:.1e}/{v['ignore_ranges']:.1e}" for k, v in res.items()), flush=True)
    args.output.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
