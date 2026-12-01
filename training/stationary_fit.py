"""Stationary fitting: Adam on frozen exact predictive DCFR+ states, one per exploitability decade.

SPDX-License-Identifier: BSL-1.0.

Separates three explanations for a failing recurrent gradient learner:
  A representational limits (no fit reaches the target even with long training),
  B ordinary optimisation failure (fits converge slowly or to poor accuracy),
  C recurrent instability (frozen targets fit well, but self-play with moving
  targets fails).

Targets: the exact tabular PDCFR+ trajectory from the seed's initial network
policy, at the first iteration whose realisation-average exploitability falls
below each decade (100 mBB ... 1 µBB, native units outside Leduc). For each
target, a fresh network (Codex initialisation) is fitted with full-batch
Adam on exactly the losses of the recurrent learner (policy scores at the
target's own range contexts, regret and average memories at the zero
context, value, CFV, belief). Recorded at log-spaced step counts: per-head
relative errors, regret-matched and deployed policy TV, and the exact
exploitability of the *exported* network (current policy by deployment,
average from the memory readout) against the target's own exploitability.
"""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from generic_neural_tree import policy as regret_matching
from selfplay_train import Config, Learner, norm, normalize
from selfplay_net import rollout

DECADES = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
MARKS = (0, 10, 30, 100, 300, 1000, 3000, 10000, 20000)


def targets(game, seed, horizon=65536):
    """Exact PDCFR+ states at the first crossing of each decade."""
    tab = Learner(Config(game=game, mode='tabular', seed=seed))
    out = {}
    while tab.t < horizon and len(out) < len(DECADES):
        tab.iterate()
        e = tab.chart.exploit(normalize(tab.chart, tab.x))
        for d in DECADES:
            if e <= d and d not in out:
                out[d] = dict(t=tab.t, exploit=e, current=tab.chart.exploit(tab.p),
                              state=(tab.p.copy(), tab.r.copy(), tab.x.copy()))
    return out


def fit(game, seed, width, lr, target, steps, leak=0.):
    learner = Learner(Config(game=game, mode='gradient', width=width, lr=lr, seed=seed, leak=leak))
    c = learner.chart
    p, r, x = target['state']
    t = target['t']
    learner.regret_scale = max(1., float(np.max(np.abs(r))))
    learner.average_mass = sum(((k - 1.)/k)**0 for k in range(1, 2))   # placeholder, set below
    # Average normaliser: the published discounted mass after t rounds (gamma of PDCFR+).
    g = learner.schedule.gamma
    mass = 0.
    for k in range(1, t + 1):
        mass = ((k - 1.)/k)**g*mass + 1.
    learner.average_mass = mass
    reach = c.reach(p)
    tg = c.targets(p, reach)
    d = learner.data(p, r, x, tg, c.ranges(reach))
    rows, done, clock = [], 0, 0.
    for mark in MARKS:
        tick = perf_counter()
        for _ in range(mark - done):
            learner.optimizer.zero_grad(set_to_none=True)
            loss, _ = learner.objective(d)
            loss.backward()
            learner.optimizer.step()
        clock += perf_counter() - tick
        done = mark
        with torch.no_grad():
            pn, rn, xn, out = learner.readout(d)
            cur = rollout(c, learner.net)[0]
            avg = rollout(c, learner.net, average=True)[0]
        rm_t, rm_n = regret_matching(r, c.game.counts), regret_matching(rn, c.game.counts)
        terms = {k: float(v) for k, v in learner.losses(d).items()}
        row = dict(steps=mark, seconds=clock, terms=terms,
                   regret_rel=norm(rn - r)/max(norm(r), 1e-300), average_rel=norm(xn - x)/max(norm(x), 1e-300),
                   policy_tv=float(.5*np.abs(cur - p).sum(1).mean()), policy_tv_max=float(.5*np.abs(cur - p).sum(1).max()),
                   regret_rm_tv=float(.5*np.abs(rm_n - rm_t).sum(1).mean()),
                   average_tv=float(.5*np.abs(avg - normalize(c, x)).sum(1).mean()),
                   value_rel=norm(out.value.numpy() - tg.value)/max(norm(tg.value), 1e-300),
                   cfv_rel=norm((out.cfv.numpy() - tg.cfv)[c.cfv_mask])/max(norm(tg.cfv[c.cfv_mask]), 1e-300),
                   exported_current=c.exploit(cur), exported_average=c.exploit(avg))
        learner.last = (d,)
        row.update({k: v for k, v in learner.activations().items()})
        if out.log_belief is not None:
            b = out.log_belief.exp().numpy()
            row['belief_tv'] = float(.5*np.abs(b - tg.joint)[tg.reachable].sum((1, 2)).mean())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['kuhn', 'leduc'])
    parser.add_argument('--widths', type=int, nargs='+', default=[64, 128, 256])
    parser.add_argument('--lrs', type=float, nargs='+', default=[1e-3, 1e-4])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--leaks', type=float, nargs='+', default=[0.])
    parser.add_argument('--decades', type=float, nargs='*')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for game in args.games:
        tg = targets(game, args.seed)
        name = '-'.join([f'stationary-{game}-s{args.seed}'] + [f'w{w}' for w in args.widths]
                        + [f'leak{l:g}' for l in args.leaks if l > 0.])
        with gzip.open(args.output/f'{name}.jsonl.gz', 'wt') as s:
            for decade, target in sorted(tg.items(), reverse=True):
                if args.decades and not any(abs(decade/d - 1) < 1e-9 for d in args.decades):
                    continue
                for width in args.widths:
                    for lr in args.lrs:
                        for leak in args.leaks:
                            rows = fit(game, args.seed, width, lr, target, MARKS[-1], leak)
                            s.write(json.dumps(dict(game=game, seed=args.seed, decade=decade, target_t=target['t'],
                                                    target_average=target['exploit'], target_current=target['current'],
                                                    width=width, lr=lr, leak=leak, rows=rows)) + '\n')
                            s.flush()
                            print(game, decade, width, lr, leak, 'exported avg %.2e (target %.2e)' % (rows[-1]['exported_average'],
                                  target['exploit']), flush=True)


if __name__ == '__main__':
    main()
