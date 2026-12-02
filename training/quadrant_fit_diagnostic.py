"""Frozen-target fitting diagnostic for the four-quadrant neural recipe. BSL-1.0.

Separates target-fitting accuracy from strategic convergence. A trained closed-loop checkpoint supplies a
network and its exact realisation-average target, frozen. The same deployed-network fit as
`closed_loop_cfr.ClosedLoop.fit` (sparse mode: full-network phase, then token-embedding-only phase with a
fresh cosine schedule) is repeated under controlled variants:

  fresh-128 x N     the established recipe repeated on an unchanged target (fresh Adam each fit)
  fresh-512         one fit with the larger budget used by the 512-step control
  persistent-128    the same 128-step schedule, but Adam moments persist across fits
  fresh-128-lr/10   fresh Adam with a tenth of the learning rate

Measured after every fit: mean and max row TV to the target and the exact exploitability of the network's
policy; and the 'restart kick', the TV after the first k steps of a fresh fit from an already fitted net.
"""

from argparse import ArgumentParser
import copy
import gzip
import json
from math import cos, pi
from pathlib import Path

import numpy as np
import torch

from belief_bootstrap_net import policy_targets
from closed_loop_cfr import ClosedLoop, Experiment, distance
from generic_neural_tree import policy


class Fitter:
    def __init__(self, run, net, target, steps, lr_scale=1., persistent=False):
        self.run, self.net, self.steps = run, net, steps
        game = run.game
        self.scores = torch.from_numpy(policy_targets(game, target)[run.rows])
        self.target = target
        self.lr = 1e-3*(1. + run.rounds/16.)**-.5*lr_scale
        self.persistent = persistent
        self.full = torch.optim.Adam(net.parameters(), lr=self.lr) if persistent else None
        self.sparse = torch.optim.Adam([net.transform.weight], lr=.3*self.lr) if persistent else None

    def fit(self, stop=None):
        run, net, steps = self.run, self.net, self.steps
        joint = steps // 2
        adam = self.full if self.persistent else torch.optim.Adam(net.parameters(), lr=self.lr)
        for k in range(steps if stop is None else stop):
            if k == joint:
                net.requires_grad_(False)
                net.transform.weight.requires_grad_(True)
                adam = self.sparse if self.persistent else torch.optim.Adam([net.transform.weight], lr=.3*self.lr)
            if k < joint:
                scale, phase = self.lr, k/max(1, joint - 1)
            else:
                scale, phase = .3*self.lr, (k - joint)/max(1, steps - joint - 1)
            adam.param_groups[0]['lr'] = scale*.5*(1 + cos(pi*phase))
            adam.zero_grad(set_to_none=True)
            out = net(run.game.features)
            error = (out.policy[run.rows] - self.scores)[run.legal]
            error.square().mean().backward()
            if k >= joint:
                net.transform.weight.grad.mul_(run.token_mask)
            adam.step()
        net.requires_grad_(True)

    def measure(self):
        p = self.run.read(self.net)
        mean, peak = distance(p, self.target)
        return dict(tv_mean=mean, tv_max=peak, exploit=self.run.backend.exploit(p))


def diagnose(root, section, name, repeats):
    game, seed = name.split('-')[0], int(name.split('-')[1])
    run = ClosedLoop(Experiment(game, seed, 'sparse', 128), None)
    run.restore(root/section/name/'checkpoint.pt.gz')
    target = policy(run.state[2], run.game.game.counts)
    base = run.average_net
    out = dict(game=game, seed=seed, rounds=run.rounds, target_exploit=run.backend.exploit(target))
    start = Fitter(run, base, target, 128).measure()
    out['start'] = start
    variants = dict(fresh128=(128, 1., False), fresh512=(512, 1., False), persistent128=(128, 1., True),
                    fresh128_lr10=(128, .1, False))
    for label, (steps, scale, persistent) in variants.items():
        net = copy.deepcopy(base)
        f = Fitter(run, net, target, steps, scale, persistent)
        rows = []
        for _ in range(1 if label == 'fresh512' else repeats):
            f.fit()
            rows.append(f.measure())
        out[label] = rows
    # restart kick: from a net fitted by a 512-step fit, apply k steps of a fresh 128-step fit
    fitted = copy.deepcopy(base)
    Fitter(run, fitted, target, 512).fit()
    kick = {}
    for k in (0, 1, 4, 16, 64, 128):
        net = copy.deepcopy(fitted)
        f = Fitter(run, net, target, 128)
        if k:
            f.fit(stop=k)
        kick[str(k)] = f.measure()
    out['kick_from_fitted'] = kick
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--section', default='q3')
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    for name in args.names:
        res = diagnose(args.root, args.section, name, args.repeats)
        results.append(res)
        args.output.write_text(json.dumps(results, indent=1))
        f = lambda r: 'tv %.1e/%.1e e %.1e' % (r['tv_mean'], r['tv_max'], r['exploit'])
        print(name, 'target %.1e' % res['target_exploit'], '| start', f(res['start']), flush=True)
        for label in ('fresh128', 'fresh512', 'persistent128', 'fresh128_lr10'):
            print('   %-15s' % label, ' -> '.join(f(r) for r in res[label][:1] + res[label][-1:]), flush=True)
        print('   kick', ' '.join('%s:%.1e' % (k, v['tv_max']) for k, v in res['kick_from_fitted'].items()), flush=True)


if __name__ == '__main__':
    main()
