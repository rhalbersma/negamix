# SPDX-License-Identifier: BSL-1.0
"""E2 (SL, frozen targets): optimizer comparison for fitting the PVB NNUE to DETACHED targets.

Teacher (external, SL only): a full-tree PDCFR+ average after 256 iterations; targets are its policy rows, the exact
conditional continuation values and the exact posterior at its own ranges, for every public state. Same loss code
as the RL loop (pvb_rl_loop.losses, outcome term absent). Representation/optimizer validation only, never RL."""
import json
import sys
from time import perf_counter

import numpy as np
import torch

from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import policy as normalize_rows
from pvb_rl_loop import LAMBDAS, NNUEModel, batch, losses, make_optimizer
from pvb_rl_search import PublicGame


def records(g):
    st = state_from(g.uniform(), 0.)
    advance(st, g.tree, SCHEDULES['pdcfr+'], 0, 256)
    p = normalize_rows(st[2], g.counts)
    b = g.bench
    tg = b.targets(p)
    reach = b.inputs(p) * g.type_mask
    tot = reach.sum(-1, keepdims=True)
    rng = np.divide(reach, tot, out=np.zeros_like(reach), where=tot > 0)
    out = []
    for o in range(g.N):
        seat = int(b.seat[o])
        pol = np.zeros((g.T, g.A))
        pm = np.zeros(g.T, dtype=bool)
        for k in range(g.T):
            gi = g.info_of.get((o, k))
            if gi is not None and tg.opponent_mass[o, seat, k] > 0:
                pol[k], pm[k] = p[gi], True
        out.append(dict(obs=o, ranges=rng[o], values=tg.conditional[o, :, :, 0],
                        vmask=tg.cfv_mask[o, :, :, 0] & (tg.opponent_mass[o] > 0), policy=pol, pmask=pm, seat=seat,
                        joint=tg.joint[o].reshape(g.T, g.T), bmask=bool(tg.reachable[o]), outcome=None))
    return out


def main(game, steps=1000):
    g = PublicGame(game)
    data = batch(records(g))
    rows = []
    for name, lrs in (('sgd', (0.1, 1.0)), ('momentum', (0.01, 0.1)), ('adam-b1-0', (1e-3, 1e-2)),
                      ('adam', (1e-3, 1e-2))):
        for lr in lrs:
            for seed in (0, 42):
                torch.manual_seed(seed)
                m = NNUEModel(g, seed)
                opt = make_optimizer(name, m.parameters(), lr)
                t0 = perf_counter()
                curve = []
                for s in range(1, steps + 1):
                    opt.zero_grad(set_to_none=True)
                    terms = losses(m, data)
                    sum(LAMBDAS[k] * v for k, v in terms.items()).backward()
                    opt.step()
                    if s in (10, 100, 300, 1000, steps):
                        curve.append(dict(step=s, **{k: float(v.detach()) for k, v in terms.items()}))
                row = dict(category='SL', game=game, optimizer=name, lr=lr, seed=seed, steps=steps,
                           forward_backward=steps, wall=perf_counter() - t0, curve=curve)
                rows.append(row)
                print(json.dumps({k: row[k] for k in ('optimizer', 'lr', 'seed', 'wall')} | curve[-1]), flush=True)
    json.dump(rows, open(f'../results/rl-reboot/e2/e2_{game}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
