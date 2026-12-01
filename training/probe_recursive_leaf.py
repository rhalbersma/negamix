"""Measure nonunique deviation messages and their support limits. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from four_quadrant_cfr import initial
from recursive_depth import Boundary, PokerAdapter
from run_recursive_depth import problem


def small_game():
    # A has zero utility, while absent B and C favor opposite villain actions.
    a = np.array([[0., 0.], [-1., 1.], [1., -1.]])
    results = []
    for eps in (0., 1e-2, 1e-4, 1e-6):
        for kind in (1, 2):
            r = np.eye(3)[0]*(1.-eps) + np.eye(3)[kind]*eps
            payoff = r@a
            optimum = linprog(payoff, A_eq=[[1., 1.]], b_eq=[1.], method='highs')
            if not optimum.success:
                raise RuntimeError(optimum.message)
            results.append(dict(epsilon=eps, type=kind, value=float(optimum.fun),
                                conditional_values=(a@optimum.x).tolist(), villain=optimum.x.tolist()))
    capped = linprog([0., 0., 1.], A_ub=np.c_[a[1:], -np.ones(2)], b_ub=[0., 0.],
                     A_eq=[[1., 1., 0.]], b_eq=[1.], method='highs')
    return dict(limits=results, zero_reach_deviation_interval=[-1., 1.],
                capped_villain=capped.x[:2].tolist(), capped_slack=float(capped.fun))


def real_boundaries():
    game = PokerAdapter('leduc')
    depth = problem(game, 'round')
    uniform = initial(game.counts, game.width)[0]
    boundary = Boundary(depth, 'equilibrium', uniform)
    records, widest = [], None
    for key, model in boundary.models.items():
        for seat in (0, 1):
            for supported in range(model.type_sizes[seat]):
                reach = np.ones((len(model.roots), 2))
                reach[:, seat] = model.entry[:, seat] == supported
                lower = model.solve(reach, -1)
                upper = model.solve(reach, 1)
                capped = model.solve(reach, blueprint=uniform)
                mass = lower.mass[seat]
                p, q = (np.divide(m.deviation[seat], mass, out=np.zeros_like(mass), where=mass > 0)
                        for m in (lower, upper))
                absent = (np.arange(len(mass)) != supported) & (mass > 0.)
                span = np.max(np.abs(p[absent]-q[absent]), initial=0.)
                gap = max(max(m.bounds)-min(m.bounds) for m in (lower, upper, capped))
                records.append(dict(public=key, seat=seat, supported=supported, span=float(span),
                                    value=lower.value, capped_excess=capped.cap_slack,
                                    saddle_gap=float(gap), selection_low=p.tolist(), selection_high=q.tolist()))
                if widest is None or span > widest[0]:
                    widest = span, key, seat, supported, reach, int(np.argmax(np.where(absent, np.abs(p-q), -1.)))
    _, key, seat, supported, reach, marginal = widest
    model = boundary.models[key]
    approach = []
    for eps in (0., 1e-2, 1e-4, 1e-6, 1e-8):
        tuned = reach.copy()
        tuned[model.entry[:, seat] == marginal, seat] = eps
        leaf = model.solve(tuned)
        approach.append(dict(epsilon=eps, value=leaf.value,
                             deviation=leaf.deviation[seat][marginal]/leaf.mass[seat][marginal]))
    return dict(entries=records, widest_path=dict(public=key, seat=seat, supported=supported,
                                                 marginal=marginal, path=approach))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(dict(minimal=small_game(), leduc=real_boundaries()), indent=2)+'\n')


if __name__ == '__main__':
    main()
