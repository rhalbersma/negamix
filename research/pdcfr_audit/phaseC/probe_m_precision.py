# SPDX-License-Identifier: BSL-1.0
"""Isolate arithmetic-order sensitivity in the frozen always-M KP13 control."""
import json
import math

import numpy as np

import c3_engine
from four_quadrant_cfr import materialized
from safeguards import mono_lambda


def accurate_dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y, strict=True))


def accurately_summed_lambda(b, g):
    if accurate_dot(g, np.maximum(0., b+g)) >= 0.:
        return 1.
    exits = sorted({-b[i]/g[i] for i in range(len(g)) if g[i] < 0 and -b[i]/g[i] > 1.})
    bounds = [1., *exits, np.inf]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        active = b+(lo+1e-12)*g > 0
        if np.isinf(hi):
            active = (g > 0) | ((g == 0) & (b > 0))
        c0 = accurate_dot(g[active], b[active])
        c1 = accurate_dot(g[active], g[active])
        if c1 > 0:
            lam = -c0/c1
            if lo-1e-12 <= lam <= hi:
                return max(lam, lo)
        elif c0 >= 0:
            return lo
    return bounds[-2]


def main():
    game = materialized('kuhn13')
    out = {}
    for name, predictor in [('frozen', mono_lambda), ('accurately_summed', accurately_summed_lambda)]:
        c3_engine.mono_lambda = predictor
        optimizer = c3_engine.Optimizer(game, 'M')
        for _ in range(2000):
            optimizer.step()
        out[name] = dict(gap=optimizer.nashconv(), stats=optimizer.stats)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
