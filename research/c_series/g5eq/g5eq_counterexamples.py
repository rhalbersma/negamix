# SPDX-License-Identifier: BSL-1.0
"""Minimal counterexamples for docs/g5-eq.md Part A (exact enumeration; no solver).

Continuation game: seat p has two private types J1, J2 (own ranges r1, r2 >= 0, the PBS). Each type has one
decision with two payoff-identical actions (so p's best response is trivial). The rival does not observe the type
and picks L or R (mixed y = P(L)). Typed counterfactual value of J_k against y: B_k(y).
CE1: B1 = y, B2 = 1 - y.  CE2: B1 = y, B2 = 1/2.
Value V(r) = min_y sum_k r_k B_k(y); equilibrium set Y*(r) = argmin; typed-value set T(r) = {B(y) : y in Y*(r)}."""
import numpy as np

def analyse(B, r, grid=np.linspace(0, 1, 100001)):
    vals = np.array([r[0] * B[0](y) + r[1] * B[1](y) for y in grid]); v = vals.min()
    ystar = grid[np.abs(vals - v) <= 1e-12]
    T = [(B[0](y), B[1](y)) for y in (ystar.min(), ystar.max())]
    return v, (ystar.min(), ystar.max()), T

CE1 = (lambda y: y, lambda y: 1 - y); CE2 = (lambda y: y, lambda y: .5)
for name, B, rs in (('CE1', CE1, [(1, 1), (.999, 1.001), (1.001, .999), (0, 1), (1, 0)]),
                    ('CE2', CE2, [(0, 1), (1e-6, 1), (1, 1)])):
    for r in rs:
        v, (y0, y1), T = analyse(B, r)
        print(f'{name} r = {r}: V = {v:.6f}; Y* = [{y0:.4f}, {y1:.4f}]; typed values at the ends of Y*: {T[0]} .. {T[1]}')
