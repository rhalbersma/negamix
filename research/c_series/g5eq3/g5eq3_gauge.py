# SPDX-License-Identifier: BSL-1.0
"""Exact fixture for docs/g5-eq2-addendum.md (EQ2''): trunk counterfactual regrets computed recursively from frontier
values q are invariant under the gauge q -> q + sum_I lambda_I (e_par(I) - sum_a e_(Ia)), and the directional derivative
of f(rho) = <rho, q> along a behavioural perturbation delta at I equals rho_par(I) <delta, r_I>. LP3 preflop trunk
(multi-level), both seats, random trunk behaviour and random frontier values."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g5'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from c5_efg import Leduc
from c5_warm import efg
from g5_selective_schedules import design

G = efg(Leduc()); S, _, _ = design('LP3', G); rng = np.random.default_rng(0)
def regrets(p, beh, q, trunk):
    """Bottom-up over p's trunk: Q_I(a) = q_(Ia) + sum of V of trunk child infosets; V_I = <pi_I, Q_I>."""
    V = {}; R = {}
    for i in sorted(trunk, reverse=True):
        s = G.iset[p][i]['seqs']
        Q = np.array([q[sq] + sum(V[j] for j in G.children[p][sq] if j in trunk) for sq in s])
        V[i] = float(beh[i] @ Q); R[i] = Q - V[i]
    return R, q[0] + sum(V[j] for j in G.children[p][0] if j in trunk)
for p in (0, 1):
    trunk = set(S[p]); beh = {i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk}
    full = {**beh, **{i: np.full(len(G.iset[p][i]['seqs']), 1. / len(G.iset[p][i]['seqs'])) for i in range(len(G.iset[p])) if i not in trunk}}
    rho = G.realization(p, full); q = rng.standard_normal(G.n[p])
    R0, root0 = regrets(p, beh, q, trunk)
    lam = {i: rng.standard_normal() for i in trunk}; q2 = q.copy()
    for i, l in lam.items():
        q2[G.iset[p][i]['parent']] += l; q2[G.iset[p][i]['seqs']] -= l
    R1, root1 = regrets(p, beh, q2, trunk)
    gauge_err = max(float(np.abs(R0[i] - R1[i]).max()) for i in trunk)
    # derivative check: f(rho) = <rho_T, q_T> over trunk sequences; behavioural perturbation at each I
    Tseq = [0] + [sq for i in trunk for sq in G.iset[p][i]['seqs']]
    f = lambda b: float(G.realization(p, {**full, **b})[Tseq] @ q[Tseq])
    der_err = 0.
    for i in trunk:
        k = len(G.iset[p][i]['seqs']); d = rng.standard_normal(k); d -= d.mean(); h = 1e-6
        num = (f({i: beh[i] + h * d}) - f({i: beh[i] - h * d})) / (2 * h)
        der_err = max(der_err, abs(num - rho[G.iset[p][i]['parent']] * float(d @ R0[i])))
    print(f'LP3 seat {p}: {len(trunk)} trunk infosets; max |regret(q) - regret(q + gauge)| = {gauge_err:.1e};'
          f' root value change {abs(root1 - root0):.1e} (invariant: <rho, n> = 0 on the polytope); max information-set level shift {max(abs(lam[i]) for i in trunk):.2f}; max |d f/d delta - rho_par <delta, r_I>| = {der_err:.1e}')
