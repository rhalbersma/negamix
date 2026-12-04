"""Isolated reference for #139 Theorem S1-RS: memory-efficient deployment by re-solving.
SPDX-License-Identifier: BSL-1.0.

Setting (docs/g5r-consolidation.md §A.3-A.5 on #139):
* trunk = subgame decision nodes above a depth cut; boundary = leaf public nodes;
* **simultaneous** trunk updates (Gamma_t = 0 needs simultaneous, on-policy leaves), weights w_t, weighted regret
  matching on L_I = sum_t w_t r_t (any trunk recurrence is admissible for the certificate, which is measured);
* exact leaf LP equilibria with counterfactual best-response completion (#137) as continuation c^t; learning leaf
  values l^t = completed on-policy values = oracle BR values (Lemma R1).
Certificate (measured): sum_s sum_h r_s[h] sum_{I of type h in trunk_s} [max_a L_I(a)]^+ / W_T.

Deployments compared (independent BR evaluation over the full subtree):
  (a) explicit realization-weighted accumulation of the complete profiles (trunk x_t + c^t);
  (c) naive: average trunk + fresh completed LP equilibrium at the average-trunk leaf ranges;
  (b) S1-RS: average trunk + per leaf, per seat p, a continuation of p (entry reach = p's average trunk reach)
      with rival counterfactual BR value <= Vbar_J = sum_t w_t l^t_J / W_T at every rival boundary type J
      (an LP; minimal uniform slack eps_R is reported).
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from lseries_closure import complete, lp_data, nashconv
from lseries_kernel import ExactLeafOracle, Subgame, reaches, traverse

FLOOR = 1e-80


def normalized(x):
    s = x.sum()
    return x / s if s > 0 else np.full(len(x), 1. / len(x))


class S1Run:
    def __init__(self, tree, node, horizon, ranges, T, weight='linear', floor=False, zero=0., oracle=None):
        self.tree, self.node, self.ranges = tree, node, np.asarray(ranges, float)
        self.sub, self.full = Subgame(tree, node, horizon), Subgame(tree, node)
        self.oracle = oracle or ExactLeafOracle(tree)
        H = tree.hands
        self.L = {n: np.zeros((H, len(tree.children[n]))) for n in self.sub.decisions}
        self.xbar = {n: np.zeros_like(v) for n, v in self.L.items()}      # trunk realization numerators
        self.acc = {}                                                     # (a): all continuation numerators
        self.Vbar = {leaf: np.zeros((2, H)) for leaf in self.sub.leaves}
        self.W = 0.
        self.floor, self.zero = floor, zero
        self.max_lemma_r1 = 0.
        for t in range(1, T + 1):
            self.step(t, float(t) if weight == 'linear' else 1.)

    def policy(self):
        out = {}
        for n, L in self.L.items():
            p = np.maximum(L, FLOOR if self.floor else 0.)
            m = p.sum(1, keepdims=True)
            out[n] = np.where(m > 0, p / np.where(m > 0, m, 1.), 1. / p.shape[1])
        return out

    def step(self, t, w):
        tree, sub = self.tree, self.sub
        sigma = self.policy()
        R = reaches(sub, self.ranges, sigma)
        leaves, cont = {}, {}
        for leaf in sub.leaves:
            r0, r1 = R[leaf]
            v0, v1, _ = self.oracle(leaf, r0, r1)
            leaves[leaf] = (v0, v1)
            lsub, eq, _, _ = self.oracle.solve(leaf, normalized(r0), normalized(r1))
            c = eq
            for s in (0, 1):
                c, _ = complete(lsub, np.stack([r0, r1]), c, s, self.zero)
            # Lemma R1 check: completed on-policy values equal the oracle's BR values
            Rl = reaches(lsub, np.stack([r0, r1]), c)
            for s in (0, 1):
                self.max_lemma_r1 = max(self.max_lemma_r1,
                                        float(np.abs(traverse(lsub, Rl, c, s)[0][leaf] - leaves[leaf][s]).max()))
            cont.update(c)
            self.Vbar[leaf] += w * np.stack(leaves[leaf])
        for s in (0, 1):
            _, q = traverse(sub, R, sigma, s, {l: leaves[l][s] for l in sub.leaves})
            for n, qq in q.items():
                self.L[n] += w * (qq - (sigma[n] * qq).sum(1, keepdims=True))
        complete_profile = {**sigma, **cont}
        Rf = reaches(self.full, self.ranges, complete_profile)
        for n, p in complete_profile.items():
            x = w * Rf[n][tree.actor[n]][:, None] * p
            self.acc[n] = self.acc.get(n, 0.) + x
            if n in self.xbar:
                self.xbar[n] += x
        self.W += w

    # ---------------------------------------------------------------- certificate and deployments

    def certificate(self):
        tree = self.tree
        total = 0.
        for n, L in self.L.items():
            s = tree.actor[n]
            total += float((self.ranges[s] * np.maximum(0., L.max(1))).sum())
        return total / self.W

    @staticmethod
    def behaviour(num):
        out = {}
        for n, x in num.items():
            m = x.sum(1, keepdims=True)
            out[n] = np.where(m > 0, x / np.where(m > 0, m, 1.), 1. / x.shape[1])
        return out

    def deploy_explicit(self):
        return self.behaviour(self.acc)

    def trunk_average(self):
        return self.behaviour(self.xbar)

    def deploy_naive(self):
        trunk = self.trunk_average()
        R = reaches(self.sub, self.ranges, trunk)
        out = dict(trunk)
        for leaf in self.sub.leaves:
            r0, r1 = R[leaf]
            lsub, eq, _, _ = self.oracle.solve(leaf, normalized(r0), normalized(r1))
            c = eq
            for s in (0, 1):
                c, _ = complete(lsub, np.stack([r0, r1]), c, s, self.zero)
            out.update(c)
        return out

    def gadget(self, leaf, p, entry):
        """S1-RS re-solve for seat p at ``leaf``: continuation x of p (realization, type blocks scaled by entry
        reach) with rival cf BR value <= Vbar at every rival type; minimizes the uniform slack eps."""
        tree, oracle = self.tree, self.oracle
        H = tree.hands
        A, cons, n = lp_data(oracle, leaf, np.ones(H), np.ones(H))     # P0-utility, chance included
        o = 1 - p
        M = (-A.T if p == 0 else A).tocsr()          # rival (o) utility: rows o-sequences, cols p-sequences
        (E, _, eh), (F, _, fh) = cons[p], cons[o]
        np_, no = n[p], n[o]
        rhs = np.zeros(E.shape[0])
        rhs[eh] = entry
        # variables: x (np_), z (rows of F), eps
        nz = F.shape[0]
        A_ub = hstack([M, -F.T, coo_matrix((no, 1))]).tocsr()            # M x - F^T z <= 0
        b_ub = np.zeros(no)
        sel = np.zeros((H, nz))
        sel[np.arange(H), fh] = 1.                                       # z at each rival type's root row
        A_ub = vstack([A_ub, hstack([coo_matrix((H, np_)), coo_matrix(sel), coo_matrix(-np.ones((H, 1)))])]).tocsr()
        b_ub = np.r_[b_ub, self.Vbar[leaf][o] / self.W]
        A_eq = hstack([E, coo_matrix((E.shape[0], nz + 1))]).tocsr()
        c = np.r_[np.zeros(np_ + nz), 1.]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=rhs,
                      bounds=[(0, None)] * np_ + [(None, None)] * nz + [(0, None)], method='highs')
        if res.status != 0:
            raise RuntimeError(res.message)
        x = res.x[:np_]
        sub, seqs, infosets, terms, last = oracle.structure(leaf)
        per = len(seqs[p])
        prof = {}
        for m in infosets[p]:
            k = len(tree.children[m])
            sig = np.empty((H, k))
            for h in range(H):
                parent = x[h * per + seqs[p][last[m][p]]]
                xs = np.array([max(0., x[h * per + seqs[p][(m, a)]]) for a in range(k)])
                sig[h] = xs / xs.sum() if parent > 1e-300 and xs.sum() > 0 else 1. / k
            prof[m] = sig
        return prof, float(res.x[-1])

    def deploy_s1rs(self):
        trunk = self.trunk_average()
        R = reaches(self.sub, self.ranges, trunk)
        out = dict(trunk)
        eps = 0.
        for leaf in self.sub.leaves:
            for p in (0, 1):
                # entry reach of p at the leaf under its average trunk = average realization (linearity)
                prof, e = self.gadget(leaf, p, R[leaf][p])
                eps = max(eps, e)
                out.update(prof)
        return out, eps

    def nashconv(self, profile):
        return nashconv(self.full, self.ranges, profile)

    def memory(self):
        trunk = sum(v.size for v in self.xbar.values())
        full = sum(v.size for v in self.acc.values())
        boundary = 2 * self.tree.hands * len(self.sub.leaves)
        return dict(explicit_floats=full, s1rs_floats=trunk + boundary)
