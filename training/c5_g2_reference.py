# SPDX-License-Identifier: BSL-1.0
"""The C5 spec's reference script for fixture G2, kept verbatim as a read-only cross-check oracle.

Provenance: PR #95, branch research/c-series at d6465c6, research/c_series/c5/c5_cross.py (BSL-1.0, same repository),
copied unchanged below the separator (its own docstring follows). It is never imported by c5_cross.py; the tests run
its `run` and its `G2.solve`, `G2.nashconv` to cross-check the native implementation."""

# ---- verbatim copy of research/c_series/c5/c5_cross.py at d6465c6 ----
"""Follow-up 1: cross accumulation versus own-solve and shared-solve accumulation (exact fixture).

Game G2 (both seats act in trunk and continuation):
  chance: P1 type X in {0,1}, P2 type Y in {0,1}, prior c(X,Y) (non-uniform, fixed seed)
  trunk:  P1 acts a1 in {0,1} (sees X); P2 acts a2 in {0,1} (sees Y, a1)
  boundary public state b = (a1, a2)  (4 states)
  continuation: P1 acts c1 (sees X, b); P2 acts c2 (sees Y, b, c1); payoff u[X,Y,a1,a2,c1,c2] to P1
Nested solve at b with entry ranges x0(X) = p0(a1|X), x1(Y) = p1(a2|Y,a1): exact continuation equilibrium
by two LPs (HiGHS, deterministic vertex selection, so zero-range types get a selection).
Boundary values passed up: typed best responses in counterfactual units (S1 contract):
  B0(X) = max_c1 sum_Y c(X,Y) x1(Y) sum_c2 z(c2|Y,c1) u,   B1(Y) = sum_c1 max_c2 sum_X c(X,Y) x0(X) y(c1|X) (-u)
Trunk: alternating PDCFR+ (alpha 2.3, gamma 5), seat 0 then seat 1.

Accumulation modes (continuation numerators weighted by w and own entry reach; trunk numerators by w):
  own          two solves per round (A_t at (x0^t,x1^t) for seat 0, B_t at (x0^{t+1},x1^t) for seat 1);
               seat i accumulates its own part of its own solve (S2 semantics)
  cross        two solves; seat 1 accumulates z from A_t (paired with p1^t, weight w_t);
               seat 0 accumulates at round t the y from B_{t-1} (paired with p0^t, weight w_t); round 1: y from A_1
  shared       one solve A_t per round; seat 1's values are typed BRs against y from A_t re-evaluated at x0^{t+1};
               each seat accumulates its own part of A_t
  shared-cross one solve A_t; seat 1's values as in shared; seat 0 accumulates at round t the y from A_{t-1}
               (round 1: A_1); seat 1 accumulates z from A_t
Diagnostic (exact, every round): Delta_i^t = max over seat-i trunk plans of
  sum_b [B_i(b, type; rival continuation actually accumulated for the profile seat i faced) - value used]_+.
Bound checked (exact, no slack constant): W NC(deployed) <= R0 + sum_t w_t on0_t + D0
   + R1' + sum_{t<T} w_{t+1} on1_t + D1 + U w_1, where seat 1's round-t quantities carry the weight w_{t+1}
   of the seat-0 profile (p0^{t+1} ⊕ y) they faced, and the round-1 seat-0 profile is bounded by U w_1.
(R_i: weighted external trunk regret with the values used; on_i: on-policy trunk value with those values).
"""
import itertools, sys
import numpy as np
from scipy.optimize import linprog

ALPHA, GAMMA = 2.3, 5
def disc(p): return 0. if p <= 0 else p**ALPHA / (p**ALPHA + 1.)
B_STATES = [(a1, a2) for a1 in (0, 1) for a2 in (0, 1)]

class G2:
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        self.c = rng.dirichlet(np.ones(4)).reshape(2, 2)               # c[X, Y]
        self.u = np.round(rng.uniform(-2, 2, (2, 2, 2, 2, 2, 2)), 2)   # u[X,Y,a1,a2,c1,c2]
        self.U = float(np.abs(self.u).max())

    # ---- continuation at boundary b -------------------------------------------------------------
    def solve(self, b, x0, x1):
        """Exact equilibrium (y[X,c1], z[Y,c1,c2]) of the continuation with chance c x0 x1."""
        a1, a2 = b; u = self.u[:, :, a1, a2]
        w = self.c * np.outer(x0, x1)                                   # w[X,Y]
        # P1 LP: max sum_{Y,c1} t_{Y,c1}  s.t. t_{Y,c1} <= sum_X w[X,Y] y[X,c1] u[X,Y,c1,c2]  for c2
        # vars: y[X,c1] (4), t[Y,c1] (4)
        nv = 8; c = np.r_[np.zeros(4), -np.ones(4)]
        A, bb = [], []
        for Y in (0, 1):
            for c1 in (0, 1):
                for c2 in (0, 1):
                    row = np.zeros(nv); row[4 + 2 * Y + c1] = 1.
                    for X in (0, 1): row[2 * X + c1] -= w[X, Y] * u[X, Y, c1, c2]
                    A.append(row); bb.append(0.)
        Aeq = np.zeros((2, nv)); Aeq[0, 0:2] = 1; Aeq[1, 2:4] = 1
        r = linprog(c, A_ub=A, b_ub=bb, A_eq=Aeq, b_eq=[1, 1], bounds=[(0, None)] * 4 + [(None, None)] * 4, method='highs')
        y = r.x[:4].reshape(2, 2)
        # P2 LP: min sum_X s_X  s.t. s_X >= sum_Y w[X,Y] sum_c2 z[Y,c1,c2] u   for c1; vars z[Y,c1,c2] (8), s[X] (2)
        nv = 10; c = np.r_[np.zeros(8), np.ones(2)]
        A, bb = [], []
        for X in (0, 1):
            for c1 in (0, 1):
                row = np.zeros(nv); row[8 + X] = -1.
                for Y in (0, 1):
                    for c2 in (0, 1): row[4 * Y + 2 * c1 + c2] += w[X, Y] * u[X, Y, c1, c2]
                A.append(row); bb.append(0.)
        Aeq = np.zeros((4, nv))
        for Y in (0, 1):
            for c1 in (0, 1): Aeq[2 * Y + c1, 4 * Y + 2 * c1: 4 * Y + 2 * c1 + 2] = 1
        r = linprog(c, A_ub=A, b_ub=bb, A_eq=Aeq, b_eq=[1] * 4, bounds=[(0, None)] * 8 + [(None, None)] * 2, method='highs')
        z = r.x[:8].reshape(2, 2, 2)
        return np.clip(y, 0, 1), np.clip(z, 0, 1)

    def B0(self, b, x1, z):
        a1, a2 = b; u = self.u[:, :, a1, a2]
        return np.array([max(sum(self.c[X, Y] * x1[Y] * (z[Y, c1] @ u[X, Y, c1]) for Y in (0, 1)) for c1 in (0, 1)) for X in (0, 1)])

    def B1(self, b, x0, y):
        a1, a2 = b; u = self.u[:, :, a1, a2]
        return np.array([sum(max(sum(self.c[X, Y] * x0[X] * y[X, c1] * -u[X, Y, c1, c2] for X in (0, 1)) for c2 in (0, 1))
                             for c1 in (0, 1)) for Y in (0, 1)])

    # ---- exact NashConv of a complete deployed profile ----------------------------------------------
    def nashconv(self, p0, p1, Y_, Z_):
        """p0[X,a1], p1[Y,a1,a2], Y_[b][X,c1], Z_[b][Y,c1,c2] behavioural."""
        # P1 best response
        br1 = 0.
        for X in (0, 1):
            best = -np.inf
            for a1 in (0, 1):
                v = 0.
                for a2 in (0, 1):
                    b = (a1, a2); u = self.u[X, :, a1, a2]
                    v += max(sum(self.c[X, Y] * p1[Y, a1, a2] * (Z_[b][Y, c1] @ u[Y, c1]) for Y in (0, 1)) for c1 in (0, 1))
                best = max(best, v)
            br1 += best
        # P2 best response
        br2 = 0.
        for Y in (0, 1):
            for a1 in (0, 1):
                best = -np.inf
                for a2 in (0, 1):
                    b = (a1, a2); v = 0.
                    for c1 in (0, 1):
                        v += max(sum(self.c[X, Y] * p0[X, a1] * Y_[b][X, c1] * -self.u[X, Y, a1, a2, c1, c2] for X in (0, 1)) for c2 in (0, 1))
                    best = max(best, v)
                br2 += best
        return br1 + br2

def run(g, T, mode):
    p0 = np.full((2, 2), .5); p1 = np.full((2, 2, 2), .5)
    R0 = np.zeros((2, 2)); R1 = np.zeros((2, 2, 2))
    L0 = np.zeros((2, 2)); L1 = np.zeros((2, 2, 2))            # sum w g (trunk), for external regret
    N0 = np.zeros((2, 2)); N1 = np.zeros((2, 2, 2))            # trunk average numerators
    NY = {b: np.zeros((2, 2)) for b in B_STATES}; NZ = {b: np.zeros((2, 2, 2)) for b in B_STATES}
    on = 0.; dsum = 0.; w1 = 1.; solves = 0
    prevA = prevB = None
    vA = []; vB = []
    hist = []
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; dp, dc = disc(t - 1), disc(t)
        x0 = {b: p0[:, b[0]] for b in B_STATES}; x1 = {b: p1[:, b[0], b[1]] for b in B_STATES}
        A = {b: g.solve(b, x0[b], x1[b]) for b in B_STATES}; solves += 4
        vA.append(sum(float(x0[b] @ g.B0(b, x1[b], A[b][1])) for b in B_STATES))
        # ---- seat 0 update (values vs z of A_t) ----
        v0 = {b: g.B0(b, x1[b], A[b][1]) for b in B_STATES}
        Q0 = np.array([[sum(v0[(a1, a2)][X] for a2 in (0, 1)) for a1 in (0, 1)] for X in (0, 1)])
        g0 = Q0 - (p0 * Q0).sum(1, keepdims=True)
        on += w * float((p0 * Q0).sum()); L0 += w * g0
        N0 += w * p0
        # seat 0 continuation accumulated this round (paired with p0^t)
        y_acc = {'own': A, 'shared': A, 'cross': (prevB if prevB is not None else A),
                 'shared-cross': (prevA if prevA is not None else A)}[mode]
        for b in B_STATES:
            NY[b] += w * x0[b][:, None] * y_acc[b][0]
        # seat-1 diagnostic for the PREVIOUS round: seat 1 faced (p0^t ⊕ y_acc); its values were vs y_used_prev
        if t > 1:   # seat 1's round t-1 update faced (p0^t ⊕ y_acc^t), accumulated with weight w_t
            d1 = 0.
            for Y in (0, 1):
                for a1 in (0, 1):
                    d1 += max(max(0., float(g.B1((a1, a2), x0[(a1, a2)], y_acc[(a1, a2)][0])[Y] - v1_prev[(a1, a2)][Y]))
                              for a2 in (0, 1))
            dsum += w * d1
        b0 = dp * R0; R0 = np.maximum(0, b0 + g0); Zp = np.maximum(0, dc * R0 + g0)
        p0n = np.where(Zp.sum(1, keepdims=True) > 0, Zp / np.maximum(Zp.sum(1, keepdims=True), 1e-300), .5)
        # ---- seat 1 update ----
        x0n = {b: p0n[:, b[0]] for b in B_STATES}
        if mode in ('own', 'cross'):
            Bs = {b: g.solve(b, x0n[b], x1[b]) for b in B_STATES}; solves += 4
            vB.append(sum(float(x0n[b] @ g.B0(b, x1[b], Bs[b][1])) for b in B_STATES))
            y_for_1 = {b: Bs[b][0] for b in B_STATES}
        else:
            Bs = None; y_for_1 = {b: A[b][0] for b in B_STATES}
        v1 = {b: g.B1(b, x0n[b], y_for_1[b]) for b in B_STATES}
        Q1 = np.array([[[v1[(a1, a2)][Y] for a2 in (0, 1)] for a1 in (0, 1)] for Y in (0, 1)])
        g1 = Q1 - (p1 * Q1).sum(2, keepdims=True)
        if t < T:   # seat 1's update t is charged with the weight w_{t+1} of the seat-0 profile it faced
            wn = float(t + 1) ** GAMMA; on += wn * float((p1 * Q1).sum()); L1 += wn * g1
        N1 += w * p1
        z_acc = {b: Bs[b][1] for b in B_STATES} if mode == 'own' else {b: A[b][1] for b in B_STATES}
        for b in B_STATES:
            NZ[b] += w * x1[b][:, None, None] * z_acc[b]
        # seat-0 diagnostic: seat 0's values were vs A's z; accumulated z is z_acc (paired p1^t)
        d0 = 0.
        for X in (0, 1):
            d0 += max(sum(max(0., float(g.B0((a1, a2), x1[(a1, a2)], z_acc[(a1, a2)])[X] - v0[(a1, a2)][X])) for a2 in (0, 1))
                      for a1 in (0, 1))
        dsum += w * d0
        b1 = dp * R1; R1 = np.maximum(0, b1 + g1); Zq = np.maximum(0, dc * R1 + g1)
        p1 = np.where(Zq.sum(2, keepdims=True) > 0, Zq / np.maximum(Zq.sum(2, keepdims=True), 1e-300), .5)
        p0 = p0n; prevA, prevB = A, Bs; v1_prev = v1; w_prev = w
        if t == T:
            W = sum(float(s) ** GAMMA for s in range(1, T + 1))
            P0 = N0 / N0.sum(1, keepdims=True); P1 = N1 / N1.sum(2, keepdims=True)
            Yd = {b: np.where(NY[b].sum(1, keepdims=True) > 0, NY[b] / np.maximum(NY[b].sum(1, keepdims=True), 1e-300), .5) for b in B_STATES}
            Zd = {b: np.where(NZ[b].sum(2, keepdims=True) > 0, NZ[b] / np.maximum(NZ[b].sum(2, keepdims=True), 1e-300), .5) for b in B_STATES}
            nc = g.nashconv(P0, P1, Yd, Zd)
            Rx = L0.max(1).sum(); Ry = L1.max(2).sum()
            bound = (Rx + Ry + on + dsum + g.U * w1) / W
            ident = None
            if mode in ('own', 'cross'):   # Omega = w_1 v(A_1) - sum_{t<T} w_{t+1} [v(B_t) - v(A_{t+1})]
                ident = vA[0] - sum(float(s + 1) ** GAMMA * (vB[s - 1] - vA[s]) for s in range(1, T))
            return dict(mode=mode, T=T, NC=nc, bound=bound, mismatch_over_W=dsum / W, solves=solves,
                        omega_over_W=on / W, ident_err=None if ident is None else abs(ident - on) / W)

def main():
    g = G2()
    print('Fixture G2 (seed 3): exact LP continuation equilibria; NC of the deployed accumulated profile')
    T_list = (50, 200, 800) if len(sys.argv) < 2 else tuple(int(a) for a in sys.argv[1:])
    print('mode          T     NC          bound       mismatch/W   Omega/W     |Omega-identity|/W  solves')
    for T in T_list:
        for mode in ('own', 'cross', 'shared', 'shared-cross'):
            r = run(g, T, mode)
            ok = '' if r['NC'] <= r['bound'] + 1e-12 else '  BOUND VIOLATED'
            ie = '      -     ' if r['ident_err'] is None else f"{r['ident_err']:.1e}"
            print(f"{mode:12s} {T:5d}  {r['NC']:.3e}  {r['bound']:.3e}  {r['mismatch_over_W']:.3e}   {r['omega_over_W']:+.3e}  {ie:18s}  {r['solves']}{ok}")

if __name__ == '__main__':
    main()
