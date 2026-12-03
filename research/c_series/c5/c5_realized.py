# SPDX-License-Identifier: BSL-1.0
"""Realized-improvement guard for alternating PDCFR+ (docs/c5-realized-guard.md).

Mixed schedule: in round t seat 0 updates against y_t (always). Seat 1 then faces either x_{t+1}
(alternating round) or x_t (simultaneous round). Accumulate the seat-0 iterate seat 1 actually faced,
with the SAME weight w_t as seat 1's iterate. Exact identity (bilinear):
    W NC(xbar, ybar) = R_x + R_y - sum_{alternating t} w_t r_t,   r_t = u(x_{t+1}, y_t) - u(x_t, y_t).
Subgame trunk (shared-cross, one exact solve per round): the same with '<=' and r_t the REALIZED improvement
Phi_t(x0^{t+1}) - v(A_t), which seat 1's own best-response pass computes. Guard: alternate iff the running
budget sum_{alt s <= t} w_s r_s stays >= 0, else play a simultaneous round. Seat 0's PDCFR+ state is never
modified, so no insertion penalty arises.
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_cross import G2, B_STATES, disc, GAMMA

def rm(z): s = z.sum(); return z / s if s > 0 else np.full(len(z), 1. / len(z))

class PD:
    """Plain PDCFR+ (#88 recurrence) on one simplex."""
    def __init__(self, n): self.R = np.zeros(n); self.x = np.full(n, 1. / n)
    def step(self, q, t):
        gq = q - self.x @ q
        self.R = np.maximum(0, disc(t - 1) * self.R + gq)
        return rm(np.maximum(0, disc(t) * self.R + gq))

def bilinear(A, T, mode):
    n, m = A.shape; s0, s1 = PD(n), PD(m)
    W = 0.; xb = np.zeros(n); yb = np.zeros(m); Gx = np.zeros(n); Gy = np.zeros(m); Px = Py = 0.
    budget = 0.; alt_sum = 0.; fallbacks = 0
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w
        x, y = s0.x, s1.x
        q = A @ y; xn = s0.step(q, t)
        r = float(xn @ q - x @ q)
        if mode == 'sim': alt = False
        elif mode == 'alt': alt = True
        else: alt = budget + w * r >= 0
        if alt: budget += w * r; alt_sum += w * r
        else: fallbacks += mode != 'sim'
        xf = xn if alt else x
        qy = -(xf @ A); yn = s1.step(qy, t)
        Gx += w * q; Px += w * float(x @ q); Gy += w * qy; Py += w * float(y @ qy)
        xb += w * xf; yb += w * y
        s0.x, s1.x = xn, yn
    nc = float((A @ (yb / W)).max() - ((xb / W) @ A).min())
    Rx = float(Gx.max() - Px); Ry = float(Gy.max() - Py)
    ident = abs(W * nc - (Rx + Ry - alt_sum)) / W
    return nc, fallbacks, ident, (Rx + Ry) / W

# ---------------------------------------------------------------------------------------------------
def br_plan_1(g, b, x0, y):
    a1, a2 = b; u = g.u[:, :, a1, a2]; z = np.zeros((2, 2, 2))
    for Y in (0, 1):
        for c1 in (0, 1):
            v = [sum(g.c[X, Y] * x0[X] * y[X, c1] * -u[X, Y, c1, c2] for X in (0, 1)) for c2 in (0, 1)]
            z[Y, c1, int(np.argmax(v))] = 1.
    return z

def trunk(g, T, mode):
    p0 = np.full((2, 2), .5); p1 = np.full((2, 2, 2), .5)
    R0 = np.zeros((2, 2)); R1 = np.zeros((2, 2, 2))
    N0 = np.zeros((2, 2)); N1 = np.zeros((2, 2, 2))
    NY = {b: np.zeros((2, 2)) for b in B_STATES}; NZ = {b: np.zeros((2, 2, 2)) for b in B_STATES}
    L0 = np.zeros((2, 2)); L1 = np.zeros((2, 2, 2)); on = 0.; W = 0.
    budget = 0.; fallbacks = 0; solves = 0; passes = 0; lin_wrong = 0; altsum = 0.
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        x0 = {b: p0[:, b[0]] for b in B_STATES}; x1 = {b: p1[:, b[0], b[1]] for b in B_STATES}
        A = {b: g.solve(b, x0[b], x1[b]) for b in B_STATES}; solves += 4
        v0 = {b: g.B0(b, x1[b], A[b][1]) for b in B_STATES}; passes += 1
        Q0 = np.array([[sum(v0[(a1, a2)][X] for a2 in (0, 1)) for a1 in (0, 1)] for X in (0, 1)])
        a_t = float((p0 * Q0).sum())
        g0 = Q0 - (p0 * Q0).sum(1, keepdims=True)
        R0 = np.maximum(0, dp * R0 + g0); Zp = np.maximum(0, dc * R0 + g0)
        p0n = np.where(Zp.sum(1, keepdims=True) > 0, Zp / np.maximum(Zp.sum(1, keepdims=True), 1e-300), .5)
        J0 = float(((p0n - p0) * Q0).sum())
        def seat1_values(p0f):
            xf = {b: p0f[:, b[0]] for b in B_STATES}
            v1 = {b: g.B1(b, xf[b], A[b][0]) for b in B_STATES}
            Q1 = np.array([[[v1[(a1, a2)][Y] for a2 in (0, 1)] for a1 in (0, 1)] for Y in (0, 1)])
            return Q1, -float((p1 * Q1).sum())
        if mode == 'sim':
            Q1, b_t = seat1_values(p0); passes += 1; alt = False
        else:
            Q1a, b_alt = seat1_values(p0n); passes += 1
            r = b_alt - a_t
            lin_wrong += (J0 > 0) and (r < -1e-12)
            if mode == 'alt' or budget + w * r >= 0:
                alt = True; Q1, b_t = Q1a, b_alt; budget += w * r; altsum += w * r
            else:
                alt = False; fallbacks += 1; Q1, b_t = seat1_values(p0); passes += 1
        pf = p0n if alt else p0
        # accumulate (weights w_t for both seats; seat 0 entry = the iterate seat 1 faced)
        N0 += w * pf; N1 += w * p1
        for b in B_STATES:
            NY[b] += w * pf[:, b[0]][:, None] * A[b][0]
            NZ[b] += w * x1[b][:, None, None] * A[b][1]
        L0 += w * Q0; L1 += w * Q1; on += w * (a_t - b_t)
        g1 = Q1 - (p1 * Q1).sum(2, keepdims=True)
        R1 = np.maximum(0, dp * R1 + g1); Zq = np.maximum(0, dc * R1 + g1)
        p1n = np.where(Zq.sum(2, keepdims=True) > 0, Zq / np.maximum(Zq.sum(2, keepdims=True), 1e-300), .5)
        # external regrets need on-policy terms of the iterates that played: seat 0 p0 (vs Q0), seat 1 p1 (vs Q1)
        if t == 1: P0on = P1on = 0.
        P0on += w * a_t; P1on += w * float((p1 * Q1).sum())
        p0, p1 = p0n, p1n
    Pd0 = N0 / N0.sum(1, keepdims=True); Pd1 = N1 / N1.sum(2, keepdims=True)
    Yd = {b: np.where(NY[b].sum(1, keepdims=True) > 0, NY[b] / np.maximum(NY[b].sum(1, keepdims=True), 1e-300), .5) for b in B_STATES}
    Zd = {b: np.where(NZ[b].sum(2, keepdims=True) > 0, NZ[b] / np.maximum(NZ[b].sum(2, keepdims=True), 1e-300), .5) for b in B_STATES}
    nc = g.nashconv(Pd0, Pd1, Yd, Zd)
    Rx = L0.max(1).sum() - P0on; Ry = L1.max(2).sum() - P1on
    cert = (Rx + Ry + on) / W
    return dict(NC=nc, cert=cert, ok=nc <= cert + 1e-9, fallbacks=fallbacks, solves=solves, passes=passes,
                lin_wrong=lin_wrong, regret_only=(Rx + Ry) / W, residual=on / W)

def main():
    print('== Bilinear: simultaneous vs alternating vs realized-guarded (fallback = simultaneous round)')
    for seed, n in ((11, 6), (1, 9), (2, 30), (3, 3)):
        rng = np.random.default_rng(seed); A = np.round(rng.uniform(-1, 1, (n, n)), 3)
        for T in (100, 1000):
            out = {mode: bilinear(A, T, mode) for mode in ('sim', 'alt', 'guard')}
            print(f'  {n}x{n} seed {seed} T={T:5d}: NC sim {out["sim"][0]:.2e} | alt {out["alt"][0]:.2e} | guard {out["guard"][0]:.2e}'
                  f' (fallbacks {out["guard"][1]}, |identity| {max(o[2] for o in out.values()):.0e}, guard NC <= regret-only {out["guard"][3]:.2e})')
    print('== Subgame trunk G2 (one exact solve per round): simultaneous vs shared-cross vs realized-guarded')
    g = G2()
    for T in (50, 200, 400):
        for mode in ('sim', 'alt', 'guard'):
            r = trunk(g, T, mode)
            print(f'  {mode:5s} T={T:4d}: NC {r["NC"]:.3e}  certificate {r["cert"]:.3e} (holds {r["ok"]})  residual/W {r["residual"]:+.2e}'
                  f'  fallbacks {r["fallbacks"]}  solves {r["solves"]}  BR passes {r["passes"]}  rounds with J0>0 but r<0: {r["lin_wrong"]}')

if __name__ == '__main__':
    main()
