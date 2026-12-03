# SPDX-License-Identifier: BSL-1.0
"""Alternating PDCFR+ convergence: Played insertion and shared-cross accumulation
(docs/c5-alternation-played.md).

Part 1 (subgame trunk, fixture G2 from c5_cross.py): the alternation residual Omega of cross and
shared-cross accumulation decomposes as
   Omega <= - sum_{t<T} w_{t+1} (J0_t - kappa_t) + 2 U w_T,
with J0_t = <p0^{t+1} - p0^t, Q0^t> (seat 0's linearized lookahead, the #88 J-term) and
kappa_t >= 0 a computable curvature term of the equilibrium-leaf trunk game.
Part 2 (bilinear, #88 recurrence): Played insertions every 17 rounds; verifies
   sum_t w_t J_t >= - Gamma_hat,
where Gamma_hat is the collapse-cost term of #88 section 3a with the insertion rounds' terms replaced
(played prediction Z^ = lam* x~), plus the lookahead shift of the round before each insertion; and
W NC(Xplus, Ybar) = R_x + R_y - sum w J exactly; and the accumulator bound
||R_t||^2 <= ||b_t||^2 + 2 dist(b_t, ray x~_t) ||g_t|| + ||g_t||^2.
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_cross import G2, B_STATES, disc, GAMMA

# =================================================================================================
# Part 1
# =================================================================================================
def seat1_br_plan(g, b, x0, y):
    """Seat 1's BR continuation z'[Y,c1,c2] (pure) against seat-0 continuation y at range x0."""
    a1, a2 = b; u = g.u[:, :, a1, a2]; z = np.zeros((2, 2, 2))
    for Y in (0, 1):
        for c1 in (0, 1):
            v = [sum(g.c[X, Y] * x0[X] * y[X, c1] * -u[X, Y, c1, c2] for X in (0, 1)) for c2 in (0, 1)]
            z[Y, c1, int(np.argmax(v))] = 1.
    return z

def fixed_cfv0(g, b, x1, y, z):
    """Seat 0's fixed-policy counterfactual values of playing y against z (per type X)."""
    a1, a2 = b; u = g.u[:, :, a1, a2]
    return np.array([sum(g.c[X, Y] * x1[Y] * sum(y[X, c1] * (z[Y, c1] @ u[X, Y, c1]) for c1 in (0, 1))
                         for Y in (0, 1)) for X in (0, 1)])

def trunkQ0(vals):   # vals[b][X] -> Q0[X, a1]
    return np.array([[sum(vals[(a1, a2)][X] for a2 in (0, 1)) for a1 in (0, 1)] for X in (0, 1)])

def run_trunk(g, T, mode):
    p0 = np.full((2, 2), .5); p1 = np.full((2, 2, 2), .5)
    R0 = np.zeros((2, 2)); R1 = np.zeros((2, 2, 2))
    on = 0.; sJ = 0.; sK = 0.; slack_min = np.inf; kmin = np.inf; Uv = g.U
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; wn = float(t + 1) ** GAMMA; dp, dc = disc(t - 1), disc(t)
        x0 = {b: p0[:, b[0]] for b in B_STATES}; x1 = {b: p1[:, b[0], b[1]] for b in B_STATES}
        A = {b: g.solve(b, x0[b], x1[b]) for b in B_STATES}
        v0 = {b: g.B0(b, x1[b], A[b][1]) for b in B_STATES}; Q0 = trunkQ0(v0)
        a_t = float((p0 * Q0).sum())                                 # = v(A_t)
        on += w * a_t
        g0 = Q0 - (p0 * Q0).sum(1, keepdims=True)
        b0 = dp * R0; R0 = np.maximum(0, b0 + g0); Zp = np.maximum(0, dc * R0 + g0)
        p0n = np.where(Zp.sum(1, keepdims=True) > 0, Zp / np.maximum(Zp.sum(1, keepdims=True), 1e-300), .5)
        x0n = {b: p0n[:, b[0]] for b in B_STATES}
        J0 = float(((p0n - p0) * Q0).sum())
        if mode == 'cross':
            Bs = {b: g.solve(b, x0n[b], x1[b]) for b in B_STATES}
            yv = {b: Bs[b][0] for b in B_STATES}
            Qhat = trunkQ0({b: g.B0(b, x1[b], Bs[b][1]) for b in B_STATES})   # supergradient at p0^{t+1}
        else:                                                                  # shared-cross
            yv = {b: A[b][0] for b in B_STATES}
            Qhat = trunkQ0({b: fixed_cfv0(g, b, x1[b], A[b][0], seat1_br_plan(g, b, x0n[b], A[b][0]))
                            for b in B_STATES})
        kappa = float(((p0n - p0) * (Q0 - Qhat)).sum())
        v1 = {b: g.B1(b, x0n[b], yv[b]) for b in B_STATES}
        Q1 = np.array([[[v1[(a1, a2)][Y] for a2 in (0, 1)] for a1 in (0, 1)] for Y in (0, 1)])
        b_t = -float((p1 * Q1).sum())                                # = Phi_t(p0^{t+1}) resp. v(B_t)
        gain = b_t - a_t
        if t < T:
            on -= wn * b_t; sJ += wn * J0; sK += wn * kappa
            slack_min = min(slack_min, gain - (J0 - kappa)); kmin = min(kmin, kappa)
        g1 = Q1 - (p1 * Q1).sum(2, keepdims=True)
        b1 = dp * R1; R1 = np.maximum(0, b1 + g1); Zq = np.maximum(0, dc * R1 + g1)
        p1 = np.where(Zq.sum(2, keepdims=True) > 0, Zq / np.maximum(Zq.sum(2, keepdims=True), 1e-300), .5)
        p0 = p0n
    W = sum(float(s) ** GAMMA for s in range(1, T + 1))
    bound = -sJ + sK + 2 * Uv * float(T) ** GAMMA
    return dict(Omega=on / W, J=sJ / W, kappa=sK / W, bound=bound / W, ok=on <= bound + 1e-9 * W,
                slack_min=slack_min, kappa_min=kmin)

# =================================================================================================
# Part 2
# =================================================================================================
def rm(z):
    s = z.sum(); return z / s if s > 0 else np.full(len(z), 1. / len(z))

def run_bilinear(A, T, period=17, theta=0.3, decay=0., seed=0):
    """Alternating PDCFR+ (#88 recurrence) for both seats; seat 0 gets a Played insertion at every round
    t+1 with t % period == 0: x~ = (1 - D) p + D q, q a random vertex, D = theta (t+1)^-decay."""
    rng = np.random.default_rng(seed); n = A.shape[0]
    Rx = np.zeros(n); Ry = np.zeros(n)
    x = np.full(n, 1. / n); y = np.full(n, 1. / n)
    Zx = np.zeros(n); Zy = np.zeros(n)                  # played predictions (Z_1 := 0)
    W = 0.; Xp = np.zeros(n); Yb = np.zeros(n); Gx = np.zeros(n); Gy = np.zeros(n); sJ = 0.
    Vprev = 0.; om_prev = 0.; a_prev = 0.; Vrec_now = None
    Gam = 0.; Gam_ins = 0.; Gam_shift = 0.; acc_viol = 0; ins = 0
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        a_t = (1 + dc) / 2; beta_t = dc ** 2 / (2 * (1 + dc))
        # ---- seat x half-round: faces y_t ----
        q = A @ y; gx = q - x @ q
        bx = dp * Rx; Vt = Zx - bx
        Rx_new = np.maximum(0, bx + gx)
        # accumulator bound with played prediction (centering at the played x)
        lhs = Rx_new @ Rx_new; rhs = bx @ bx + 2 * (bx - Zx) @ gx + gx @ gx
        acc_viol += lhs > rhs + 1e-9 * max(1., rhs)
        Rx = Rx_new
        Zrec = np.maximum(0, dc * Rx + gx); prec = rm(Zrec)
        xn = prec.copy(); Zn = Zrec.copy(); inserted = False
        if t % period == 0:
            D = min(1., theta * (t + 1) ** -decay); v = np.zeros(n); v[rng.integers(n)] = 1.
            xn = (1 - D) * prec + D * v
            bn = dc * Rx                                   # b_{t+1}
            lam = max(0., (xn @ bn) / (xn @ xn)); Zn = lam * xn; inserted = True; ins += 1
        J = float(xn @ q - x @ q)                          # J_t^x = u(x_{t+1},y_t) - u(x_t,y_t)
        sJ += w * J; Gx += w * q; Xp += w * xn
        # ---- collapse-cost accounting (row = the single matrix row, r = 1) ----
        s_rec = Zrec.sum(); om_t = w / s_rec if s_rec > 0 else 0.
        # coefficient of ||V_t||^2: from lemma at t (played V_t) and lemma at t-1 (rec V_t)
        if t >= 2:
            if was_inserted:
                Gam_ins += max(0., beta_t * om_t * (Vt @ Vt) - a_prev * om_prev * (Vrec_now @ Vrec_now))
            else:
                Gam += max(0., beta_t * om_t - a_prev * om_prev) * (Vt @ Vt)
        if inserted:
            Gam_shift += max(0., w * float((prec - xn) @ gx))
        # next-round quantities
        Vrec_now = Zrec - dc * Rx                           # V_{t+1} as the recurrence would have it
        om_prev, a_prev = om_t, a_t; was_inserted = inserted
        Px = x @ q
        x = xn; Zx = Zn
        # ---- seat y half-round: faces x_{t+1} ----
        qy = -(x @ A); gy = qy - y @ qy
        by = dp * Ry; Ry = np.maximum(0, by + gy)
        Zy = np.maximum(0, dc * Ry + gy)
        Gy += w * qy; Yb += w * y
        if t == 1: Py_sum = 0.
        Py_sum += w * float(y @ qy)
        if t == 1: Px_sum = 0.
        Px_sum += w * Px
        y = rm(Zy)
    Xp /= W; Yb /= W
    NC = float((A @ Yb).max() - (Xp @ A).min())
    Rx_ext = float(Gx.max() - Px_sum); Ry_ext = float(Gy.max() - Py_sum)
    ident = abs(W * NC - (Rx_ext + Ry_ext - sJ)) / W
    return dict(NC=NC, J=sJ / W, Gam=Gam / W, Gam_ins=Gam_ins / W, Gam_shift=Gam_shift / W,
                ok=sJ >= -(Gam + Gam_ins + Gam_shift) - 1e-9 * W, ident=ident, acc_viol=acc_viol, ins=ins)

def main():
    print('== Part 1: subgame trunk (G2), alternation residual decomposition')
    g = G2()
    for mode in ('cross', 'shared-cross'):
        for T in (50, 200):
            r = run_trunk(g, T, mode)
            print(f'  {mode:12s} T={T:4d}: Omega/W={r["Omega"]:+.3e}  sum wJ0/W={r["J"]:+.3e}  sum w kappa/W={r["kappa"]:.3e}'
                  f'  bound/W={r["bound"]:+.3e}  holds={r["ok"]}  min kappa={r["kappa_min"]:+.1e}  min slack={r["slack_min"]:+.1e}')
    print('== Part 2: bilinear alternating PDCFR+ with Played insertions every 17 rounds (6x6, seed 11)')
    rng = np.random.default_rng(11); A = np.round(rng.uniform(-1, 1, (6, 6)), 3)
    for theta, decay in ((0., 0.), (.3, 0.), (.9, 0.), (.9, .5), (.9, 1.)):
        for T in (500, 4000):
            r = run_bilinear(A, T, 17, theta, decay)
            print(f'  D={theta}*t^-{decay:<3} T={T:5d}: NC={r["NC"]:.2e}  sum wJ/W={r["J"]:+.2e}  Gamma/W={r["Gam"]:.1e}'
                  f'  insertion terms/W={r["Gam_ins"]:.1e}+{r["Gam_shift"]:.1e}  bound holds={r["ok"]}'
                  f'  |NC identity|={r["ident"]:.0e}  accumulator-bound violations={r["acc_viol"]}')

if __name__ == '__main__':
    main()
