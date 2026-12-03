# SPDX-License-Identifier: BSL-1.0
"""Proposal replacement in alternating PDCFR+ (docs/c5-proposal-replacement.md).

Fixture: random zero-sum matrix game (n x n, seed 11, payoffs in [-1,1]); one decision point per seat,
so every per-infoset statement is tested without tree bookkeeping (CFR decomposes per infoset).
Alternating PDCFR+ (alpha 2.3, gamma 5): R_t = [d_{t-1} R_{t-1} + r_t]_+, next iterate
x ∝ [d_t R_t + r_t]_+ (prediction = last instantaneous regret). Only seat 0 receives proposals.

Where the proposal enters (mode):
  shadow : seat 0 PLAYS x~ (rival faces it, average accumulates it); regrets use the internal baseline
           <g, x_t>; the accumulator R is never touched by the proposal.
  played : as shadow, but regrets use the played baseline <g, x~_t> (= PDCFR+ with prediction
           m~ = lam x~ - d R: an inexact predictive step). Accumulator untouched.
  state  : the proposal is written into the accumulator: R := ||R||_2 x~/||x~||_2 (norm-preserving
           refit, "the current policy is the network"), then regrets use the played baseline.
Proposal sources:
  once(t0)    : a single proposal at round t0 at fixed TV distance (0.378, the LD6 number)
  decay(D,k)  : persistent adversarial proposals x~ = (1-D t^-k) x + D t^-k e_worst (worst action vs the
                rival's current iterate)
  random(D)   : persistent random-direction proposals at TV ~ D
Admission:
  all       : every proposal admitted
  guard(eta): shadow mode; admit iff L_{t-1} + 2U w_t TV_t <= eta U W_t / sqrt(t), where the ledger
              L_t = sum_s w_s <g_s, x_s - x~_s> is charged a posteriori (exact)
  mix(beta) : x~_t := (1-b_t) x_t + b_t p_t with b_t = t^-beta
"""
import sys
import numpy as np

ALPHA, GAMMA = 2.3, 5
def disc(p): return 0. if p <= 0 else p**ALPHA / (p**ALPHA + 1.)
def norm(z, n):
    s = z.sum(); return z / s if s > 0 else np.full(n, 1. / n)

class Seat:
    def __init__(self, n):
        self.n = n; self.R = np.zeros(n); self.rl = np.zeros(n); self.x = np.full(n, 1. / n)
    def update(self, g, t, base):
        r = g - base
        self.R = np.maximum(0., disc(t - 1) * self.R + r); self.rl = r
        self.x = norm(np.maximum(0., disc(t) * self.R + r), self.n)
        return r

def nashconv(A, x, y): return float((A @ y).max() - (x @ A).min())

def run(A, T, mode='shadow', prop=None, admit=('all',), seed=0):
    n = A.shape[0]; U = float(np.abs(A).max()); rng = np.random.default_rng(seed)
    s0, s1 = Seat(n), Seat(n)
    xt = s0.x.copy()                               # played seat-0 iterate for round 1
    Nx = np.zeros(n); Ny = np.zeros(n); W = 0.
    G0 = np.zeros(n); P0 = 0.; Gi = np.zeros(n); Pi = 0.   # regret of played / internal sequences
    L = 0.; penalty = 0.; admitted = 0; xint = s0.x.copy()
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w
        y = s1.x
        g0 = A @ y
        Nx += w * xt; Ny += w * y
        G0 += w * g0; P0 += w * float(g0 @ xt); Gi += w * g0; Pi += w * float(g0 @ xint)
        eps = float(g0 @ (xint - xt)); penalty += w * eps
        if admit[0] == 'guard': L += w * eps
        base = float(g0 @ (xint if mode == 'shadow' else xt))
        s0.update(g0, t, base)
        xint = s0.x.copy()
        # ---- proposal for round t+1 ----
        tn = t + 1; p = None
        if prop is not None:
            kind = prop[0]
            if kind == 'once' and tn == prop[1]:
                a = int(np.argmin(A @ s1.x)); e = np.zeros(n); e[a] = 1.
                tau = min(1., prop[2] / max(1e-12, 1 - xint[a])); p = (1 - tau) * xint + tau * e
            elif kind == 'decay':
                D = min(1., prop[1] * tn ** -prop[2]); e = np.zeros(n); e[np.argmin(A @ s1.x)] = 1.
                p = (1 - D) * xint + D * e
            elif kind == 'oracle':                       # equilibrium strategy plus noise
                p = (1 - prop[2]) * prop[1] + prop[2] * rng.dirichlet(np.ones(n))
            elif kind == 'random':
                q = rng.dirichlet(np.ones(n)); p = (1 - prop[1]) * xint + prop[1] * q
        xt = xint
        if p is not None:
            if admit[0] == 'all':
                xt = p; admitted += 1
            elif admit[0] == 'guard':
                tv = .5 * np.abs(p - xint).sum(); wn = float(tn) ** GAMMA; Wn = W + wn
                if L + 2 * U * wn * tv <= admit[1] * U * Wn / np.sqrt(tn):
                    xt = p; admitted += 1
            elif admit[0] == 'mix':
                b = tn ** -admit[1]; xt = (1 - b) * xint + b * p; admitted += 1
        if mode == 'state' and xt is not xint and not np.allclose(xt, xint):
            nr = np.linalg.norm(s0.R)
            s0.R = nr * xt / np.linalg.norm(xt); s0.x = xt.copy(); xint = xt.copy()
        # ---- seat 1 faces the played x~_{t+1} ----
        g1 = -(xt @ A)
        s1.update(g1, t, float(g1 @ s1.x))
    reg_played = float(G0.max() - P0); reg_int = float(Gi.max() - Pi)
    return dict(NC=nashconv(A, Nx / W, Ny / W), reg_played=reg_played / W, reg_int=reg_int / W,
                pen=penalty / W, admitted=admitted, ident=abs(reg_played - reg_int - penalty) / W)

def main():
    rng = np.random.default_rng(11); n = 6
    A = np.round(rng.uniform(-1, 1, (n, n)), 3)
    Ts = (250, 1000, 4000)
    def row(label, f):
        cells = []
        for T in Ts:
            r = f(T); cells.append(f"{r['NC']:.2e}")
        print(f'  {label:48s}' + '  '.join(cells))
    print(f'Fixture: random {n}x{n} zero-sum, seed 11.  NC(average) at T = {Ts}')
    row('baseline (no proposals)', lambda T: run(A, T))
    print('-- finite disturbance: one proposal at TV 0.378 (worst-action direction), t0 = 50')
    for m in ('shadow', 'played', 'state'):
        row(f'once t0=50, {m}', lambda T, m=m: run(A, T, m, ('once', 50, .378)))
    print('-- finite disturbance late: t0 = T/2 (relative position fixed)')
    for m in ('shadow', 'state'):
        row(f'once t0=T/2, {m}', lambda T, m=m: run(A, T, m, ('once', T // 2, .378)))
    print('-- persistent adversarial proposals, TV_t = 0.378 t^-k')
    for k in (0., .25, .5, .75, 1.):
        for m in ('shadow', 'played', 'state'):
            row(f'decay k={k:.2f}, {m}', lambda T, m=m, k=k: run(A, T, m, ('decay', .378, k)))
    print('-- persistent random proposals, TV ~ 0.378 * mixing (no decay)')
    for m in ('shadow', 'played', 'state'):
        row(f'random 0.378, {m}', lambda T, m=m: run(A, T, m, ('random', .378), seed=3))
    print('-- admission rules against persistent adversarial proposals (k = 0, TV 0.378)')
    row('guard eta=1 (shadow)', lambda T: run(A, T, 'shadow', ('decay', .378, 0.), ('guard', 1.)))
    row('mix beta=0.5 (shadow)', lambda T: run(A, T, 'shadow', ('decay', .378, 0.), ('mix', .5)))
    row('mix beta=0.5 (state)', lambda T: run(A, T, 'state', ('decay', .378, 0.), ('mix', .5)))
    row('mix beta=0.25 (state)', lambda T: run(A, T, 'state', ('decay', .378, 0.), ('mix', .25)))
    print('-- identity check (shadow): |Reg(played) - Reg(internal) - sum w eps| / W, max over runs')
    worst = 0.
    for prop in (('once', 50, .378), ('decay', .378, 0.), ('decay', .378, .5), ('random', .378)):
        for T in (250, 1000):
            worst = max(worst, run(A, T, 'shadow', prop)['ident'])
    print(f'  {worst:.1e}')
    from scipy.optimize import linprog
    res = linprog(np.r_[np.zeros(n), -1.], A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=np.r_[np.ones(n), 0.][None], b_eq=[1.], bounds=[(0, None)] * n + [(None, None)], method='highs')
    xs = res.x[:n]
    print('-- beneficial proposals: x* + 10% noise, guard eta=1 (shadow); admitted fraction, NC, ledger/W')
    for T in Ts:
        r = run(A, T, 'shadow', ('oracle', xs, .1), ('guard', 1.), seed=4)
        print(f'  T={T:5d}: admitted {r["admitted"]}/{T - 1}, NC {r["NC"]:.2e}, ledger/W {r["pen"]:+.2e}')
    r = run(A, 4000, 'shadow', ('decay', .378, 0.), ('guard', 1.))
    print(f'-- guard at T=4000: admitted {r["admitted"]}/3999, ledger/W = {r["pen"]:.2e}, Reg(played)/W = {r["reg_played"]:.2e}')

if __name__ == '__main__':
    main()
