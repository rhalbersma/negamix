# SPDX-License-Identifier: BSL-1.0
"""Track 2: rate audit of the R-PDCFR+ ledger (docs/c5-unified-optimizer.md, Audit section).

(a) Played insertions every 17 rounds with insertion size D_s = 0.5 s^-kappa (random vertex mixing):
    NC * sqrt(T) bounded  <=>  rate O(T^-1/2) preserved (sufficient: sum_s sin phi_s = O(sqrt T), i.e. kappa >= 1/2);
    NC -> 0 but slower for 0 < kappa < 1/2; floor for kappa = 0.
(b) Zero mass from a carried state: carried Z = 0 with large carried R. The per-step accumulator inequality
    ||R_t||^2 <= ||R_{t-1}||^2 + 3 G^2 fails at t0 (b - Z unbounded), while the charged version
    ||R_t||^2 <= ||b_t||^2 + 2 <b_t - Z_t, g_t> + ||g_t||^2 always holds.
"""
import numpy as np

ALPHA, GAMMA = 2.3, 5
def disc(p): return 0. if p <= 0 else p**ALPHA / (p**ALPHA + 1.)
def rm(z, fb): s = z.sum(); return z / s if s > 0 else fb

def run(A, T, kappa, seed=0):
    rng = np.random.default_rng(seed); n, m = A.shape
    R0, R1 = np.zeros(n), np.zeros(m); x, y = np.full(n, 1 / n), np.full(m, 1 / m)
    W = 0.; xb, yb = np.zeros(n), np.zeros(m); budget = 0.
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        q = A @ y; g = q - x @ q; R0 = np.maximum(0, dp * R0 + g); xn = rm(np.maximum(0, dc * R0 + g), x)
        if kappa is not None and t % 17 == 0:
            D = min(1., .5 * (t + 1) ** -kappa); v = np.zeros(n); v[rng.integers(n)] = 1.; xn = (1 - D) * xn + D * v
        r = float(xn @ g); alt = budget + w * r >= 0
        if alt: budget += w * r
        xf = xn if alt else x
        qy = -(xf @ A); gy = qy - y @ qy; R1 = np.maximum(0, dp * R1 + gy); yn = rm(np.maximum(0, dc * R1 + gy), y)
        xb += w * xf; yb += w * y; x, y = xn, yn
    return float((A @ (yb / W)).max() - ((xb / W) @ A).min())

def zero_mass():
    rng = np.random.default_rng(2); n = 5; G = 1.
    viol_plain = viol_charged = 0
    for _ in range(1000):
        R_prev = rng.uniform(0, 20, n); Z = np.zeros(n)                  # carried: zero prediction, large R
        x = np.full(n, 1 / n)                                            # zero-mass fallback policy (uniform)
        q = rng.uniform(-G / 2, G / 2, n); g = q - x @ q
        d = disc(50); b = d * R_prev; R = np.maximum(0, b + g)
        lhs = R @ R
        viol_plain += lhs > R_prev @ R_prev + 3 * G * G + 1e-9
        viol_charged += lhs > b @ b + 2 * (b - Z) @ g + g @ g + 1e-9
    return viol_plain, viol_charged

def main():
    A = np.round(np.random.default_rng(11).uniform(-1, 1, (6, 6)), 3)
    print('(a) R-PDCFR+ with Played insertions every 17 rounds, D_s = 0.5 s^-kappa; NC * sqrt(T):')
    for kappa in (None, 0., .25, .5, 1.):
        vals = []
        for T in (500, 2000, 8000):
            nc = run(A, T, kappa); vals.append(f'T={T}: NC {nc:.2e}, NC*sqrtT {nc * np.sqrt(T):.2e}')
        print(f'   kappa={"none" if kappa is None else kappa}:  ' + ' | '.join(vals))
    vp, vc = zero_mass()
    print(f'(b) carried zero-prediction state, 1000 cases: uncharged inequality violated {vp} times; charged inequality violated {vc} times')

if __name__ == '__main__':
    main()
