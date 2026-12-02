# SPDX-License-Identifier: BSL-1.0
"""C3 stress test: all variants on matrix games with cloned actions (exact multiplicity weights).
Clones share accumulators; inner products over actions are multiplicity-weighted, so the
monotone multiplier solves sum_a mu_a g_a [b_a + lam g_a]_+ = 0 (weighted projection)."""
import numpy as np, sys, json
SCHED = {'cfr+': (None, 1, False), 'dcfr+': (1.5, 4, False), 'pdcfr+': (2.3, 5, True),
         'H': (2.3, 5, True), 'M': (2.3, 5, True), 'B': (2.3, 5, True), 'DB': (2.3, 5, True)}
def disc(p, a): return 1. if a is None else (0. if p <= 0 else p**a / (p**a + 1.))
def mono(b, g, mu):
    f = lambda l: (mu * g) @ np.maximum(0., b + l * g)
    if f(1.) >= 0: return 1.
    lo, hi = 1., 2.
    while f(hi) < 0: hi *= 2
    for _ in range(100):
        m = (lo + hi) / 2
        if f(m) < 0: lo = m
        else: hi = m
    return hi
def run(M, mx, my, v, T):
    a, G, pred = SCHED[v]; mus = (mx, my)
    R = [np.zeros(len(mx)), np.zeros(len(my))]; P = [mx / mx.sum(), my / my.sum()]
    avg = [np.zeros(len(mx)), np.zeros(len(my))]; acct = 0.; Dn = [np.zeros(len(mx)), np.zeros(len(my))]; m = [0., 0.]
    used = dict(raw=0, half=0, mono=0)
    for t in range(1, T + 1):
        fade = ((t - 1) / t) ** G; dp, dc = disc(t - 1, a), disc(t, a); wr = ((t - 1) / t) ** G
        for s in (0, 1):
            q = M @ P[1] if s == 0 else -(M.T @ P[0]); mu = mus[s]
            avg[s] = fade * avg[s] + P[s]
            g = q - P[s] @ q; b = dp * R[s]; Rn = np.maximum(0., b + g)
            if v == 'DB':
                Dn[s] = wr * Dn[s] + np.maximum(0., -b - g) + (dp - wr) * R[s]; m[s] = Dn[s].min()
            def pol(z): 
                w = mu * z; return w / w.sum() if w.sum() > 0 else (P[s] if v in ('M','B','DB') else mu / mu.sum())
            if not pred: rules = ['reg']
            elif v == 'pdcfr+' or (s == 1 and v != 'H'): rules = ['raw']
            elif v == 'H': rules = ['half']
            elif v == 'M': rules = ['mono']
            else: rules = ['raw', 'half', 'mono']
            for r in rules:
                bb = dc * Rn
                z = {'reg': Rn, 'raw': np.maximum(0, bb + g), 'half': np.maximum(0, bb + .5 * dc * g)}.get(r)
                if r == 'mono': z = np.maximum(0, bb + mono(bb, g, mu) * g)
                pn = pol(z)
                if v in ('B', 'DB') and s == 0:
                    new = wr * acct + pn @ g
                    if new + (m[0] + wr * m[1] if v == 'DB' else 0.) >= -1e-12 or r == 'mono': acct = new; break
                else: break
            if s == 0 and pred: used[r] += 1
            P[s] = pn; R[s] = Rn
    X = avg[0] / avg[0].sum(); Y = avg[1] / avg[1].sum()
    return float((M @ Y).max() - (X @ M).min()), used
if __name__ == '__main__':
    rng = np.random.default_rng(3); games = []
    for trial in range(60):
        n, k = rng.integers(2, 6, 2); M = rng.normal(size=(n, k))
        games.append((M, 10. ** rng.integers(0, 8, n), 10. ** rng.integers(0, 8, k)))
    T = int(sys.argv[1]); res = {}
    for tr in (45, 38, 58):
        for e in (0.5, 1.0):
            M, mx, my = games[tr]
            for v in SCHED:
                nc, used = run(M, mx ** e, my ** e, v, T)
                res[f'{tr}_{e}_{v}'] = (nc, used)
                print(f'game {tr} mult^{e} {v:7s} NC={nc:.3e} seat-0 rules {used}', flush=True)
    json.dump(res, open('c3_clones.json', 'w'))
