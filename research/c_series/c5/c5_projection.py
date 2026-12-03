# SPDX-License-Identifier: BSL-1.0
"""Track 1: realization-weighted neural projection (docs/c5-realization-projection.md). Exact, numpy.

1. Dilated-entropy Bregman identity: D_psi(X, Y) = sum_I X(I) KL(b_X(.|I) || b_Y(.|I)) (Kuhn, both seats).
2. Pinsker-dilated exploitability bound without a best-response pass:
       NC(sigma') - NC(sigma) <= U * sum_j sqrt(2 d_j D_j),
   D_j = teacher-own-realization-weighted forward KL of seat j (optionally chance-weighted), d_j = own depth.
3. Where own-realization weighting succeeds / must fail: W4(a), W5 (tied capacity) vs exact optimum.
4. Teacher-reach vs candidate-reach weighting (M-projection, I-projection, stop-gradient fixed point) on W5.
5. Value-head conditioning: gradient perturbation from a numerator change at a low-mass infoset.
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game, kuhn, random_profile
from c5_constrained import w4, w5, fit_profile, P, R

def own_info(g, sig, player, with_chance=False):
    """X(I): own reach (optionally times chance reach summed over histories), child-infoset counts per sequence."""
    X, cnt, seen = {}, {}, set()
    def walk(n, r, rc, parent):
        nd = g.nodes[n]
        if nd[0] == 't': return
        if nd[0] == 'c':
            for p, c in nd[1]: walk(c, r, rc * p, parent)
            return
        _, pl, key, ch = nd
        if pl == player:
            X[key] = X.get(key, 0.) + (r * rc if with_chance else 0.)
            if not with_chance: X[key] = r
            if key not in seen:
                seen.add(key)
                if parent is not None: cnt[parent] = cnt.get(parent, 0) + 1
            for a, c in enumerate(ch): walk(c, r * sig[(pl, key)][a], rc, (key, a))
        else:
            for c in ch: walk(c, r, rc, parent)
    walk(g.root, 1., 1., None); return X, cnt

def kl(p, q): p = np.asarray(p); q = np.asarray(q); m = p > 0; return float((p[m] * np.log(p[m] / q[m])).sum())

def part1(rng):
    g = kuhn(); worst = 0.
    for _ in range(200):
        s, s2 = random_profile(g, rng), random_profile(g, rng)
        for j in (0, 1):
            Xs, cnt = own_info(g, s, j); Xt, _ = own_info(g, s2, j)
            def psi(sg, X): return sum(X[k] * float(np.asarray(sg[(j, k)]) @ np.log(sg[(j, k)])) for k in X)
            grad_dot = 0.
            for k in Xs:
                for a in range(len(s[(j, k)])):
                    xa, ya = Xs[k] * s[(j, k)][a], Xt[k] * s2[(j, k)][a]
                    grad_dot += (np.log(s2[(j, k)][a]) + 1 - cnt.get((k, a), 0)) * (xa - ya)
            D = psi(s, Xs) - psi(s2, Xt) - grad_dot
            rhs = sum(Xs[k] * kl(s[(j, k)], s2[(j, k)]) for k in Xs)
            worst = max(worst, abs(D - rhs))
    print(f'1. dilated-entropy Bregman divergence = teacher-reach-weighted KL: max |difference| over 400 cases = {worst:.1e}')

def depth(g, player):
    def rec(n):
        nd = g.nodes[n]
        if nd[0] == 't': return 0
        kids = [c for _, c in nd[1]] if nd[0] == 'c' else nd[3]
        m = max(rec(c) for c in kids)
        return m + (1 if nd[0] == 'p' and nd[1] == player else 0)
    return rec(g.root)

def part2(rng):
    g = kuhn(); U = g.U(); d = [depth(g, 0), depth(g, 1)]; worst = -np.inf; ratios = []; ratios_c = []
    for _ in range(300):
        s = random_profile(g, rng); s2 = dict(s)
        for k in s:
            if rng.uniform() < .6:
                s2[k] = (1 - (lam := rng.uniform(.01, 1))) * np.asarray(s[k]) + lam * rng.dirichlet(np.ones(len(s[k])))
        dnc = g.nashconv(s2) - g.nashconv(s)
        b_own = b_ch = 0.
        for j in (0, 1):
            X, _ = own_info(g, s, j); Xc, _ = own_info(g, s, j, with_chance=True)
            D = sum(X[k] * kl(s[(j, k)], s2[(j, k)]) for k in X)
            Dc = sum(Xc[k] * kl(s[(j, k)], s2[(j, k)]) for k in Xc)
            b_own += U * np.sqrt(2 * d[j] * D); b_ch += U * np.sqrt(2 * d[j] * Dc)
        worst = max(worst, dnc - b_ch)
        if dnc > 1e-9: ratios.append(dnc / b_own); ratios_c.append(dnc / b_ch)
    print(f'2. Kuhn, 300 random teacher/fit pairs: max(dNC - U sum sqrt(2 d D_chance)) = {worst:.2e} (<= 0);'
          f' tightness dNC/bound median {np.median(ratios_c):.3f} (chance-weighted), {np.median(ratios):.3f} (own-only), max {max(ratios_c):.3f}')

def fits(name, g, sig, tgt, tie, opt_label):
    k = max(tie.values()) + 1; nc0 = g.nashconv(sig)
    Xo, _ = own_info(g, sig, P); Xc, _ = own_info(g, sig, P, with_chance=True)
    out = {}
    for wn, W in (('own-realization', Xo), ('own x chance', Xc)):
        th = []
        for j in range(k):
            rows = [r for r, jj in tie.items() if jj == j]; sw = sum(W.get(r, 0.) for r in rows)
            th.append(sum(W.get(r, 0.) * tgt[r] for r in rows) / sw if sw > 0 else .5)
        out[wn] = (tuple(round(x, 3) for x in th), g.nashconv(fit_profile(sig, tie, th)) - nc0)
    grid = list(itertools.product(np.linspace(0, 1, 201 if k == 1 else 51), repeat=k))
    best = min(grid, key=lambda th: g.nashconv(fit_profile(sig, tie, th)))
    out['optimum'] = (tuple(round(float(x), 2) for x in best), g.nashconv(fit_profile(sig, tie, best)) - nc0)
    print(f'   {name:16s} ' + '  '.join(f'{w}: theta={v[0]} dNC={v[1]:.4f}' for w, v in out.items()))

def part3():
    print('3. Own-realization-weighted projection vs exact capacity-limited optimum')
    for a in (1., 2., 3., 6.):
        fits(f'W4(a={a:g})', *w4(a), None)
    fits('W5 r1', *w5(), None)
    fits('W5 r2', *w5(cA=.15, cK=.45, cC=.15, cE=.25, a1=1.), None)

def part4():
    g, sig, tgt, tie = w5(); nc0 = g.nashconv(sig)
    tg = {r: min(max(t, .02), .98) for r, t in tgt.items()}          # smoothed targets (reverse KL finite)
    def X_of(th):
        f = fit_profile(sig, tie, th); X, _ = own_info(g, f, P); return X, f
    Xt, _ = own_info(g, sig, P)
    def q(th, r): return th[tie[r]]
    def KLb(a, b): return kl([a, 1 - a], [b, 1 - b])
    grid = list(itertools.product(np.linspace(.01, .99, 99), repeat=2))
    obj = {'teacher-weighted forward KL (M-projection)': lambda th: sum(Xt.get(r, 0) * KLb(tg[r], q(th, r)) for r in tie),
           'candidate-weighted reverse KL (I-projection)': lambda th: sum(X_of(th)[0].get(r, 0) * KLb(q(th, r), tg[r]) for r in tie),
           'candidate-weighted forward KL (full gradient)': lambda th: sum(X_of(th)[0].get(r, 0) * KLb(tg[r], q(th, r)) for r in tie)}
    print('4. W5 (tied): teacher- vs candidate-reach weighting (targets smoothed to [0.02, 0.98])')
    for name, f in obj.items():
        th = min(grid, key=f); print(f'   {name:48s} theta=({th[0]:.2f}, {th[1]:.2f})  dNC={g.nashconv(fit_profile(sig, tie, th)) - nc0:.4f}')
    th = (.5, .5)
    for _ in range(100):                                                     # stop-gradient fixed point
        X, _ = X_of(th); new = []
        for j in (0, 1):
            rows = [r for r in tie if tie[r] == j]; sw = sum(X.get(r, 0) for r in rows)
            new.append(sum(X.get(r, 0) * tg[r] for r in rows) / sw)
        th = tuple(new)
    print(f'   {"candidate-weighted forward KL (stop-gradient fixed point)":48s} theta=({th[0]:.2f}, {th[1]:.2f})  dNC={g.nashconv(fit_profile(sig, tie, th)) - nc0:.4f}')

def part5():
    """value head: infoset with counterfactual mass m (opponent x chance), cfv numerator c, conditional v = c/m.
    A numerator perturbation dc = 1e-8 at m = 1e-8: gradient perturbation (w.r.t. the predicted conditional value)."""
    m, c, dc = 1e-8, .5e-8, 1e-8
    v, v2 = c / m, (c + dc) / m
    print('5. Value head, infoset of counterfactual mass 1e-8, numerator change 1e-8 (conditional target moves by 1.0):')
    for name, w in (('uniform conditional MSE', 1.), ('mass-weighted conditional MSE (= cf-mass weighted)', m), ('unnormalized cfv MSE (weight m^2)', m * m)):
        print(f'   {name:52s} |d gradient| = {abs(2 * w * (v2 - v)):.1e}')

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    part1(rng); part2(rng); part3(); part4(); part5()
