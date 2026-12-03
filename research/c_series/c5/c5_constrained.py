# SPDX-License-Identifier: BSL-1.0
"""Strategically constrained supervision (docs/c5-constrained-supervision.md). Exact; numpy + c5_shift.Game.

min_theta L_mass(theta)  s.t.  S_str(pi_theta; sigma_teacher) <= eps.
* L_mass: realization (own x chance mass) weighted cross-entropy of the fitted seat's rows.
* S_str: exact margin-aware deployment certificate
      S_str = max_tau [u_R(sigma, tau) + sum_h pi_c(h) pi_P^sigma(h) pi^tau(h) span(h) TV_{I(h)}] - max_tau u_R(sigma, tau)
  (per-history Lemma-1 coupling, rival plans enumerated), which upper-bounds NC(fit) - NC(teacher).
Fixtures: W4(a) family (one shared parameter, deterrence threshold a/(1+a)); W5 (two shared parameters, nested
entry regions, competing incentive constraints, changing ranges).
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game

P, R = 0, 1

def spans(g):
    sp = {}
    def rec(n):
        nd = g.nodes[n]
        if nd[0] == 't': sp[n] = (nd[1], nd[1]); return sp[n]
        kids = [c for _, c in nd[1]] if nd[0] == 'c' else nd[3]
        lo, hi = np.inf, -np.inf
        for c in kids:
            a, b = rec(c); lo, hi = min(lo, a), max(hi, b)
        sp[n] = (lo, hi); return sp[n]
    rec(g.root); return {n: hi - lo for n, (lo, hi) in sp.items()}

def rival_plans(g):
    keys = g.infosets(R)
    for plan in itertools.product(*[range(g.info[(R, k)]) for k in keys]):
        yield {(R, k): np.eye(g.info[(R, k)])[a] for k, a in zip(keys, plan)}

def s_str(g, sig, fit, sp=None, with_active=False):
    """Exact margin-aware certificate and the maximizing rival plan's per-row coefficient (subgradient)."""
    sp = spans(g) if sp is None else sp
    tv = {k: .5 * np.abs(np.asarray(sig[(P, k)]) - np.asarray(fit[(P, k)])).sum() for k in g.infosets(P)}
    base, best, arg = -np.inf, -np.inf, None
    for tau in rival_plans(g):
        s = dict(sig); s.update(tau)
        uR = -g.value(s)
        coef = {}
        def walk(n, rc, rp, rr):
            nd = g.nodes[n]
            if nd[0] == 't': return
            if nd[0] == 'c':
                for p, c in nd[1]: walk(c, rc * p, rp, rr)
                return
            _, pl, key, ch = nd
            if pl == P:
                coef[key] = coef.get(key, 0.) + rc * rp * rr * sp[n]
                for a, c in enumerate(ch): walk(c, rc, rp * sig[(P, key)][a], rr)
            else:
                for a, c in enumerate(ch): walk(c, rc, rp, rr * tau[(R, key)][a])
        walk(g.root, 1., 1., 1.)
        tot = uR + sum(coef[k] * tv[k] for k in coef)
        base = max(base, uR)
        if tot > best: best, arg = tot, coef
    return (best - base, arg) if with_active else best - base

def s_pd(g, sig, fit, sp=None):
    """Sound performance-difference certificate: per rival plan tau,
       first order  sum_h pi_c pi_P^sig pi^tau <v_R^{sig,tau}(h,.), fit_I - sig_I>   (exact if no two P rows share a path)
     + second order sum_h pi_c pi^tau span(h) TV_I(h) * sum_{P-ancestors h'} pi_P^sig(h') TV_I(h')   (coupling bound)"""
    sp = spans(g) if sp is None else sp
    tv = {k: .5 * np.abs(np.asarray(sig[(P, k)]) - np.asarray(fit[(P, k)])).sum() for k in g.infosets(P)}
    base, best = -np.inf, -np.inf
    for tau in rival_plans(g):
        s = dict(sig); s.update(tau)
        uR = -g.value(s); acc = [0.]
        def walk(n, rc, rp, rr, dec):
            nd = g.nodes[n]
            if nd[0] == 't': return
            if nd[0] == 'c':
                for p, c in nd[1]: walk(c, rc * p, rp, rr, dec)
                return
            _, pl, key, ch = nd
            if pl == P:
                vR = np.array([-g.value(s, c) for c in ch])
                acc[0] += rc * rp * rr * float(vR @ (np.asarray(fit[(P, key)]) - np.asarray(sig[(P, key)])))
                acc[0] += rc * rr * sp[n] * tv[key] * dec
                for a, c in enumerate(ch): walk(c, rc, rp * sig[(P, key)][a], rr, dec + rp * tv[key])
            else:
                for a, c in enumerate(ch): walk(c, rc, rp, rr * tau[(R, key)][a], dec)
        walk(g.root, 1., 1., 1., 0.)
        base = max(base, uR); best = max(best, uR + acc[0])
    return best - base

def mass(g, sig):
    """own x chance reach of the fitted seat's rows under the teacher."""
    m = {}
    def walk(n, r):
        nd = g.nodes[n]
        if nd[0] == 't': return
        if nd[0] == 'c':
            for p, c in nd[1]: walk(c, r * p)
            return
        _, pl, key, ch = nd
        if pl == P:
            m[key] = m.get(key, 0.) + r
            for a, c in enumerate(ch): walk(c, r * sig[(P, key)][a])
        else:
            for c in ch: walk(c, r)
    walk(g.root, 1.); return m

def ce(t, q):
    q = np.clip(q, 1e-12, 1 - 1e-12); return -(t * np.log(q) + (1 - t) * np.log(1 - q))

# ---------------------------------------------------------------------------------------------------
def w4(a, cA=.3, cB=.3, cC=.2, cD=.2, eps_side=1e-6):
    g = Game()
    A = g.decide(P, 'A', [g.decide(R, 'a', [g.term(1.), g.term(-1.)]), g.decide(R, 'a', [g.term(-1.), g.term(1.)])])
    B = g.decide(R, 'b', [g.term(0.), g.decide(P, 'B', [g.term(1.), g.term(-a)])])
    C = g.decide(P, 'C0', [g.term(1.), g.decide(P, 'C', [g.term(1.), g.term(0.)])])
    D = g.decide(R, 'd', [g.term(0.), g.decide(P, 'D', [g.term(1.), g.term(2.)])])
    g.root = g.chance([(cA, A), (cB, B), (cC, C), (cD, D)])
    tgt = {'A': .5, 'B': 1., 'C': 1., 'D': 0.}
    sig = {(R, 'a'): np.array([.5, .5]), (R, 'b'): np.array([1., 0.]), (R, 'd'): np.array([1., 0.]),
           (P, 'C0'): np.array([1 - eps_side, eps_side])}
    for r, t in tgt.items(): sig[(P, r)] = np.array([t, 1 - t])
    tie = {'A': 0, 'B': 0, 'C': 0, 'D': 0}               # all rows share parameter 0
    return g, sig, tgt, tie

def w5(cA=.25, cK=.35, cC=.25, cE=.15, a1=1.5, a2=3.):
    """Two shared parameters p0 (rows A, B1, E) and p1 (rows B2, C).
    A: mixed row (P then R, matching pennies), wants p0 = 1/2.
    K: nested entry. R Out1 (0) / In1 -> P row B1: F (R -1) or Acc -> R Out2 (R +a1) / In2 -> P row B2:
       F2 (R -1) or Acc2 (R +a2). Deterring In1 needs p0 and p1 jointly; nested region K2 inside K1.
    C: mixed row for p1 (wants 1/2).
    E: competing constraint on p0: R Out/In; In -> P row E: act1 pays R +1, act2 pays R -2; target act2 (p0 = 0)."""
    g = Game()
    A = g.decide(P, 'A', [g.decide(R, 'a', [g.term(1.), g.term(-1.)]), g.decide(R, 'a', [g.term(-1.), g.term(1.)])])
    B2 = g.decide(P, 'B2', [g.term(1.), g.term(-a2)])
    K2 = g.decide(R, 'k2', [g.term(-a1), B2])
    B1 = g.decide(P, 'B1', [g.term(1.), K2])
    K1 = g.decide(R, 'k1', [g.term(0.), B1])
    C = g.decide(P, 'C', [g.decide(R, 'c', [g.term(1.), g.term(-1.)]), g.decide(R, 'c', [g.term(-1.), g.term(1.)])])
    E = g.decide(R, 'e', [g.term(0.), g.decide(P, 'E', [g.term(-1.), g.term(2.)])])
    g.root = g.chance([(cA, A), (cK, K1), (cC, C), (cE, E)])
    tgt = {'A': .5, 'B1': 1., 'B2': 1., 'C': .5, 'E': 0.}
    sig = {(R, 'a'): np.array([.5, .5]), (R, 'k1'): np.array([1., 0.]), (R, 'k2'): np.array([1., 0.]),
           (R, 'c'): np.array([.5, .5]), (R, 'e'): np.array([1., 0.])}
    for r, t in tgt.items(): sig[(P, r)] = np.array([t, 1 - t])
    tie = {'A': 0, 'B1': 0, 'E': 0, 'B2': 1, 'C': 1}
    return g, sig, tgt, tie

# ---------------------------------------------------------------------------------------------------
def fit_profile(sig, tie, th):
    s = dict(sig)
    for r, j in tie.items(): s[(P, r)] = np.array([th[j], 1 - th[j]])
    return s

class Problem:
    def __init__(self, g, sig, tgt, tie, grid=101):
        self.g, self.sig, self.tgt, self.tie = g, sig, tgt, tie
        self.k = max(tie.values()) + 1; self.sp = spans(g); self.m = mass(g, sig)
        self.nc0 = g.nashconv(sig)
        self.pts = list(itertools.product(np.linspace(0, 1, grid), repeat=self.k))
        self.tab = {}
        for th in self.pts:
            f = fit_profile(sig, tie, th)
            self.tab[th] = (self.Lmass(th), s_str(g, sig, f, self.sp), g.nashconv(f) - self.nc0, s_pd(g, sig, f, self.sp))
    def Lmass(self, th):
        return sum(self.m.get(r, 0.) * ce(self.tgt[r], th[j]) for r, j in self.tie.items())
    def weighted_fit(self, w):
        """closed form per parameter: weighted mean of targets of its rows."""
        th = []
        for j in range(self.k):
            rows = [r for r, jj in self.tie.items() if jj == j]
            sw = sum(w[r] for r in rows)
            th.append(sum(w[r] * self.tgt[r] for r in rows) / sw if sw > 0 else .5)
        return self.snap(th)
    def snap(self, th):
        return min(self.pts, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, th)))
    def optimum(self):
        return min(self.pts, key=lambda p: self.tab[p][2])
    def constrained(self, eps, idx=1):
        feas = [p for p in self.pts if self.tab[p][idx] <= eps + 1e-12]
        return min(feas, key=lambda p: self.tab[p][0]) if feas else None
    def lagrangian(self, lam):
        return min(self.pts, key=lambda p: self.tab[p][0] + lam * self.tab[p][1])
    def dual_ascent(self, eps, rho=2., iters=60, lam0=0.):
        lam = lam0; hist = []
        for _ in range(iters):
            th = self.lagrangian(lam); hist.append((lam, th))
            lam = max(0., lam + rho * (self.tab[th][1] - eps))
        return th, lam, hist

def fixed_rules(pr):
    g, sig = pr.g, pr.sig
    own = pr.m
    # rival on-policy reach of each P row (teacher), and 'relevant' from margins: row's max coupling term > 0 for
    # some rival plan with positive increase in best-response value (static cap filter at teacher)
    onp = {}
    def walk(n, rc, rr):
        nd = g.nodes[n]
        if nd[0] == 't': return
        if nd[0] == 'c':
            for p, c in nd[1]: walk(c, rc * p, rr)
            return
        _, pl, key, ch = nd
        if pl == P:
            onp[key] = onp.get(key, 0.) + rc * rr
            for c in ch: walk(c, rc, rr)
        else:
            for a, c in enumerate(ch): walk(c, rc, rr * sig[(R, key)][a])
    walk(g.root, 1., 1.)
    rows = list(pr.tie)
    # cap filter: row is relevant iff moving it alone to the worst policy increases S_str
    relevant = {}
    for r in rows:
        t = np.asarray(sig[(P, r)]); f = dict(sig)
        f[(P, r)] = np.array([1., 0.]) if t[0] < .5 else np.array([0., 1.])     # farthest pure policy
        relevant[r] = float(s_str(g, sig, f, pr.sp) > 1e-12)
    span_row = {}
    for n, nd in enumerate(g.nodes):
        if nd[0] == 'p' and nd[1] == P: span_row[nd[2]] = max(span_row.get(nd[2], 0.), pr.sp[n])
    return {'uniform': {r: 1. for r in rows},
            'on-policy reach': {r: own[r] * onp.get(r, 0.) for r in rows},
            'rival-agnostic': {r: own[r] for r in rows},
            'cap-filtered': {r: own[r] * relevant[r] for r in rows},
            'span x cap-filtered': {r: own[r] * relevant[r] * span_row[r] for r in rows}}

def report(name, pr, eps=None):
    opt = pr.optimum(); best = pr.tab[opt][2]
    print(f'  {name}: exact capacity-limited optimum theta = {tuple(round(float(x), 2) for x in opt)}, dNC = {best:.4f}')
    sound = all(pr.tab[p][1] >= pr.tab[p][2] - 1e-12 for p in pr.pts)
    tight = max(pr.tab[p][1] - pr.tab[p][2] for p in pr.pts)
    print(f'    S_str >= dNC on all {len(pr.pts)} grid points: {sound}; max gap {tight:.3f}')
    sound2 = all(pr.tab[p][3] >= pr.tab[p][2] - 1e-12 for p in pr.pts)
    print(f'    S_pd  >= dNC: {sound2}; max gap {max(pr.tab[p][3] - pr.tab[p][2] for p in pr.pts):.3f}')
    spmin = min(pr.tab[p][3] for p in pr.pts)
    thp = pr.constrained(spmin + 1e-3, idx=3)
    print(f'    constrained by S_pd, eps = min + 1e-3: theta = {tuple(round(float(x), 2) for x in thp)}  dNC = {pr.tab[thp][2]:.4f}')
    for rule, w in fixed_rules(pr).items():
        th = pr.weighted_fit(w)
        print(f'    fixed {rule:20s} theta = {tuple(round(float(x), 2) for x in th)}  dNC = {pr.tab[th][2]:.4f}  S_str = {pr.tab[th][1]:.4f}')
    smin = min(pr.tab[p][1] for p in pr.pts)
    for e in ([smin + 1e-3, smin + .05] if eps is None else eps):
        th = pr.constrained(e)
        thd, lam, _ = pr.dual_ascent(e)
        print(f'    constrained eps={e:.3f}: theta = {tuple(round(float(x), 2) for x in th)}  dNC = {pr.tab[th][2]:.4f}  L_mass = {pr.tab[th][0]:.4f}'
              f' | dual ascent: theta = {tuple(round(float(x), 2) for x in thd)}, lambda = {lam:.2f}, dNC = {pr.tab[thd][2]:.4f}, S = {pr.tab[thd][1]:.4f}')
    return opt

def main():
    print('== W4(a): one shared parameter, deterrence threshold a/(1+a)')
    for a in (2., 3., 4., 6.):
        g, sig, tgt, tie = w4(a)
        report(f'W4(a={a:g})', Problem(g, sig, tgt, tie, grid=401))
    print('== W5: two shared parameters, nested entry K1 > K2, competing constraint E on p0, mixing rows A, C')
    g, sig, tgt, tie = w5()
    pr = Problem(g, sig, tgt, tie, grid=51); o1 = report('W5 (ranges r1)', pr)
    print('== W5 with changed ranges (chance shifts toward K and E) and changed a1: warm-started dual vs fresh')
    g2, sig2, tgt2, tie2 = w5(cA=.15, cK=.45, cC=.15, cE=.25, a1=1.)
    pr2 = Problem(g2, sig2, tgt2, tie2, grid=51); o2 = report('W5 (ranges r2)', pr2)
    smin = min(pr.tab[p][1] for p in pr.pts); e = smin + .02
    th1, lam1, _ = pr.dual_ascent(e)
    smin2 = min(pr2.tab[p][1] for p in pr2.pts); e2 = smin2 + .02
    thw, lamw, hw = pr2.dual_ascent(e2, lam0=lam1, iters=15)
    thf, lamf, hf = pr2.dual_ascent(e2, lam0=0., iters=15)
    print(f'    r1 constrained fit {tuple(round(float(x), 2) for x in th1)} reused under r2: dNC = {pr2.tab[th1][2]:.4f}, S_str = {pr2.tab[th1][1]:.4f} (eps2 = {e2:.4f})')
    print(f'    15 dual steps under r2: warm (lambda0 = {lam1:.2f}) -> dNC {pr2.tab[thw][2]:.4f}, S {pr2.tab[thw][1]:.4f};'
          f' cold -> dNC {pr2.tab[thf][2]:.4f}, S {pr2.tab[thf][1]:.4f}')
    # active set via subgradient coefficients
    f = fit_profile(sig, tie, o1)
    val, coef = s_str(g, sig, f, with_active=True)
    act = {k: round(v, 3) for k, v in coef.items() if v > 0}
    print(f'    W5 active set at the r1 optimum (rows with positive coefficient for the maximizing rival plan): {act}')

if __name__ == '__main__':
    main()
