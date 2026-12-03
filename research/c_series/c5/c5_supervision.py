# SPDX-License-Identifier: BSL-1.0
"""Conditioning-aware neural supervision (docs/c5-supervision.md). Exact, numpy only.

1. Inverse-mass sensitivity of normalized conditional targets (tightness of TV <= ||dN||_1 / max(M, M')).
2. Gradient perturbation of a shared linear-softmax model: uniform conditional CE versus mass-weighted
   (realization) CE; the latter is linear in the unnormalized numerators.
3. Parameter perturbation: strongly convex (L2) fit obeys ||d theta|| <= ||d grad|| / mu; a nonconvex
   double-well fit jumps between basins for an arbitrarily small target perturbation.
4. Fixture W4: one shared policy parameter over four rows (A mixed, B deterrence, C tiny own mass,
   D dominated entry); closed-form weighted CE fits for uniform, on-policy reach, counterfactual,
   rival-agnostic (Lemma-1), strategic (cap-filtered) and own-gap weighting; exact NC.
5. Admission metric: rival-agnostic Lemma-1 bound 2U sum_j sum_I pi_c pi_j^sigma TV_I >= NC(fit) - NC(sigma)
   on random Kuhn profile pairs.
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game, kuhn, random_profile

def softmax(z): e = np.exp(z - z.max()); return e / e.sum()

# ---- 1 ------------------------------------------------------------------------------------------
def part1(rng):
    worst = 0.; tight = 0.
    for _ in range(2000):
        k = 3; M = 10 ** rng.uniform(-9, 0); N = M * rng.dirichlet(np.ones(k))
        dN = rng.normal(0, 1, k) * 10 ** rng.uniform(-12, -6); N2 = np.maximum(N + dN, 0); dN = N2 - N
        if N2.sum() <= 0: continue
        tv = .5 * np.abs(N / N.sum() - N2 / N2.sum()).sum()
        b = np.abs(dN).sum() / max(N.sum(), N2.sum())
        worst = max(worst, tv / b); tight = max(tight, tv / b)
    # the LD6 shape: own reach 7.6e-9, absolute numerator change of the same order flips the target
    M = 7.64e-9; N = np.array([M, 0.]); N2 = np.array([1e-10, M])
    tv = .5 * np.abs(N / N.sum() - N2 / N2.sum()).sum()
    print(f'1. max TV / (||dN||_1 / max(M,M\')) over 2000 cases = {worst:.3f} (<= 1);'
          f' own reach 7.6e-9 with ||dN||_1 = {np.abs(N2 - N).sum():.1e}: conditional TV = {tv:.3f}')

# ---- 2 ------------------------------------------------------------------------------------------
def grads(theta, Phi, P, m):
    """sum_I m_I CE(P_I, softmax(Phi_I theta)) gradient (Phi_I: actions x d)."""
    g = np.zeros_like(theta)
    for I in range(len(Phi)):
        q = softmax(Phi[I] @ theta); g += m[I] * Phi[I].T @ (q - P[I])
    return g

def part2(rng):
    nI, k, d = 40, 3, 6
    Phi = rng.normal(0, 1, (nI, k, d)); masses = 10 ** rng.uniform(-9, 0, nI); masses[0] = 7.6e-9
    P = rng.dirichlet(np.ones(k), nI); theta = rng.normal(0, .3, d)
    N = masses[:, None] * P
    # perturb only row 0 (tiny mass): numerator change of size ~ its mass, conditional TV ~ 1
    N2 = N.copy(); N2[0] = np.array([0., 0., masses[0]]); P2 = N2 / N2.sum(1, keepdims=True)
    opn = max(np.linalg.norm(Phi[I], 2) for I in range(nI))
    dU = np.linalg.norm(grads(theta, Phi, P2, np.ones(nI)) - grads(theta, Phi, P, np.ones(nI)))
    dR = np.linalg.norm(grads(theta, Phi, P2, N2.sum(1)) - grads(theta, Phi, P, N.sum(1)))
    gU = np.linalg.norm(grads(theta, Phi, P, np.ones(nI))); gR = np.linalg.norm(grads(theta, Phi, P, N.sum(1)))
    print(f'2. perturb one row of mass 7.6e-9 (conditional TV {0.5 * np.abs(P2[0] - P[0]).sum():.2f}):')
    print(f'   uniform conditional CE: |d grad| = {dU:.3f} (|grad| = {gU:.3f}; bound ||Phi|| sum ||dp||_1 = {opn * np.abs(P2 - P).sum():.3f})')
    print(f'   realization CE:         |d grad| = {dR:.2e} (|grad| = {gR:.3f}; bound 2||Phi|| ||dN||_1 = {2 * opn * np.abs(N2 - N).sum():.2e})')

# ---- 3 ------------------------------------------------------------------------------------------
def fit(Phi, P, m, lam, theta0, steps=3000, lr=.5):
    th = theta0.copy()
    for _ in range(steps):
        th -= lr * (grads(th, Phi, P, m) / m.sum() + lam * th)
    return th

def part3(rng):
    nI, k, d = 12, 3, 4
    Phi = rng.normal(0, 1, (nI, k, d)); m = np.ones(nI); P = rng.dirichlet(np.ones(k), nI)
    P2 = P.copy(); P2[0] = np.roll(P[0], 1)
    lam = .05
    th1 = fit(Phi, P, m, lam, np.zeros(d)); th2 = fit(Phi, P2, m, lam, np.zeros(d))
    dg = np.linalg.norm(grads(th1, Phi, P2, m) - grads(th1, Phi, P, m)) / m.sum()
    print(f'3. strongly convex (L2 mu >= {lam}): |d theta*| = {np.linalg.norm(th2 - th1):.3f} <= |d grad|/mu = {dg / lam:.3f}')
    # nonconvex double well: L(th) = (th^2-1)^2 + 0.1 (p - 1/2) th ; GD from th = 0
    def gd(p):
        th = 0.
        for _ in range(4000): th -= .01 * (4 * th * (th * th - 1) + .1 * (p - .5))
        return th
    for p in (.5 - 1e-3, .5 + 1e-3):
        th = gd(p); print(f'   double well, target p = {p:.3f}: theta* = {th:+.3f}, shared-row policy sigmoid(3 theta) = {1 / (1 + np.exp(-3 * th)):.3f}')

# ---- 4: fixture W4 --------------------------------------------------------------------------------
EPS = 1e-6
def build_w4():
    g = Game()
    # A: P (row A: H,T) then R (row a: h,t), matching pays P +1
    ra_H = g.decide(1, 'a', [g.term(1.), g.term(-1.)]); ra_T = g.decide(1, 'a', [g.term(-1.), g.term(1.)])
    A = g.decide(0, 'A', [ra_H, ra_T])
    # B: R Out/In; In -> P (row B: F, Acc): F pays P +1, Acc pays P -3
    B = g.decide(1, 'b', [g.term(0.), g.decide(0, 'B', [g.term(1.), g.term(-3.)])])
    # C: P (row C0 fixed: Main, Side); Main +1; Side -> P (row C: L, R): L +1, R 0  (no rival)
    C = g.decide(0, 'C0', [g.term(1.), g.decide(0, 'C', [g.term(1.), g.term(0.)])])
    # D: R Out/In; In -> P (row D: act1, act2): act1 pays P +1, act2 pays P +2 (R loses either way)
    D = g.decide(1, 'd', [g.term(0.), g.decide(0, 'D', [g.term(1.), g.term(2.)])])
    g.root = g.chance([(.3, A), (.3, B), (.2, C), (.2, D)])
    return g

def part4():
    g = build_w4(); U = g.U()
    rows = ['A', 'B', 'C', 'D']
    sigR = {(1, 'a'): np.array([.5, .5]), (1, 'b'): np.array([1., 0.]), (1, 'd'): np.array([1., 0.])}
    def prof(pr, tC=1.):
        s = dict(sigR); s[(0, 'C0')] = np.array([1 - EPS, EPS])
        for r in rows: s[(0, r)] = np.array([pr[r], 1 - pr[r]])
        return s
    print('4. Fixture W4: one shared parameter p over rows A,B,C,D (prob of the first action)')
    for tC in (1., .01):
        tgt = {'A': .5, 'B': 1., 'C': tC, 'D': 0.}
        teacher = prof(tgt); nc0 = g.nashconv(teacher)
        own = {'A': 1., 'B': 1., 'C': EPS, 'D': 1.}; ch = {'A': .3, 'B': .3, 'C': .2, 'D': .2}
        riv = {'A': 1., 'B': 0., 'C': 1., 'D': 0.}            # rival on-policy reach (C: no rival)
        gap_own = {'A': 0., 'B': 0., 'C': 1., 'D': 0.}        # own counterfactual action gap at teacher (B, D unreached)
        span = {'A': 2., 'B': 4., 'C': 1., 'D': 1.}           # range of R's payoff over P's actions at the row
        mu = {'A': 0., 'B': .3 * 1., 'C': 0., 'D': .2 * 1.}   # R's entry margin into the row's region (cf units)
        relevant = {r: float(ch[r] * own[r] * span[r] > mu[r]) for r in rows}   # cap filter (Prop. 2.2)
        W = {'uniform': {r: 1. for r in rows},
             'on-policy reach': {r: ch[r] * own[r] * riv[r] for r in rows},
             'counterfactual': {r: ch[r] * riv[r] for r in rows},
             'own-gap x reach': {r: ch[r] * own[r] * riv[r] * gap_own[r] for r in rows},
             'rival-agnostic (Lemma 1)': {r: ch[r] * own[r] for r in rows},
             'strategic (cap-filtered)': {r: ch[r] * own[r] * relevant[r] for r in rows}}
        print(f'   target at C = {tC}  (teacher NC = {nc0:.1e}); weighted-CE fit of the shared p:')
        for name, m in W.items():
            sm = sum(m.values())
            p = sum(m[r] * tgt[r] for r in rows) / sm if sm > 0 else .5
            fitp = prof({r: p for r in rows})
            dnc = g.nashconv(fitp) - nc0
            print(f'     {name:26s} p = {p:.4f}   dNC = {dnc:.4f}')
    tgt = {'A': .5, 'B': 1., 'C': 1., 'D': 0.}; nc0 = g.nashconv(prof(tgt)); worst = np.inf; eq = 0.
    for q in np.linspace(0, 1, 201):
        tv = {r: abs(q - tgt[r]) for r in rows}
        S_L1 = 2 * U * sum(ch[r] * own[r] * tv[r] for r in rows)
        S_span = sum(ch[r] * own[r] * span[r] * tv[r] for r in rows)
        S_str = sum(max(0., ch[r] * own[r] * span[r] * tv[r] - mu[r]) for r in rows)
        dnc = g.nashconv(prof({r: q for r in rows})) - nc0
        worst = min(worst, S_str - dnc, S_span - dnc, S_L1 - dnc); eq = max(eq, abs(S_str - dnc))
        if abs(q - .5) < 1e-9 or abs(q - .75) < 1e-9 or abs(q - .9) < 1e-9:
            print(f'   admission metrics at p = {q:.2f}: Lemma-1 (2U) {S_L1:.3f}, span-weighted {S_span:.3f},'
                  f' margin-aware {S_str:.4f}; exact dNC {dnc:.4f}')
    print(f'   over 201 values of p: min(metric - dNC) = {worst:+.1e} (sound); max |margin-aware - dNC| = {eq:.1e}')
    grid = np.linspace(0, 1, 10001)
    best = min((build_w4().nashconv(prof({r: q for r in rows})), q) for q in grid[::50])
    print(f'   best single shared p (grid): p = {best[1]:.3f}, NC = {best[0]:.4f}')

# ---- 5 ------------------------------------------------------------------------------------------
def reach_own_chance(g, sigma, player):
    out = {}
    def walk(node, r):
        n = g.nodes[node]
        if n[0] == 't': return
        if n[0] == 'c':
            for p, c in n[1]: walk(c, r * p)
            return
        _, pl, key, ch = n
        if pl == player: out[key] = out.get(key, 0.) + r
        for a, c in enumerate(ch): walk(c, r * (sigma[(pl, key)][a] if pl == player else 1.))
    walk(g.root, 1.); return out

def part5(rng):
    g = kuhn(); U = g.U(); worst = 0.; ratio = []
    for _ in range(150):
        s = random_profile(g, rng); s2 = dict(s)
        for k in s:
            if rng.uniform() < .5: s2[k] = rng.dirichlet(np.ones(len(s[k])))
        lhs = g.nashconv(s2) - g.nashconv(s)
        S = 0.; Om = 0.
        for j in (0, 1):
            r = reach_own_chance(g, s, j)
            S += sum(r[k] * .5 * np.abs(s[(j, k)] - s2[(j, k)]).sum() for k in g.infosets(j))
            Om += g.omega(s, s2, j)
        worst = max(worst, lhs - 2 * U * S); ratio.append(Om / S if S > 0 else 1.)
    print(f'5. Kuhn, 150 random pairs: max(dNC - 2U*S_rival-agnostic) = {worst:.2e} (<= 0);'
          f' Omega(Lemma 1)/S median {np.median(ratio):.2f}, min {min(ratio):.2f}')

if __name__ == '__main__':
    rng = np.random.default_rng(2)
    part1(rng); part2(rng); part3(rng); part4(); part5(rng)
