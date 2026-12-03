# SPDX-License-Identifier: BSL-1.0
"""Track 1: unified strategic optimizer (docs/c5-unified-optimizer.md).

Variants (alternating seat 0 then seat 1 unless stated; #88 recurrence; alpha 2.3, gamma 5):
  sim   : simultaneous PDCFR+
  alt   : alternating PDCFR+ (raw prediction)
  H     : half prediction at both seats (#88 Phase C)
  B     : seat-0 budget sum w J >= 0, candidates raw -> half -> mono (#88 Phase C)
  BH    : H at both seats + seat-0 budget, candidates half -> mono   (this note's definition of 'BH')
  R     : realized guard (alternate iff budget stays >= 0, else simultaneous round), raw prediction
  B+R   : B's candidate selection, then the realized guard on the selected candidate
Options: played proposals (every 17 rounds, seat 0), carried state (start at t0 with arbitrary R, Z).
Work accounting (EFG-equivalent units, as #88 Phase C c3_engine): 3 per half-round (forward, evaluate,
realization); B/BH: +1 per candidate tried; R: +1 per fallback (the candidate forward is wasted; seat 1's
forward at x_t is cached from seat 0's half-round).
Accumulation: seat 1's iterate y_t and the seat-0 iterate it faced x_{s(t)}, both with w_t (realized note).
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_cross import G2, B_STATES, GAMMA

ALPHA = 2.3
def disc(p): return 0. if p <= 0 else p**ALPHA / (p**ALPHA + 1.)

def mono_lambda(b, g):
    """From #88 research/pdcfr_audit/phaseC/safeguards.py (copied verbatim in logic)."""
    f = lambda lam: g @ np.maximum(0., b + lam * g)
    if f(1.) >= 0: return 1.
    bps = sorted(set([1.] + [(-b[a] / g[a]) for a in range(len(g)) if g[a] < 0 and -b[a] / g[a] > 1.]))
    bps.append(np.inf)
    for lo, hi in zip(bps[:-1], bps[1:]):
        act = (b + (lo + (1e-12 if np.isfinite(hi) else 1.)) * g) > 0
        if np.isinf(hi): act = (g > 0) | ((g == 0) & (b > 0))
        c0 = g[act] @ b[act]; c1 = g[act] @ g[act]
        if c1 > 0:
            lam = -c0 / c1
            if lo - 1e-12 <= lam <= hi: return max(lam, lo)
        elif c0 >= 0: return lo
    return bps[-2]

def predict(rule, R, g, d):
    b = d * R
    if rule == 'raw': return np.maximum(0., b + g)
    if rule == 'half': return np.maximum(0., b + .5 * d * g)
    return np.maximum(0., b + mono_lambda(b, g) * g)

def rm(z, fallback):
    s = z.sum(); return z / s if s > 0 else fallback

# =================================================================================================
def bilinear(A, work_budget, variant, proposals=False, carried=False, seed=0):
    rng = np.random.default_rng(seed); n, m = A.shape
    R0 = np.zeros(n); R1 = np.zeros(m); x = np.full(n, 1. / n); y = np.full(m, 1. / m); t0 = 0
    if carried:                                   # arbitrary admissible carried state at t0 = 50
        t0 = 50; R0 = rng.uniform(0, 3, n) * (rng.uniform(size=n) < .5); R1 = rng.uniform(0, 3, m)
        x = rng.dirichlet(np.ones(n)); y = rng.dirichlet(np.ones(m))
    W = 0.; xb = np.zeros(n); yb = np.zeros(m); Gx = np.zeros(n); Gy = np.zeros(m); Px = Py = 0.
    budget = 0.; work = 0; t = t0; st = dict(alt=0, fall=0, pred_rej=0, zero_mass=0, fall_first=0, fall_second=0)
    base0 = 'half' if variant in ('H', 'BH') else 'raw'; base1 = base0
    while work < work_budget:
        t += 1; w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        q = A @ y; g = q - x @ q
        R0 = np.maximum(0, dp * R0 + g); work += 3
        if variant in ('B', 'B+R'): cands = ['raw', 'half', 'mono']
        elif variant == 'BH': cands = ['half', 'mono']
        else: cands = [base0]
        for i, rule in enumerate(cands):
            Z = predict(rule, R0, g, dc); xn = rm(Z, x); work += 1 if variant in ('B', 'BH', 'B+R') else 0
            if Z.sum() == 0: st['zero_mass'] += 1
            J = float(xn @ g)
            if variant in ('B', 'BH', 'B+R') and budget + w * J < -1e-12 * (1 + abs(budget)) and rule != 'mono':
                st['pred_rej'] += 1; continue
            break
        if proposals and t % 17 == 0:
            v = np.zeros(n); v[rng.integers(n)] = 1.; xn = .7 * xn + .3 * v; J = float(xn @ g)
        if variant == 'sim': alt = False
        elif variant in ('R', 'B+R'): alt = budget + w * J >= 0
        else: alt = True
        if alt:
            budget += w * J; st['alt'] += 1
        elif variant != 'sim':
            st['fall'] += 1; work += 1
            st['fall_first' if work < work_budget / 2 else 'fall_second'] += 1
        xf = xn if alt else x
        qy = -(xf @ A); gy = qy - y @ qy
        R1 = np.maximum(0, dp * R1 + gy); Zy = predict(base1, R1, gy, dc); yn = rm(Zy, y); work += 3
        Gx += w * q; Px += w * float(x @ q); Gy += w * qy; Py += w * float(y @ qy)
        xb += w * xf; yb += w * y
        x, y = xn, yn
    nc = float((A @ (yb / W)).max() - ((xb / W) @ A).min())
    Rx = float(Gx.max() - Px); Ry = float(Gy.max() - Py)
    st.update(NC=nc, rounds=t - t0, budget=budget / W, regret_cert=(Rx + Ry) / W, cert=(Rx + Ry - budget) / W)
    return st

# =================================================================================================
def trunk(g, work_budget, variant):
    p0 = np.full((2, 2), .5); p1 = np.full((2, 2, 2), .5); R0 = np.zeros((2, 2)); R1 = np.zeros((2, 2, 2))
    N0 = np.zeros((2, 2)); N1 = np.zeros((2, 2, 2)); NY = {b: np.zeros((2, 2)) for b in B_STATES}
    NZ = {b: np.zeros((2, 2, 2)) for b in B_STATES}; W = 0.; budget = 0.; work = 0; t = 0
    st = dict(alt=0, fall=0, pred_rej=0, fall_first=0, fall_second=0, lin_wrong=0)
    while work < work_budget:
        t += 1; w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        x0 = {b: p0[:, b[0]] for b in B_STATES}; x1 = {b: p1[:, b[0], b[1]] for b in B_STATES}
        A = {b: g.solve(b, x0[b], x1[b]) for b in B_STATES}; work += 4          # 4 solves
        v0 = {b: g.B0(b, x1[b], A[b][1]) for b in B_STATES}; work += 1          # seat-0 BR pass
        Q0 = np.array([[sum(v0[(a1, a2)][X] for a2 in (0, 1)) for a1 in (0, 1)] for X in (0, 1)])
        a_t = float((p0 * Q0).sum()); g0 = Q0 - (p0 * Q0).sum(1, keepdims=True)
        R0 = np.maximum(0, dp * R0 + g0)
        cands = ['raw', 'half', 'mono'] if variant in ('B', 'B+R') else ['raw']
        for rule in cands:
            p0n = np.array([rm(predict(rule, R0[X], g0[X], dc), p0[X]) for X in (0, 1)])
            J0 = float(((p0n - p0) * Q0).sum())
            if variant in ('B', 'B+R') and budget + w * J0 < 0 and rule != 'mono':
                st['pred_rej'] += 1; continue
            break
        def seat1(pf):
            xf = {b: pf[:, b[0]] for b in B_STATES}
            v1 = {b: g.B1(b, xf[b], A[b][0]) for b in B_STATES}
            Q1 = np.array([[[v1[(a1, a2)][Y] for a2 in (0, 1)] for a1 in (0, 1)] for Y in (0, 1)])
            return Q1, -float((p1 * Q1).sum())
        if variant == 'sim':
            Q1, b_t = seat1(p0); work += 1; alt = False
        else:
            Q1a, b_alt = seat1(p0n); work += 1; r = b_alt - a_t
            st['lin_wrong'] += (J0 > 0) and (r < -1e-12)
            if variant == 'B':                        # B guards the linearized J0 only
                ok = True; inc = J0
            elif variant in ('R', 'B+R'):
                ok = budget + w * r >= 0; inc = r
            else:
                ok = True; inc = r
            if ok:
                alt = True; Q1, b_t = Q1a, b_alt; budget += w * inc; st['alt'] += 1
            else:
                alt = False; Q1, b_t = seat1(p0); work += 1; st['fall'] += 1
                st['fall_first' if work < work_budget / 2 else 'fall_second'] += 1
        pf = p0n if alt else p0
        N0 += w * pf; N1 += w * p1
        for b in B_STATES:
            NY[b] += w * pf[:, b[0]][:, None] * A[b][0]; NZ[b] += w * x1[b][:, None, None] * A[b][1]
        g1 = Q1 - (p1 * Q1).sum(2, keepdims=True)
        R1 = np.maximum(0, dp * R1 + g1)
        p1n = np.array([[rm(predict('raw', R1[Y, a1], g1[Y, a1], dc), p1[Y, a1]) for a1 in (0, 1)] for Y in (0, 1)])
        p0, p1 = p0n, p1n
    Pd0 = N0 / N0.sum(1, keepdims=True); Pd1 = N1 / N1.sum(2, keepdims=True)
    Yd = {b: np.where(NY[b].sum(1, keepdims=True) > 0, NY[b] / np.maximum(NY[b].sum(1, keepdims=True), 1e-300), .5) for b in B_STATES}
    Zd = {b: np.where(NZ[b].sum(2, keepdims=True) > 0, NZ[b] / np.maximum(NZ[b].sum(2, keepdims=True), 1e-300), .5) for b in B_STATES}
    st.update(NC=g.nashconv(Pd0, Pd1, Yd, Zd), rounds=t)
    return st

def games():
    out = []
    for seed, n in ((11, 6), (2, 30)):
        rng = np.random.default_rng(seed); out.append((f'rand{n}x{n}', np.round(rng.uniform(-1, 1, (n, n)), 3)))
    out.append(('rps', np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]])))
    out.append(('biased-rps', np.array([[0., -1, 2], [1, 0, -1], [-2, 1, 0]])))
    out.append(('pennies', np.array([[2., -1], [-1, 1]])))
    out.append(('perturbed', np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]]) + .1 * np.random.default_rng(5).uniform(-1, 1, (3, 3))))
    return out

def main():
    print('== Bilinear, matched work (EFG-equivalent units); NC of the accumulated (seat-1-faced) average')
    for name, A in games():
        for budget in (600, 6000):
            row = []
            for v in ('sim', 'alt', 'H', 'B', 'BH', 'R', 'B+R'):
                s = bilinear(A, budget, v)
                row.append(f'{v}:{s["NC"]:.1e}' + (f'[f{s["fall"]}]' if s['fall'] else '') + (f'[p{s["pred_rej"]}]' if s['pred_rej'] else ''))
            print(f'  {name:10s} work {budget:5d}: ' + '  '.join(row))
    print('  (fN = simultaneous fallbacks of the realized guard, pN = prediction rejections of B/BH)')
    print('== Bilinear with Played proposals (every 17 rounds, 30% random vertex) and with carried state')
    for name, A in games()[:3]:
        for v in ('alt', 'B', 'R', 'B+R'):
            s = bilinear(A, 6000, v, proposals=True); c = bilinear(A, 6000, v, carried=True, seed=4)
            print(f'  {name:10s} {v:4s}: proposals NC {s["NC"]:.1e} (fallbacks {s["fall"]}: {s["fall_first"]}/{s["fall_second"]} first/second half,'
                  f' budget/W {s["budget"]:+.1e}, cert {s["cert"]:.1e})   carried NC {c["NC"]:.1e} (fallbacks {c["fall"]}, zero-mass {c["zero_mass"]})')
    print('== Subgame trunk G2, matched work (units: 1 per exact boundary solve, 1 per BR pass)')
    g = G2()
    for budget in (1200, 3000):
        for v in ('sim', 'alt', 'B', 'R', 'B+R'):
            s = trunk(g, budget, v)
            print(f'  work {budget:5d} {v:4s}: NC {s["NC"]:.3e}  rounds {s["rounds"]:4d}  alternations {s["alt"]:4d}  fallbacks {s["fall"]:3d}'
                  f' ({s["fall_first"]}/{s["fall_second"]})  prediction rejections {s["pred_rej"]:3d}  J0>0 but r<0: {s["lin_wrong"]}')

if __name__ == '__main__':
    main()
