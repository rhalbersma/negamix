# SPDX-License-Identifier: BSL-1.0
"""Follow-ups 2 and 3: trunk incentive caps and nested compositional caps (exact fixtures).

Game S(k): chance deals solver (seat 0) a private type X in {0,1} with prior c. k streets; each street the
solver acts (2 actions, sees X), then the exploiter (seat 1) acts (2 actions, sees only public actions).
Leaves: payoff u[X, public] to the solver, exploiter gets -u. Public node = tuple of actions so far.
Because the exploiter's information sets are exactly the public nodes, its best-response value is a
max-sum recursion on the public tree with counterfactual type weights w_X(p) = c_X * pi_0(X, p):
   V(p, w) = sum_X w_X (-u[X,p])          leaf
           = sum_a V(p+a, w * sigma_a)    solver node
           = max_a V(p+a, w)               exploiter node
Changing only the solver's strategy changes NashConv only through the exploiter's BR term, so
"accept a solver change" <=> "exploiter BR value does not rise above the threshold".
"""
import itertools
import numpy as np
from scipy.optimize import linprog

def envelope(pts, w):
    """Sublinear cap: V(w) <= min { sum_i lam_i V_i : sum_i lam_i w_i = w, lam >= 0 } for any convex,
    positively homogeneous V with V(w_i) <= V_i.  pts must contain the unit type vectors (feasibility)."""
    W = np.array([q[0] for q in pts]).T; c = np.array([q[1] for q in pts])
    r = linprog(c, A_eq=W, b_eq=w, bounds=[(0, None)] * len(pts), method='highs')
    return float(r.fun)

class S:
    def __init__(self, streets=4, seed=7):
        self.k = streets; rng = np.random.default_rng(seed)
        self.c = np.array([.45, .55])
        self.L = 2 * streets
        self.u = {p: np.round(rng.uniform(-1, 1, 2), 3) for p in itertools.product((0, 1), repeat=self.L)}
        self.U = 1.0
        # solver strategy: prob of action 0 at (X, p) for solver nodes (len(p) even)
        self.sig = {p: rng.uniform(.1, .9, 2) for n in range(0, self.L, 2) for p in itertools.product((0, 1), repeat=n)}
        self.visits = 0

    def solver_probs(self, sig, p):
        s0 = sig[p]; return (s0, 1 - s0)

    def V(self, p, w, sig, caps=None, store=None):
        """Exploiter counterfactual BR value at public node p with type weights w.
        caps: dict p -> per-type conditional caps kappa_X(p) (certified regions are not entered)."""
        self.visits += 1
        if caps is not None and p in caps:
            v = envelope(caps[p], w)
        elif len(p) == self.L:
            v = float(w @ -self.u[p])
        elif len(p) % 2 == 0:
            pr = self.solver_probs(sig, p)
            v = sum(self.V(p + (a,), w * pr[a], sig, caps, store) for a in (0, 1))
        else:
            v = max(self.V(p + (a,), w, sig, caps, store) for a in (0, 1))
        if store is not None: store[p] = v
        return v

    def cert(self, p, sig, w0, inner=None, with_w0=True):
        """Certified cap points for region p: (e_X, V(p, e_X)) per type (the per-type conditional BR caps,
        range-free) and optionally (w0, V(p, w0)) at the certification reach.  Valid for every upstream
        reach as long as the solver's strategy inside subtree(p) is unchanged; with inner caps the values
        are upper bounds (monotone max-sum), so the envelope stays an upper bound."""
        pts = [(np.eye(2)[X], self.V(p, np.eye(2)[X], sig, inner)) for X in (0, 1)]
        if with_w0: pts.append((w0, self.V(p, w0, sig, inner)))
        return pts

def pubs(n): return list(itertools.product((0, 1), repeat=n))

# ======================================================================================================
# Follow-up 2: trunk margins
# ======================================================================================================
def weights(g, sig, p):
    w = g.c.copy()
    for i in range(0, len(p), 2):
        q = p[:i]; s0 = sig[q]; w = w * (s0 if p[i] == 0 else 1 - s0)
    return w

def trunk_values(g, sig, F, fv):
    """Max-sum over the trunk (public nodes shorter than F) with frontier values fv[p] (counterfactual)."""
    store = {}
    def rec(p):
        g.visits += 1
        if len(p) == F: v = fv[p]
        elif len(p) % 2 == 0: v = sum(rec(p + (a,)) for a in (0, 1))
        else: v = max(rec(p + (a,)) for a in (0, 1))
        store[p] = v; return v
    rec(()); return store

def margins(store, F):
    """mu_p = sum over exploiter ancestors q of p of (V_q - V_{q.a_p}). One top-down pass."""
    mu = {(): 0.}
    for n in range(1, F + 1):
        for p in pubs(n):
            q = p[:-1]
            mu[p] = mu[q] + ((store[q] - store[p]) if len(q) % 2 == 1 else 0.)
    return {p: mu[p] for p in pubs(F)}

def allocate(store, F, eps, lam):
    """Budget allocation: slack s_root = eps; exploiter node: child gets s + gap; solver node: child gets lam*s."""
    s = {(): eps}
    for n in range(1, F + 1):
        for p in pubs(n):
            q = p[:-1]
            s[p] = s[q] + (store[q] - store[p]) if len(q) % 2 == 1 else lam[q][p[-1]] * s[q]
    return {p: s[p] for p in pubs(F)}

def followup2(g):
    F = 4                                           # trunk = streets 1-2, frontier at public length 4
    fr = pubs(F)
    fv = {p: g.V(p, weights(g, g.sig, p), g.sig) for p in fr}
    st = trunk_values(g, g.sig, F, fv); V0 = st[()]; mu = margins(st, F)
    print('== Follow-up 2: trunk margins on S(4), trunk = 2 streets, 16 frontier regions')
    print(f'  exploiter BR value V = {V0:.5f}; margins (sorted): ' + ' '.join(f'{m:.3f}' for m in sorted(mu.values())))
    # (i) single-frontier exactness: V(fv + delta e_p) = V + [delta - mu_p]_+
    rng = np.random.default_rng(1); worst = 0.; bad = 0
    for p in fr:
        for d in rng.uniform(0, 1.5, 20):
            f2 = dict(fv); f2[p] += d
            got = trunk_values(g, g.sig, F, f2)[()] - V0
            worst = max(worst, abs(got - max(0., d - mu[p])))
        for d in rng.uniform(-1.5, 0, 20):
            f2 = dict(fv); f2[p] += d
            got = trunk_values(g, g.sig, F, f2)[()] - V0
            bad += not (d - 1e-12 <= got <= 1e-12)
    print(f'  (i) single region, delta >= 0: max |dV - [delta-mu]_+| over 320 cases = {worst:.2e} (exact);'
          f' delta < 0: {bad}/320 outside [delta, 0]')
    # (ii) super-additivity: two regions under a common solver node below a non-chosen exploiter action
    best = None
    for p in fr:
        for p2 in fr:
            if p < p2 and mu[p] > 1e-3 and mu[p2] > 1e-3:
                # deepest common ancestor
                j = 0
                while p[j] == p2[j]: j += 1
                if j % 2 == 0:                      # split at a solver node
                    d1, d2 = .6 * mu[p], .6 * mu[p2]
                    f2 = dict(fv); f2[p] += d1; f2[p2] += d2
                    inc = trunk_values(g, g.sig, F, f2)[()] - V0
                    if best is None or inc > best[0]: best = (inc, p, p2, d1, d2)
    inc, p, p2, d1, d2 = best
    print(f'  (ii) regions {p} and {p2} split at a solver node: delta = 0.6 mu each (each alone: dV = 0),'
          f' jointly dV = {inc:.4f} > 0')
    # (iii) allocation theorem: delta_p <= s_p for all p  =>  dV <= eps
    worst = -np.inf
    for trial in range(2000):
        eps = rng.uniform(0, .05)
        lam = {q: (lambda a: (a, 1 - a))(rng.uniform()) for n in range(0, F, 2) for q in pubs(n)}
        s = allocate(st, F, eps, lam)
        f2 = {p: fv[p] + rng.uniform(-.3, 1.) * s[p] if rng.uniform() < .2 else fv[p] + s[p] for p in fr}
        worst = max(worst, trunk_values(g, g.sig, F, f2)[()] - V0 - eps)
    print(f'  (iii) allocated slacks, 2000 random allocations/perturbations: max(dV - eps) = {worst:.2e} (<= 0)')
    # (iv) changing solver trunk strategy: margin drift vs Lipschitz bound 2U sum_{p under q1} ||dw(p)||_1
    worst_ratio = 0.; flips = 0
    for trial in range(300):
        eta = rng.uniform(0, .2)
        sig2 = dict(g.sig)
        for q in [q for n in (0, 2) for q in pubs(n)]:
            sig2[q] = np.clip(g.sig[q] + rng.uniform(-eta, eta, 2), .01, .99)
        fv2 = {p: g.V(p, weights(g, sig2, p), sig2) for p in fr}
        mu2 = margins(trunk_values(g, sig2, F, fv2), F)
        for p in fr:
            q1 = p[:1]                                  # top exploiter ancestor (public length 1)
            dw = sum(np.abs(weights(g, sig2, r) - weights(g, g.sig, r)).sum() for r in fr if r[:1] == q1)
            bound = 2 * g.U * dw
            if bound > 0: worst_ratio = max(worst_ratio, abs(mu2[p] - mu[p]) / bound)
            if (mu[p] > 0.05) and (mu2[p] < .5 * mu[p]): flips += 1
    print(f'  (iv) trunk change: max |d mu| / (2U sum ||dw||_1) = {worst_ratio:.3f} (<= 1);'
          f' {flips} (trial, region) pairs where a margin halved -> a cap at the old trunk would be stale')
    g.visits = 0; trunk_values(g, g.sig, F, fv); tv = g.visits
    g.visits = 0; g.V((), g.c, g.sig); full = g.visits
    print(f'  cost: margins for all 16 regions = one trunk pass ({tv} public nodes, given frontier values) +'
          f' one top-down pass; full BR traversal = {full} public nodes')
    return st, mu

# ======================================================================================================
# Follow-up 3: nested compositional caps
# ======================================================================================================
def followup3(g):
    print('== Follow-up 3: nested regions R0 (root) > R1 (after street 1 = (0,1)) > R2 (street 3-4 subtrees) > R3 (street 4)')
    R1 = (0, 1)
    # Certification (done earlier, cost recorded separately): R3 caps at public length 6, then R2 caps at
    # public length 4 computed compositionally from R3 caps.
    def certify(with_w0):
        c3 = {p: g.cert(p, g.sig, weights(g, g.sig, p), None, with_w0) for p in pubs(6)}
        c2 = {p: g.cert(p, g.sig, weights(g, g.sig, p), c3, with_w0) for p in pubs(4)}
        return c2
    g.visits = 0; caps_env = certify(True); cert_cost = g.visits
    caps_typ = certify(False)
    # soundness of nested envelope caps: compare with the exact BR value of R2 regions at random reaches
    rng = np.random.default_rng(9); lo = np.inf; hi = 0.
    for p in pubs(4):
        for _ in range(20):
            w = rng.uniform(0, 1, 2) * g.c
            d = envelope(caps_env[p], w) - g.V(p, w, g.sig); lo = min(lo, d); hi = max(hi, d)
    print(f'  certification (R3 caps, then R2 caps from R3 caps): {cert_cost} node visits;'
          f' R2 envelope cap - exact BR value over random reaches in [{lo:.1e}, {hi:.3f}] (>= 0: sound)')
    store = {}; g.visits = 0; Vold = g.V((), g.c, g.sig, store=store); full_old = g.visits
    for label, caps in (('per-type caps only', caps_typ), ('sublinear envelope (per-type + certification reach)', caps_env)):
        capsR1 = {p: caps[p] for p in pubs(4) if p[:2] == R1}
        res = {'accept': 0, 'reject-unsafe': 0, 'reject-conservative': 0}; ex = {}
        rng = np.random.default_rng(5); viol = 0; vis_inc = vis_full = 0; unsafe_acc = 0
        eps = 0.002; n = 400
        for trial in range(n):
            sig2 = dict(g.sig)
            t = rng.uniform(0, 1); tgt = rng.uniform(0, 1, 2)
            sig2[R1] = (1 - t) * g.sig[R1] + t * tgt          # solver's street-2 strategy inside R1 only
            g.visits = 0; Vtrue = g.V((), g.c, sig2); vis_full += g.visits
            g.visits = 0
            v = g.V(R1, weights(g, sig2, R1), sig2, capsR1)    # stops at certified R2 roots
            p = R1
            while p:                                            # recombine with stored sibling values
                q = p[:-1]; sib = store[q + (1 - p[-1],)]
                v = v + sib if len(q) % 2 == 0 else max(v, sib); g.visits += 1; p = q
            Vhat = v; vis_inc += g.visits
            viol += Vtrue > Vhat + 1e-9
            if Vhat <= Vold + eps: k = 'accept'; unsafe_acc += Vtrue > Vold + eps
            elif Vtrue > Vold + eps: k = 'reject-unsafe'
            else: k = 'reject-conservative'
            res[k] += 1; ex.setdefault(k, (t, Vtrue - Vold, Vhat - Vold))
        print(f'  [{label}] V_old = {Vold:.5f}, eps = {eps}, 400 random changes of the solver strategy at R1:')
        print(f'    soundness violations (V_true > V_cap): {viol}; unsafe acceptances: {unsafe_acc}')
        for k in res:
            e = f'   e.g. t={ex[k][0]:.2f}: V_true-V_old={ex[k][1]:+.4f}, V_cap-V_old={ex[k][2]:+.4f}' if k in ex else ''
            print(f'    {k:20s} {res[k]:4d}{e}')
        print(f'    node visits per decision: cap-based {vis_inc / n:.0f} (incl. LP cap evaluations at 4 R2 roots), full {vis_full / n:.0f}')

if __name__ == '__main__':
    g = S()
    followup2(g)
    followup3(g)
