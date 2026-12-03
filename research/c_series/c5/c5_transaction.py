# SPDX-License-Identifier: BSL-1.0
"""Compositional search transactions (docs/c5-search-transactions.md). Exact, numpy + c5_shift.Game.

Nested game N(u): chance deals P (seat 0) a type X in {0,1} (1/2 each).
  trunk:  P row A_X: Check (terminal u[X,'chk']) or Bet (public)
  K1   :  R row r1 (sees Bet): Fold (terminal u[X,'fold']) or Call
          P row B_X: U or D (public)
  K2_b :  R row r2_b (sees b, not X): l or r -> terminal u[X,b,c]
Regions K1 (public state after Bet) and K2_U, K2_D (after Bet, Call, b) are information-closed.
Interfaces (per player, per entry type, counterfactual units):
  R side: typed BR value of R (one R type) as a sublinear function of P-entry weights w(X) = pi_c pi_P(X)
  P side: typed BR value of P per type X as a function of the R-entry weight (linear in it, fixed R policy)
Transaction certificate: BR_P + BR_R computed by the trunk max-sum over region interfaces evaluated at the NEW
entry weights, recomputing only changed regions; unchanged regions use stored envelopes.
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game

P, R = 0, 1
BS = ('U', 'D')

class N:
    def __init__(self, u): self.u = u                      # dict: (X,'chk'), (X,'fold'), (X,b,c)
    def game(self):
        g = Game(); kids = []
        for X in (0, 1):
            k2 = [g.decide(R, f'r2{b}', [g.term(self.u[(X, b, c)]) for c in 'lr']) for b in BS]
            BX = g.decide(P, f'B{X}', k2)
            r1 = g.decide(R, 'r1', [g.term(self.u[(X, 'fold')]), BX])
            kids.append((.5, g.decide(P, f'A{X}', [g.term(self.u[(X, 'chk')]), r1])))
        g.root = g.chance(kids); return g
    @staticmethod
    def profile(s):
        """s: dict with keys A0,A1 (prob Bet), B0,B1 (prob U), r1 (prob Call), r2U, r2D (prob l)"""
        out = {}
        for X in (0, 1):
            out[(P, f'A{X}')] = np.array([1 - s[f'A{X}'], s[f'A{X}']])
            out[(P, f'B{X}')] = np.array([s[f'B{X}'], 1 - s[f'B{X}']])
        out[(R, 'r1')] = np.array([1 - s['r1'], s['r1']])
        for b in BS: out[(R, f'r2{b}')] = np.array([s[f'r2{b}'], 1 - s[f'r2{b}']])
        return out
    def nc(self, s): return self.game().nashconv(self.profile(s))

    # ---------------- interfaces (exact) ----------------
    def K2_R(self, b, w, s):            # R's BR value in K2_b vs fixed P (P has no row inside), weights w[X]
        return max(sum(w[X] * -self.u[(X, b, c)] for X in (0, 1)) for c in 'lr')
    def K2_P(self, b, X, wr, s):        # P type X value in K2_b vs fixed R policy (no P choice inside), R weight wr
        pl = s[f'r2{b}']; return wr * (pl * self.u[(X, b, 'l')] + (1 - pl) * self.u[(X, b, 'r')])
    def K1_R(self, w, s, k2=None):      # R's BR in K1: fold vs call (then K2 interfaces at weights w*sigma_P(b))
        k2 = k2 or (lambda b, ww: self.K2_R(b, ww, s))
        fold = sum(w[X] * -self.u[(X, 'fold')] for X in (0, 1))
        call = sum(k2(b, np.array([w[X] * (s[f'B{X}'] if b == 'U' else 1 - s[f'B{X}']) for X in (0, 1)])) for b in BS)
        return max(fold, call)
    def K1_P(self, X, wr, s, k2p=None): # P type X BR in K1 vs fixed R: choose b after Call
        k2p = k2p or (lambda b, X, ww: self.K2_P(b, X, ww, s))
        pc = s['r1']
        return wr * (1 - pc) * self.u[(X, 'fold')] + max(k2p(b, X, wr * pc) for b in BS)
    def trunk(self, s, k1r=None, k1p=None):
        """BR_R(sigma_P) + BR_P(sigma_R) by the trunk pass over K1 interfaces at the current entry weights"""
        k1r = k1r or (lambda w: self.K1_R(w, s)); k1p = k1p or (lambda X, wr: self.K1_P(X, wr, s))
        w = np.array([.5 * s[f'A{X}'] for X in (0, 1)])
        brR = sum(.5 * (1 - s[f'A{X}']) * -self.u[(X, 'chk')] for X in (0, 1)) + k1r(w)
        brP = sum(max(.5 * self.u[(X, 'chk')], k1p(X, .5)) for X in (0, 1))
        return brR + brP

# ---------------- envelopes (fixed-policy, sublinear in w) ----------------
class Env:
    """sublinear envelope from per-type caps kappa_X = V(e_X) and a certification point (w0, V(w0))"""
    def __init__(self, V, w0, delta=0.):
        self.k = np.array([V(np.eye(2)[X]) + delta for X in (0, 1)]); self.w0 = np.asarray(w0, float); self.V0 = V(self.w0) + delta * self.w0.sum()
    def __call__(self, w):
        w = np.asarray(w, float); pos = self.w0 > 0
        lam = min(w[pos] / self.w0[pos]) if pos.any() else 0.
        return float(w @ self.k - lam * (self.w0 @ self.k - self.V0))

def rand_s(rng): return {k: rng.uniform() for k in ('A0', 'A1', 'B0', 'B1', 'r1', 'r2U', 'r2D')}

def main():
    rng = np.random.default_rng(3)
    # ---- 1. exactness of the decomposition (closure) ----
    worst = 0.
    for _ in range(300):
        u = {k: rng.uniform(-2, 2) for k in itertools.chain(((X, 'chk') for X in (0, 1)), ((X, 'fold') for X in (0, 1)),
                                                           ((X, b, c) for X in (0, 1) for b in BS for c in 'lr'))}
        n = N(u); s = rand_s(rng)
        worst = max(worst, abs(n.trunk(s) - n.nc(s)))
    print(f'1. trunk pass over exact region interfaces = full-game NashConv: max |diff| over 300 random games/profiles = {worst:.1e}')

    # ---- 2. joint-improvement transaction certified from interfaces ----
    found = None
    for trial in range(20000):
        u = {k: round(rng.uniform(-2, 2), 1) for k in itertools.chain(((X, 'chk') for X in (0, 1)), ((X, 'fold') for X in (0, 1)),
                                                                     ((X, b, c) for X in (0, 1) for b in BS for c in 'lr'))}
        n = N(u); s = rand_s(rng)
        pre = {'A0': rng.uniform(), 'A1': rng.uniform()}; con = {'B0': rng.uniform(), 'B1': rng.uniform()}
        s_pre, s_con, s_joint = {**s, **pre}, {**s, **con}, {**s, **pre, **con}
        n0, na, nb, nj = n.nc(s), n.nc(s_pre), n.nc(s_con), n.nc(s_joint)
        if na > n0 + .05 and nb > n0 + .05 and nj < n0 - .05:
            found = (n, s, s_pre, s_con, s_joint, n0, na, nb, nj); break
    n, s, s_pre, s_con, s_joint, n0, na, nb, nj = found
    print(f'2. joint-improvement instance (trial {trial}): NC teacher {n0:.3f}, prefix only {na:.3f}, continuation only {nb:.3f}, joint {nj:.3f}')
    # certified at the teacher: envelopes of K1 (R side) and K2 (R side) at teacher entry weights; P side per unit values
    w_t = np.array([.5 * s['A0'], .5 * s['A1']])
    envK1 = Env(lambda w: n.K1_R(w, s), w_t)
    w2 = {b: np.array([w_t[X] * (s[f'B{X}'] if b == 'U' else 1 - s[f'B{X}']) for X in (0, 1)]) for b in BS}
    envK2 = {b: Env(lambda w, b=b: n.K2_R(b, w, s), w2[b]) for b in BS}
    sizes = dict(trunk=2 * 1 + 1, K1=2 * 2, K2=2 * 2)           # decision nodes per region (P and R rows)
    def cert(sn, k1_changed, label):
        if k1_changed:   # re-evaluate K1 using stored K2 envelopes (K2 unchanged): nested repair without entering K2
            k1r = lambda w: n.K1_R(w, sn, k2=lambda b, ww: envK2[b](ww)); cost = sizes['trunk'] + sizes['K1']
        else:            # K1 unchanged: stored envelope at the NEW entry weights
            k1r = envK1; cost = sizes['trunk']
        bound = n.trunk(sn, k1r=k1r) - n.trunk(s)         # P side exact here (R's policy unchanged)
        exact = n.nc(sn) - n0
        print(f'   {label:18s} certified dNC <= {bound:+.3f}   exact {exact:+.3f}   decision nodes traversed {cost} of {sizes["trunk"] + sizes["K1"] + 2 * sizes["K2"]}')
        return bound
    cert(s_pre, False, 'prefix only'); cert(s_con, True, 'continuation only'); b_joint = cert(s_joint, True, 'joint')
    print(f'   joint transaction accepted at budget dNC <= 0: {b_joint <= 0}; intermediate states never deployed')
    # ---- 3. unsound reuse (omitted assumptions) ----
    viol_a = viol_d = 0; n_cases = 0
    for _ in range(2000):
        u = {k: rng.uniform(-2, 2) for k in itertools.chain(((X, 'chk') for X in (0, 1)), ((X, 'fold') for X in (0, 1)),
                                                           ((X, b, c) for X in (0, 1) for b in BS for c in 'lr'))}
        n2 = N(u); s1 = rand_s(rng); s2 = {**s1, 'A0': rng.uniform(), 'A1': rng.uniform(), 'B0': rng.uniform(), 'B1': rng.uniform()}
        w1 = np.array([.5 * s1['A0'], .5 * s1['A1']]); env = Env(lambda w: n2.K1_R(w, s1), w1)
        ex = n2.trunk(s2) ; n_cases += 1
        viol_a += n2.trunk(s2, k1r=env) < ex - 1e-9                                   # (a) envelope after internal change
        stale = n2.K1_R(w1, s1)
        viol_d += n2.trunk({**s1, 'A0': s2['A0'], 'A1': s2['A1']}, k1r=lambda w: stale) < n2.trunk({**s1, 'A0': s2['A0'], 'A1': s2['A1']}) - 1e-9   # (d) stale value
    print(f'3. omitted assumptions: (a) envelope reused after an internal change underestimates in {viol_a}/{n_cases};'
          f' (d) stale interface value at old entry weights underestimates in {viol_d}/{n_cases}')
    # ---- 4. composition error is additive (plan-weighted) ----
    worst_ratio = 0.
    for _ in range(500):
        u = {k: rng.uniform(-2, 2) for k in itertools.chain(((X, 'chk') for X in (0, 1)), ((X, 'fold') for X in (0, 1)),
                                                           ((X, b, c) for X in (0, 1) for b in BS for c in 'lr'))}
        n3 = N(u); s3 = rand_s(rng); d1, d2 = rng.uniform(0, .5, 2)              # per-unit-mass excess at K1 and K2
        k2 = lambda b, ww: n3.K2_R(b, ww, s3) + d2 * ww.sum()
        k1r = lambda w: n3.K1_R(w, s3, k2=k2) + d1 * w.sum()
        excess = n3.trunk(s3, k1r=k1r) - n3.trunk(s3)
        mass = .5 * (s3['A0'] + s3['A1'])                                           # R-side mass entering K1
        worst_ratio = max(worst_ratio, excess / (mass * (d1 + d2)) if mass > 0 else 0)
    print(f'4. nested excess: max excess / (entry mass x (d_K1 + d_K2)) = {worst_ratio:.3f} (<= 1: additive over levels, no amplification)')
    # ---- 5. iterative deepening: trivial caps -> K1 expanded -> full; certified bound for a fixed deployed profile ----
    n4, s4 = found[0], found[1]
    U = max(abs(v) for v in n4.u.values())
    triv = lambda w: U * np.asarray(w).sum()                                       # depth-0 cap (sound, loose)
    trivP = lambda X, wr: U * wr
    b0 = n4.trunk(s4, k1r=triv, k1p=trivP)
    b1 = n4.trunk(s4, k1r=lambda w: n4.K1_R(w, s4, k2=lambda b, ww: U * ww.sum()), k1p=lambda X, wr: n4.K1_P(X, wr, s4, k2p=lambda b, X, ww: U * ww))
    b2 = n4.trunk(s4)
    print(f'5. certified NC bound of a fixed deployed profile as depth grows: depth0 {b0:.3f} >= depth1 {b1:.3f} >= depth2 {b2:.3f} (= exact {n4.nc(s4):.3f})')
    # unbalanced: expand only the K2 child with positive sensitivity (R's capped BR plan enters it)
    sens = {}
    for b in BS:
        k2 = lambda bb, ww, b=b: n4.K2_R(bb, ww, s4) if bb != b else U * ww.sum()
        k2p = lambda bb, X, ww, b=b: n4.K2_P(bb, X, ww, s4) if bb != b else U * ww
        sens[b] = n4.trunk(s4, k1r=lambda w: n4.K1_R(w, s4, k2=k2), k1p=lambda X, wr: n4.K1_P(X, wr, s4, k2p=k2p)) - b2
    print(f'   unbalanced: leaving K2_U at a trivial cap costs {sens["U"]:+.3f}, K2_D {sens["D"]:+.3f}')
    # margins: largest per-unit-mass looseness a reduced region can carry at zero certificate cost (LMR condition)
    marg_stats = []
    for _ in range(400):
        u = {k: rng.uniform(-2, 2) for k in itertools.chain(((X, 'chk') for X in (0, 1)), ((X, 'fold') for X in (0, 1)),
                                                           ((X, b, c) for X in (0, 1) for b in BS for c in 'lr'))}
        n5 = N(u); s5 = rand_s(rng); base = n5.trunk(s5); row = []
        for b in BS:
            def cost(dl, b=b):
                k2 = lambda bb, ww: n5.K2_R(bb, ww, s5) + (dl * ww.sum() if bb == b else 0.)
                return n5.trunk(s5, k1r=lambda w: n5.K1_R(w, s5, k2=k2)) - base
            lo, hi = 0., 8.
            if cost(hi) <= 1e-12: row.append(hi); continue
            for _ in range(40):
                mid = (lo + hi) / 2
                if cost(mid) <= 1e-12: lo = mid
                else: hi = mid
            row.append(lo)
        marg_stats.append(row)
    m = np.array(marg_stats)
    print(f'   R-side margins of K2_U/K2_D (per unit mass looseness absorbed at zero cost), 400 random instances:'
          f' zero in {np.mean(m == 0) * 100:.0f}% of regions, positive in {np.mean(m > 0) * 100:.0f}% (median positive {np.median(m[m > 0]):.2f})')
    print('   -> a reduced region with looseness <= its margin needs no re-search; looseness > margin is the re-search trigger')
    # ---- 6. perfect-information reduction: alpha-beta = interval certificate ----
    pi_check(rng)

def pi_check(rng, depth=8, trials=200):
    worst = 0; pruned_total = 0; visited_total = 0
    for _ in range(trials):
        leaves = rng.uniform(-1, 1, 2 ** depth)
        visited, best = set(), {}
        def ab(node, d, a, b):
            visited.add(node)
            if d == depth: return leaves[node - 2 ** depth]
            maxp = d % 2 == 0; v = -np.inf if maxp else np.inf
            for k in (0, 1):
                c = 2 * node + k; cv = ab(c, d + 1, a, b)
                if (maxp and cv > v) or (not maxp and cv < v): v, best[node] = cv, k
                if maxp: a = max(a, v)
                else: b = min(b, v)
                if a >= b: break
            return v
        mm = ab(1, 0, -np.inf, np.inf)
        def interval(node, d):                     # certificate of the deployed pure policies (best moves)
            if node not in visited: return -1., 1.
            if d == depth: v = leaves[node - 2 ** depth]; return v, v
            ch = [interval(2 * node + k, d + 1) for k in (0, 1)]; k = best.get(node, 0)
            if d % 2 == 0: return ch[k][0], max(c[1] for c in ch)    # max player: L via own move, U via BR
            return min(c[0] for c in ch), ch[k][1]                    # min player
        L, Uu = interval(1, 0)
        worst = max(worst, abs(L - mm), abs(Uu - mm))
        visited_total += sum(1 for x in visited if x >= 2 ** depth); pruned_total += 2 ** depth
    print(f'6. perfect information: interval certificate [L,U] of alpha-beta\'s policies with trivial [-1,1] at pruned nodes:'
          f' max |L - minimax|, |U - minimax| = {worst:.1e}; leaves visited {visited_total / trials:.0f} of {2 ** depth}')

if __name__ == '__main__':
    main()
