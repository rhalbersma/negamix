# SPDX-License-Identifier: BSL-1.0
"""C5 S10: strategy-based warm starting and regret transport (#95): docs/c5-strategy-warm-start.md,
docs/c5-regret-transport.md.

Exact tabular reference optimizers on the c5_efg engine (alternating updates, counterfactual values per sequence):
  cfr    vanilla CFR, signed regrets, uniform averaging           (Zinkevich et al.; Brown & Sandholm 2014/2015/2016)
  rm+    RM+ regrets, uniform averaging                            (BRP's 'RM+ with CFR')
  cfr+   RM+ regrets, linear averaging                             (Tammelin)
  dcfr   DCFR(1.5, 0, 2)                                           (Brown & Sandholm 2019)
  pdcfr+ PDCFR+ (alpha 2.3, gamma 5; #88 recurrence)
State (regrets, predictions, accumulators, clock, cumulative infoset values) can be injected: warm starts,
transport and pruning operate on it. Work is counted in terminal histories touched.
"""
import numpy as np
from c5_efg import EFG, Matrix, Kuhn, Leduc, RPS_STAR

A23, G5 = 2.3, 5.
def dpd(t): return 0. if t <= 0 else t ** A23 / (t ** A23 + 1.)

class Core:
    def __init__(self, G, algo='cfr'):
        self.G, self.algo = G, algo
        self.R = [[np.zeros(len(I['seqs'])) for I in G.iset[p]] for p in (0, 1)]
        self.Z = [[np.zeros(len(I['seqs'])) for I in G.iset[p]] for p in (0, 1)]
        self.S = [np.zeros(len(G.iset[p])) for p in (0, 1)]          # cumulative counterfactual infoset values
        self.avg = [np.zeros(G.n[p]) for p in (0, 1)]; self.W = [0., 0.]
        self.t = 0; self.work = 0; self.frozen = [set(), set()]; self.force = None
        self.uq = [None, None]
        # terminals per own sequence (descendants), for work counting
        self.nterm = len(G.terms)

    def beh(self, p):
        out = {}
        src = self.Z[p] if self.algo == 'pdcfr+' else self.R[p]
        for i, I in enumerate(self.G.iset[p]):
            z = np.maximum(src[i], 0.); s = z.sum(); k = len(z)
            out[i] = z / s if s > 0 else np.full(k, 1. / k)
        return out

    def cfv(self, p, r_o, beh):
        G = self.G; g = G.payoff_vec(p, r_o); q = np.array(g, float); V = np.zeros(len(G.iset[p]))
        for i in range(len(G.iset[p]) - 1, -1, -1):
            I = G.iset[p][i]
            for s in I['seqs']: q[s] = g[s] + sum(V[j] for j in G.children[p][s])
            V[i] = beh[i] @ q[I['seqs']]
        return q, V

    def weight(self, t):
        return {'cfr': 1., 'rm+': 1., 'cfr+': float(t), 'dcfr': float(t) ** 2, 'pdcfr+': float(t) ** G5}[self.algo]

    def step(self):
        G = self.G; self.t += 1; t = self.t
        for p in (0, 1):
            o = 1 - p
            bo = self.force[o] if (self.force is not None) else self.beh(o)
            r_o = G.realization(o, bo)
            bp = self.force[p] if (self.force is not None) else self.beh(p)
            q, V = self.cfv(p, r_o, bp)
            if getattr(self, 'record', None) is not None: self.record.append((p, bp, bo))
            self.work += self.touched(p, r_o)
            for i, I in enumerate(G.iset[p]):
                if i in self.frozen[p]: continue
                r = q[I['seqs']] - V[i]; self.S[p][i] += V[i]
                R = self.R[p][i]; a = self.algo
                if a == 'cfr': R += r
                elif a in ('rm+', 'cfr+'): self.R[p][i] = np.maximum(0., R + r)
                elif a == 'dcfr':
                    d = np.where(R > 0, t ** 1.5 / (t ** 1.5 + 1.), .5) if t > 1 else np.ones_like(R)
                    self.R[p][i] = R * d + r
                else:
                    self.R[p][i] = np.maximum(0., dpd(t - 1) * R + r)
                    self.Z[p][i] = np.maximum(0., dpd(t) * self.R[p][i] + r)
            w = self.weight(t)
            if self.algo == 'dcfr' and t > 1:
                f = ((t - 1) / t) ** 2; self.avg[p] *= f; self.W[p] *= f; w = 1.
            self.avg[p] += w * G.realization(p, bp); self.W[p] += w
        self.force = None

    def touched(self, p, r_o):
        """Terminals touched by p's traversal: skip own pruned sequences and zero opponent reach (partial pruning)."""
        G = self.G; n = 0
        pr = self.pruned_seqs(p)
        for cp, s0, s1, u, _ in G.terms:
            sp, so = (s0, s1) if p == 0 else (s1, s0)
            if r_o[so] <= 0: continue
            if pr and self.under(p, sp, pr): continue
            n += 1
        return n

    def pruned_seqs(self, p): return set()
    def under(self, p, s, pr): return False

    def average(self):
        return [self.avg[p] / self.W[p] if self.W[p] > 0 else self.G.realization(p, {}) for p in (0, 1)]
    def current(self): return [self.G.realization(p, self.beh(p)) for p in (0, 1)]
    def nc_avg(self): x, y = self.average(); return self.G.nashconv(x, y)
    def nc_cur(self): x, y = self.current(); return self.G.nashconv(x, y)

    def regret_bound(self):
        """CFR certificate for uniform averaging: NC(avg) <= sum_p sum_I max_a R^+ / W (signed-regret algorithms)."""
        return sum(sum(max(0., R.max()) for R in self.R[p]) for p in (0, 1)) / max(self.W[0], 1e-300)

# ------------------------------------------------------------------------------- warm starts

def inst_regrets(G, x, y):
    """Counterfactual instantaneous regrets and values of the profile (x, y), one traversal per player."""
    c = Core(G); out = []
    for p, (rp, ro) in enumerate(((x, y), (y, x))):
        bp = G.behaviour(p, rp); q, V = c.cfv(p, ro, bp)
        out.append(([q[I['seqs']] - V[i] for i, I in enumerate(G.iset[p])], V, bp))
    return out

def cf_reach(G, p, r_o):
    """pi_{-p}(I): chance x opponent reach of each infoset of p (from a cfv pass with unit payoffs)."""
    reach = np.zeros(len(G.iset[p])); terms = {}
    # sum of chance x opponent reach over histories in I: computed by walking the spec
    def walk(st, cp, ro_seq):
        g = G.g
        if g.terminal(st): return
        ch = g.chance(st)
        if ch is not None:
            for pr, t in ch: walk(t, cp * pr, ro_seq)
            return
        q = g.player(st); key = g.infoset(st); i = G.ikey[q][key]; I = G.iset[q][i]
        if q == p:
            reach[i] += cp * (r_o[ro_seq] if ro_seq is not None else 1.)
        for k, (_, t) in enumerate(g.actions(st)):
            walk(t, cp, I['seqs'][k] if q != p else ro_seq)
    walk(G.g.root(), 1., 0)
    return reach

def brown_weight(G, x, y, lam=1.):
    """Largest T with sum_a [v(I,a) - v(I)]_+^2 <= lam * pi_{-i}(I) L^2 |A| / T for every infoset (Eq. 3.6,
    substitute values = true values of the profile, which satisfy v'_1 + v'_2 = 0)."""
    L = max(t[3] for t in G.terms) - min(t[3] for t in G.terms); T = np.inf
    for p, (rr, ro) in enumerate(((x, y), (y, x))):
        ir = inst_regrets(G, x, y)[p][0]; reach = cf_reach(G, p, ro)
        for i, r in enumerate(ir):
            s = np.sum(np.maximum(r, 0.) ** 2)
            if s > 1e-300 and reach[i] > 0: T = min(T, lam * reach[i] * L ** 2 * len(r) / s)
    return T

def warm(G, algo, x, y, kind, T_w=None, lam=1.):
    """W0 uniform/zero; W1 blueprint first iterate, zero regrets; W2 Brown strategy-based; W4 W2 + prediction."""
    c = Core(G, algo)
    if kind == 'W0': return c
    if kind == 'W1':
        c.force = [G.behaviour(0, x), G.behaviour(1, y)]; return c
    T = brown_weight(G, x, y, lam) if T_w is None else T_w
    T = max(1., min(T, 1e6)); ir = inst_regrets(G, x, y)
    for p in (0, 1):
        rr, V, bp = ir[p]
        for i in range(len(G.iset[p])):
            R = T * rr[i]
            if algo in ('rm+', 'cfr+', 'pdcfr+'): R = np.maximum(R, 0.)
            c.R[p][i] = R.copy()
            if algo == 'pdcfr+':
                c.Z[p][i] = np.maximum(0., dpd(T) * R + (rr[i] if kind == 'W4' else 0.))
                if kind == 'W2': c.Z[p][i] = R.copy()
            c.S[p][i] = T * V[i]
        c.t = int(round(T)) if algo in ('cfr+', 'dcfr', 'pdcfr+') else 0
        wsum = {'cfr': T, 'rm+': T, 'cfr+': T * (T + 1) / 2, 'dcfr': T, 'pdcfr+': sum(float(t) ** G5 for t in range(1, int(T) + 1))}[algo]
        c.avg[p] = wsum * (x if p == 0 else y); c.W[p] = wsum
    c.work += G.n[0] + G.n[1]                                          # one traversal per player (charged)
    return c

def clone(c):
    d = Core(c.G, c.algo)
    d.R = [[r.copy() for r in R] for R in c.R]; d.Z = [[r.copy() for r in R] for R in c.Z]
    d.S = [s.copy() for s in c.S]; d.avg = [a.copy() for a in c.avg]; d.W = list(c.W); d.t = c.t
    return d

def noisy(G, p, eps, rng):
    eq = G.equilibrium(p); b = G.behaviour(p, eq)
    return G.realization(p, {i: (1 - eps) * v + eps * rng.dirichlet(np.ones(len(v))) for i, v in b.items()})

class Perturbed:
    """Game g with terminal payoffs u + theta * noise(z) (fixed per terminal)."""
    def __init__(self, g, theta, seed=0): self.g, self.theta, self.rng = g, theta, np.random.default_rng(seed); self.cache = {}
    def __getattr__(self, k): return getattr(self.g, k)
    def utility(self, s):
        key = repr(s)
        if key not in self.cache: self.cache[key] = self.rng.uniform(-1, 1)
        return self.g.utility(s) + self.theta * self.cache[key]

class KuhnDeal(Kuhn):
    """Kuhn with a non-uniform distribution of P0's card (a range change at the root)."""
    def __init__(self, n, p0): super().__init__(n); self.p0 = np.asarray(p0) / np.sum(p0)
    def chance(self, s):
        if s[0] != 'deal': return None
        return [(self.p0[a] / (self.n - 1), ('play', a, b, '')) for a in range(self.n) for b in range(self.n) if a != b]

class Rect(Matrix):
    def actions(self, s):
        k = self.M.shape[0] if len(s) == 0 else self.M.shape[1]
        return [(str(a), s + (a,)) for a in range(k)]

def efg(g):
    G = EFG(g); G.g = g; return G

# ------------------------------------------------------------------------------- experiments

def run(c, k, marks):
    out = {}
    for m in marks:
        while c.t - getattr(c, 't0', 0) < m and len(out) < len(marks): break
    return out

def partW():
    print('W. Strategy-based warm starting (matched work: warm-start construction charged as one traversal per player)')
    for name, mk in (('KP13', lambda: Kuhn(13)), ('Leduc', Leduc)):
        G = efg(mk())
        for qual, n0 in (('weak', 3), ('moderate', 30), ('strong', 300)):
            base = Core(G, 'cfr')
            for _ in range(n0): base.step()
            x, y = base.average(); nc_bp = G.nashconv(x, y); Tw = brown_weight(G, x, y)
            line = []
            for algo in ('cfr', 'pdcfr+'):
                res = {}
                for kind in ('W0', 'W1', 'W2', 'W4', 'W3', 'W5'):
                    if kind == 'W3':
                        if algo != 'cfr': continue
                        c = clone(base); c.work = 0; t0 = c.t
                    elif kind == 'W5':
                        if algo != 'cfr': continue
                        Gs = efg(Perturbed(mk(), .5, 1)); st = Core(Gs, 'cfr')
                        for _ in range(n0): st.step()
                        c = Core(G, 'cfr'); c.R, c.S, c.avg, c.W = st.R, st.S, st.avg, st.W
                    elif kind == 'W4' and algo != 'pdcfr+': continue
                    else: c = warm(G, algo, x, y, kind, T_w=Tw)
                    w0 = c.work
                    for _ in range(20): c.step()
                    res[kind] = (c.nc_avg(), c.nc_cur())
                line.append(f'{algo}: ' + ', '.join(f'{k} {v[0]:.4f}/{v[1]:.4f}' for k, v in res.items()))
            print(f'   {name} {qual} blueprint (CFR avg after {n0}): NC {nc_bp:.4f}, Brown weight T_w {Tw:.1f}; after 20 iterations avg/cur: '
                  + ' | '.join(line))

def partWeight():
    print('\nW-weight. Effective historical weight: CFR, 20 iterations after a Brown warm start with T = f * T_w (Eq. 3.6)')
    G = efg(Kuhn(13)); rng = np.random.default_rng(0); eq = [G.equilibrium(0), G.equilibrium(1)]
    for qual, eps in (('weak', 1.), ('moderate', .3), ('strong', .03)):
        x, y = noisy(G, 0, eps, rng), noisy(G, 1, eps, rng); Tw = brown_weight(G, x, y); out = []
        cold = Core(G, 'cfr')
        for _ in range(20): cold.step()
        # Brown's projection: fit NC_cold(t) = c t^-k on the first 10 cold iterations, invert at the blueprint's NC
        pc = Core(G, 'cfr'); ts, ys = [], []
        for t in range(1, 11): pc.step(); ts.append(t); ys.append(pc.nc_avg())
        k, lc = np.polyfit(np.log(ts), np.log(ys), 1); Tp = float(np.exp((lc - np.log(G.nashconv(x, y))) / -k))
        c = warm(G, 'cfr', x, y, 'W2', T_w=max(1., Tp))
        for _ in range(20): c.step()
        out.append(f'projection T {Tp:.1f} {c.nc_avg():.4f}')
        for f in (.01, .1, 1., 10., 100.):
            c = warm(G, 'cfr', x, y, 'W2', T_w=max(1., f * Tw))
            for _ in range(20): c.step()
            out.append(f'{f:g}x {c.nc_avg():.4f}')
        print(f'   {qual:8s}: bp NC {G.nashconv(x, y):.4f}, T_w {Tw:.1f}; cold {cold.nc_avg():.4f}; ' + ', '.join(out))

def partHist():
    print('\nH. Identical current policies, different optimizer histories (RPS*, CFR): R and 100 R give the same policy')
    G = efg(Matrix(RPS_STAR)); out = []
    for scale in (1., 100.):
        c = Core(G, 'cfr'); c.R[0][0] = scale * np.array([2., 1., 0.]); c.R[1][0] = scale * np.array([0., 1., 2.])
        c.avg = [G.realization(0, c.beh(0)) * scale, G.realization(1, c.beh(1)) * scale]; c.W = [scale, scale]
        pol = (c.beh(0)[0].round(3), c.beh(1)[0].round(3))
        for _ in range(10): c.step()
        out.append(f'scale {scale:g}: policy {pol[0]}, {pol[1]} -> after 10 iterations current NC {c.nc_cur():.4f}, avg NC {c.nc_avg():.4f}')
    print('   ' + '\n   '.join(out))

def partT():
    print('\nT. Regret transport (vanilla CFR, 200 iterations on the old problem, 50 on the new one).'
          ' Certificate = sum_I max_a R^+ / W from the INTERNAL regrets; the true NC must not exceed a valid certificate')
    def go(G_old, G_new, label):
        c = Core(G_old, 'cfr'); c.record = []
        for _ in range(200): c.step()
        rows = []
        for mode in ('restart', 'naive', 'exact', 'exact-weighted', 'exact x0.1', 'exact x0.01'):
            d = Core(G_new, 'cfr')
            if mode != 'restart':
                d.avg = [a.copy() for a in c.avg]; d.W = list(c.W)
                d.R = [[r.copy() for r in R] for R in c.R]; d.S = [s.copy() for s in c.S]
                if mode.startswith('exact'): replay(d, c.record)
                if mode != 'naive' and mode != 'exact':
                    w = transfer_weight(d) if mode == 'exact-weighted' else float(mode.split(' x')[1])
                    d.R = [[w * r for r in R] for R in d.R]; d.S = [w * x for x in d.S]
                    d.avg = [w * a for a in d.avg]; d.W = [w * x for x in d.W]
                    mode = f'{mode} (w {w:.3g})'
            nc0, cert0 = d.nc_avg(), d.regret_bound()
            for _ in range(50): d.step()
            nc, cert = d.nc_avg(), d.regret_bound()
            bad = lambda a, b: ' INVALID' if a > b + 1e-12 else ''
            rows.append(f'{mode}: at transfer NC {nc0:.4f} cert {cert0:.4f}{bad(nc0, cert0)}; after 50 NC {nc:.4f} cert {cert:.4f}{bad(nc, cert)}'
                        if mode != 'restart' else f'restart: after 50 NC {nc:.4f}')
        print(f'   {label}:\n      ' + '\n      '.join(rows))
    def transfer_weight(d):
        """Largest w <= 1 with w^2 sum_a R_+^2 <= w W pi_{-i}(I) L^2 |A| at every infoset: the transported
        history then satisfies the potential bound of w W fresh iterations (Brown & Sandholm 2014/2016 form)."""
        G = d.G; L = max(t[3] for t in G.terms) - min(t[3] for t in G.terms); w = 1.
        for p in (0, 1):
            reach = cf_reach(G, p, np.ones(G.n[1 - p]))                 # chance mass (opponent reach <= 1)
            for i, R in enumerate(d.R[p]):
                ss = np.sum(np.maximum(R, 0.) ** 2)
                if ss > 0: w = min(w, d.W[p] * reach[i] * L ** 2 * len(R) / ss)
        return w
    def replay(d, rec):
        """Exact transport: re-evaluate the faced history in the new game. Cost: one pass per stored update; a
        parameterized (Brown & Sandholm 2014) or per-chance-outcome statistic makes it O(1) per transfer."""
        G = d.G; d.R = [[np.zeros(len(I['seqs'])) for I in G.iset[p]] for p in (0, 1)]; d.S = [np.zeros(len(G.iset[p])) for p in (0, 1)]
        for p, bp, bo in rec:
            q, V = d.cfv(p, G.realization(1 - p, bo), bp)
            for i, I in enumerate(G.iset[p]): d.R[p][i] += q[I['seqs']] - V[i]; d.S[p][i] += V[i]
    go(efg(Perturbed(Kuhn(13), .0, 1)), efg(Perturbed(Kuhn(13), .6, 1)), 'A payoff change (KP13, theta 0 -> 0.6)')
    p_old = np.ones(13); p_new = np.r_[np.full(6, .2), np.full(7, 1.7)]
    go(efg(KuhnDeal(13, p_old)), efg(KuhnDeal(13, p_new)), 'B range change (KP13, P0 card distribution)')

def partAdd():
    print('\nD. Adding an action (RPS*, column player restricted to {R, P}; S added after 200 CFR iterations)')
    M = np.array(RPS_STAR); Gr = efg(Rect(M[:, :2])); G = efg(Matrix(M))
    c = Core(Gr, 'cfr')
    for _ in range(200): c.step()
    xbar = c.average()[0]
    for mode in ('zero', 'reconstructed', 'restart'):
        d = Core(G, 'cfr')
        if mode != 'restart':
            d.R[0] = [r.copy() for r in c.R[0]]; d.S[0] = c.S[0].copy(); d.avg[0] = c.avg[0].copy(); d.W = list(c.W)
            d.avg[1] = np.r_[c.avg[1], 0.]; d.S[1] = c.S[1].copy()
            # column player's payoff for S against the row player's history (linear in the row average)
            vS = -(xbar[1:] @ M[:, 2]) * c.W[1]
            newR = vS - c.S[1][0] if mode == 'reconstructed' else 0.
            d.R[1] = [np.r_[c.R[1][0], newR]]
            # the row player's regrets were computed against columns R, P only: they remain exact (S never played)
        true_cert = None
        nc0 = G.nashconv(*d.average()) if mode != 'restart' else None
        cert0 = d.regret_bound() if mode != 'restart' else None
        for _ in range(50): d.step()
        print(f'   {mode:13s}: at insertion NC {nc0 if nc0 is None else round(nc0, 4)}, internal certificate '
              f'{cert0 if cert0 is None else round(cert0, 4)}{"  (INVALID: NC > certificate)" if (nc0 is not None and nc0 > cert0 + 1e-12) else ""}; '
              f'after 50 more: NC {d.nc_avg():.4f}, certificate {d.regret_bound():.4f}')

def partF():
    print('\nF. Physical expansion with transport (KP13, searcher-agnostic: both players\' continuations below the frontier '
          'fixed to a blueprint during the depth-limited phase)')
    import c5_proc as P
    c = P.setup('KP13', 0, .3, 0); G0 = c['G']; G = efg(Kuhn(13)); F = c['F']
    # depth-limited phase: single-valued leaves = values of the fixed continuation profile (bs, bo)
    aug = P.Aug(c['g'], G0, F, {J: [c['bs']] for J in F.stypes}, {J: [c['bo']] for J in F.types})
    S = P.Solver(aug, 'cfr+'); S.algo = 'cfr+'
    A = P.Oracle(aug).A; Ga = A
    ca = Core(Ga, 'cfr')
    for _ in range(200): ca.step()
    xa, ya = ca.average()
    # map prefix state into the full game: prefix infosets share keys
    def full_state(mode):
        d = Core(G, 'cfr')
        for p in (0, 1):
            for i, I in enumerate(G.iset[p]):
                j = Ga.ikey[p].get(I['key'])
                if j is not None:
                    d.R[p][i] = ca.R[p][j].copy(); d.S[p][i] = ca.S[p][j]
            d.W[p] = ca.W[p]
        # average strategies: prefix from the depth-limited run; continuation = the fixed continuation profile
        bp = [c['bs'] if c['s'] == 0 else c['bo'], c['bo'] if c['s'] == 0 else c['bs']]
        for p in (0, 1):
            ba = {I['key']: v for I, v in zip(Ga.iset[p], Ga.behaviour(p, ca.average()[p]).values())}
            beh = {i: (ba[I['key']] if I['key'] in ba else bp[p][i]) for i, I in enumerate(G.iset[p])}
            d.avg[p] = ca.W[p] * G.realization(p, beh)
        if mode == 'consistent':
            # continuation regrets: the fixed continuation played on every past iteration, against the average prefix
            x, y = d.average(); ir = inst_regrets(G, x, y)
            for p in (0, 1):
                for i, I in enumerate(G.iset[p]):
                    if Ga.ikey[p].get(I['key']) is None:
                        d.R[p][i] = ca.W[p] * ir[p][0][i]; d.S[p][i] = ca.W[p] * ir[p][1][i]
        return d
    for mode in ('restart', 'naive', 'consistent'):
        d = Core(G, 'cfr') if mode == 'restart' else full_state(mode)
        nc0 = d.nc_avg() if mode != 'restart' else float('nan'); cert0 = d.regret_bound() if mode != 'restart' else float('nan')
        for _ in range(50): d.step()
        print(f'   {mode:10s}: at expansion NC {nc0:.4f} certificate {cert0:.4f}'
              f'{" INVALID" if nc0 > cert0 + 1e-12 else ""}; after 50 more: NC {d.nc_avg():.4f}, certificate {d.regret_bound():.4f}')

if __name__ == '__main__':
    partW(); partWeight(); partHist(); partT(); partAdd(); partF()
