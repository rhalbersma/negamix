# SPDX-License-Identifier: BSL-1.0
"""C5 S10 follow-up: Brown's negative-regret retention for CFR+ / PDCFR+ and sound temporary pruning
(docs/c5-predictive-regret-pruning.md, #95).

Representations of the stored regret (policies are always extracted from Q = [R]_+ and, for PDCFR+, from the
#88 prediction Z = [d_t Q + g]_+, with the uniform fallback when sum Z = 0):
  'clip'  : ordinary RM+ / PDCFR+ storage  R_t = [d_{t-1} R_{t-1} + g]_+                        (mechanism A)
  'brown' : Brown & Sandholm (2015) retention with reset                                       (mechanism C)
            R_t = g if R_{t-1} <= 0 and g > 0; d_{t-1} R_{t-1} + g if R_{t-1} > 0; dneg R_{t-1} + g otherwise
  'signed': signed predictive DCFR (no clip, no reset; negatives discounted by dneg)            (mechanism B / P8)
Pruning (RBP windows, BR catch-up) and an exact weighted signed ledger L = sum_t w_t g_t (the certificate) are
added on top. R-PDCFR+ = alternating PDCFR+ with the realized-improvement guard and seat-faced averaging.
"""
import numpy as np
from c5_efg import EFG, Matrix, Kuhn, Leduc, RPS_STAR
from c5_warm import efg, cf_reach, Core, KuhnDeal

A23, G5 = 2.3, 5.
def disc(p): return 0. if p <= 0 else p ** A23 / (p ** A23 + 1.)
MP = [[1., -1.], [-1., 1.]]; RPS = [[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]]

class P:
    def __init__(self, G, sched='pdcfr+', rep='clip', guard=False, prune=None, dneg=1., wdead=False,
                 catch='weighted', avg='sched', budget_frac=None):
        self.G, self.sched, self.rep, self.guard, self.prune, self.dneg = G, sched, rep, guard, prune, dneg
        self.wdead, self.catch, self.avgmode = wdead, catch, avg
        n = lambda p: [np.zeros(len(I['seqs'])) for I in G.iset[p]]
        self.R = [n(0), n(1)]; self.Z = [n(0), n(1)]; self.L = [n(0), n(1)]
        self.S = [np.zeros(len(G.iset[p])) for p in (0, 1)]; self.Sw = [np.zeros(len(G.iset[p])) for p in (0, 1)]
        self.avg = [np.zeros(G.n[p]) for p in (0, 1)]; self.W = 0.
        self.Fu = [np.zeros(G.n[1]), np.zeros(G.n[0])]; self.Fw = [np.zeros(G.n[1]), np.zeros(G.n[0])]
        self.t = 0; self.work = 0; self.cwork = 0; self.gwork = 0; self.budget = 0.; self.fallbacks = 0
        self.pr = [{}, {}]; self.frozen = [set(), set()]; self.windows = []; self.reacts = 0; self.rows = 0
        self.par = [[G.iset[p][G.seq_iset[p][s]]['parent'] if s else None for s in range(G.n[p])] for p in (0, 1)]
        L = max(t[3] for t in G.terms) - min(t[3] for t in G.terms)
        self.delta = [L * cf_reach(G, p, np.ones(G.n[1 - p])) for p in (0, 1)]
        self.chain = [[self._chain(p, s) for s in range(G.n[p])] for p in (0, 1)]
        self.sub = [{s: [] for s in range(G.n[p])} for p in (0, 1)]; self.nsub = [{s: 0 for s in range(G.n[p])} for p in (0, 1)]
        for p in (0, 1):
            for i, I in enumerate(G.iset[p]):
                for a in self.chain[p][I['parent']]: self.sub[p][a].append(i)
            for t in G.terms:
                for a in self.chain[p][t[1 + p]]: self.nsub[p][a] += 1
        self.budget_frac = budget_frac; self.charged = 0.

    def _chain(self, p, s):
        out = []
        while s:
            out.append(s); s = self.par[p][s]
        return out
    def _desc(self, p, s, anc):
        while s:
            if s == anc: return True
            s = self.par[p][s]
        return False
    def w(self, t):
        return {'cfr': 1., 'cfr+': float(t), 'pdcfr+': float(t) ** G5}[self.sched] if self.avgmode == 'sched' else 1.
    def dpos(self, t): return 1. if self.sched != 'pdcfr+' else disc(t)

    def Q(self, p, i): return np.maximum(self.R[p][i], 0.)
    def row(self, p, i):
        z = (np.maximum(self.Z[p][i], 0.) if self.sched == 'pdcfr+' else self.Q(p, i)).copy()
        for (j, a) in self.pr[p]:
            if j == i: z[a] = 0.
        s = z.sum(); k = len(z)
        return z / s if s > 0 else np.full(k, 1. / k), z
    def beh(self, p):
        return {i: self.row(p, i)[0] for i in range(len(self.G.iset[p]))}

    def cfv(self, p, r_o, beh):
        G = self.G; g = G.payoff_vec(p, r_o); q = np.array(g, float); V = np.zeros(len(G.iset[p]))
        for i in range(len(G.iset[p]) - 1, -1, -1):
            I = G.iset[p][i]
            for s in I['seqs']: q[s] = g[s] + sum(V[j] for j in G.children[p][s])
            V[i] = beh[i] @ q[I['seqs']]
        return q, V

    def touched(self, p, r_o):
        G = self.G; pr = {G.iset[p][i]['seqs'][a] for (i, a) in self.pr[p]}; n = 0
        for cp, s0, s1, u, _ in G.terms:
            sp, so = (s0, s1) if p == 0 else (s1, s0)
            if r_o[so] <= 0: continue
            if pr and not pr.isdisjoint(self.chain[p][sp]): continue
            n += 1
        return n

    def update_row(self, p, i, g, t):
        R = self.R[p][i]; dp = self.dpos(t - 1)
        if self.sched == 'cfr':
            self.R[p][i] = R + g; return
        if self.rep == 'clip':
            Rn = np.maximum(0., dp * R + g)
        elif self.rep == 'brown':
            Rn = np.where(R > 0, dp * R + g, np.where(g > 0, g, self.dneg * R + g))
        else:                                              # signed predictive DCFR
            Rn = np.where(R > 0, dp * R, self.dneg * R) + g
        self.R[p][i] = Rn
        Qn = np.maximum(Rn, 0.) if self.rep == 'brown' else (Rn if self.rep == 'clip' else Rn)
        if self.sched == 'pdcfr+': self.Z[p][i] = np.maximum(0., self.dpos(t) * Qn + g)

    def seat(self, p, r_o, bp, t, w):
        G = self.G; q, V = self.cfv(p, r_o, bp); self.work += self.touched(p, r_o)
        self.Fu[p] += r_o; self.Fw[p] += w * r_o
        keep = {(i, a): self.R[p][i][a] for (i, a) in self.pr[p]}
        for i, I in enumerate(G.iset[p]):
            if i in self.frozen[p]: continue
            g = q[I['seqs']] - V[i]; self.rows += 1
            self.S[p][i] += V[i]; self.Sw[p][i] += w * V[i]; self.L[p][i] += w * g
            for (j, a) in keep:
                if j == i: self.L[p][i][a] -= w * g[a]         # the pruned action's ledger entry waits for catch-up
            self.update_row(p, i, g, t)
        for (i, a), v in keep.items():
            self.R[p][i][a] = v
            if self.sched == 'pdcfr+': self.Z[p][i][a] = 0.
        return q, V

    def value(self, b0, b1):
        G = self.G                   # u(x_t, y_t) and u(x_{t+1}, y_t) are the root values of the two seat passes:
        return G.value(G.realization(0, b0), G.realization(1, b1))   # no extra traversal unless the round falls back

    def step(self):
        G = self.G; self.t += 1; t = self.t; w = self.w(t)
        if self.prune: self.manage()
        b0, b1 = self.beh(0), self.beh(1)
        x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        self.seat(0, y_t, b0, t, w)
        b0n = self.beh(0); x_n = G.realization(0, b0n)
        faced = x_n
        if self.guard:
            r = self.value(b0n, b1) - self.value(b0, b1)
            if self.budget + w * r >= 0: self.budget += w * r
            else: faced = x_t; self.fallbacks += 1; self.gwork += len(G.terms)   # seat 1 re-traverses against x_t
            self.avg[0] += w * faced
        else:
            self.avg[0] += w * x_t
        self.seat(1, faced, b1, t, w)
        self.avg[1] += w * y_t; self.W += w

    # ---------------------------------------------------------------- pruning
    def manage(self):
        G = self.G; T = self.t
        for p in (0, 1):
            for key, (until, snap) in list(self.pr[p].items()):
                if until <= T: self.catch_up(p, key, snap)
            for i, I in enumerate(G.iset[p]):
                if i in self.frozen[p]: continue
                for a in range(len(I['seqs'])):
                    b, z = self.row(p, i)
                    if (i, a) in self.pr[p] or b[a] > 0: continue           # only unplayed actions
                    if self.rep == 'clip' and self.sched != 'cfr': continue  # clipped storage has no retained negatives
                    if self.R[p][i][a] >= 0: continue
                    if not (np.sum(z) - z[a]) > 0: continue                 # uniform fallback would play it
                    D = self.delta[p][i]
                    if self.wdead:
                        cap = -self.L[p][i][a]; m = 0; acc = 0.
                        while m < 10 ** 6:
                            acc += self.w(T + m + 1) * D
                            if acc > cap: break
                            m += 1
                    else:
                        m = int(-self.R[p][i][a] // D)
                    if self.prune == 'pred': m = max(0, m - 1)               # one step for the predictive term
                    if m >= 1:
                        s = I['seqs'][a]
                        for key in [k for k in self.pr[p] if k[0] in self.sub[p][s]]:   # nested windows end first
                            self.catch_up(p, key, self.pr[p][key][1])
                        snap = (self.Fu[p].copy(), self.Fw[p].copy(), self.S[p][i], self.Sw[p][i])
                        self.pr[p][(i, a)] = (T + m, snap); self.windows.append(m)
                        for j in self.sub[p][s]: self.frozen[p].add(j)

    def catch_up(self, p, key, snap):
        """Brown 2015 catch-up: a best response in D(I,a) to the faced opponent sum over the window is treated as
        played on every skipped iteration. Unweighted sums update R (retention semantics); weighted sums update the
        ledger L (certificate)."""
        G = self.G; i, a = key; del self.pr[p][key]; self.reacts += 1
        Fu0, Fw0, S0, Sw0 = snap; s = G.iset[p][i]['seqs'][a]
        du, dw = self.Fu[p] - Fu0, self.Fw[p] - Fw0
        _, _, qu = G.br(p, du); _, _, qw = G.br(p, dw if self.catch == 'weighted' else du)
        Vu = np.array([qu[I['seqs']].max() for I in G.iset[p]]); Vw = np.array([qw[I['seqs']].max() for I in G.iset[p]])
        self.cwork += self.nsub[p][s]
        self.R[p][i][a] += qu[s] - (self.S[p][i] - S0)                    # signed sum over the window, no reset
        dSw = self.Sw[p][i] - Sw0
        self.L[p][i][a] += (qw[s] - dSw) if self.catch == 'weighted' else (qu[s] - (self.S[p][i] - S0))
        for j in self.sub[p][s]:
            I = G.iset[p][j]; self.frozen[p].discard(j)
            self.R[p][j] = self.R[p][j] + (qu[I['seqs']] - Vu[j])
            self.L[p][j] = self.L[p][j] + (qw[I['seqs']] - Vw[j])
        if self.sched == 'pdcfr+':
            for j in [i] + self.sub[p][s]:
                Qn = np.maximum(self.R[p][j], 0.); self.Z[p][j] = np.maximum(0., disc(self.t) * Qn)

    # ---------------------------------------------------------------- measures
    def average(self): return [self.avg[p] / self.W for p in (0, 1)]
    def nc_avg(self): x, y = self.average(); return self.G.nashconv(x, y)
    def nc_cur(self): return self.G.nashconv(self.G.realization(0, self.beh(0)), self.G.realization(1, self.beh(1)))
    def cert_ledger(self):
        return sum(sum(max(0., l.max()) for l in self.L[p]) for p in (0, 1)) / self.W
    def snapshot(self):
        return dict(R=[[r.copy() for r in R] for R in self.R], Z=[[r.copy() for r in R] for R in self.Z],
                    L=[[r.copy() for r in R] for R in self.L], S=[s.copy() for s in self.S],
                    Sw=[s.copy() for s in self.Sw], avg=[a.copy() for a in self.avg], W=self.W, t=self.t,
                    Fu=[f.copy() for f in self.Fu], Fw=[f.copy() for f in self.Fw], budget=self.budget,
                    pr=[dict(d) for d in self.pr], frozen=[set(f) for f in self.frozen])
    def restore(self, s):
        for k, v in s.items(): setattr(self, k, v)

# ------------------------------------------------------------------------------- experiments

def games():
    return (('MP', Matrix(MP)), ('RPS', Matrix(RPS)), ('RPS*', Matrix(RPS_STAR)), ('KP3', Kuhn(3)), ('KP13', Kuhn(13)))

def part1(T=300):
    print('1. Unpruned parity: Brown retention (C) vs clipped storage (A); policies, predictions, Q, averages, '
          'guard decisions compared with == at every iteration')
    for name, g in games():
        G = efg(g); res = []
        for sched, guard in (('cfr+', False), ('pdcfr+', False), ('pdcfr+', True)):
            for dneg in (1., .5):
                a, c = P(G, sched, 'clip', guard), P(G, sched, 'brown', guard, dneg=dneg)
                ok = True; negs = 0
                for _ in range(T):
                    a.step(); c.step()
                    ok &= all(np.array_equal(a.beh(p)[i], c.beh(p)[i]) for p in (0, 1) for i in a.beh(p))
                    ok &= all(np.array_equal(a.R[p][i], np.maximum(c.R[p][i], 0.)) for p in (0, 1) for i in range(len(a.R[p])))
                    if sched == 'pdcfr+':
                        ok &= all(np.array_equal(a.Z[p][i], c.Z[p][i]) for p in (0, 1) for i in range(len(a.Z[p])))
                    ok &= all(np.array_equal(a.avg[p], c.avg[p]) for p in (0, 1)) and a.fallbacks == c.fallbacks
                    negs = sum(int((r < 0).sum()) for p in (0, 1) for r in c.R[p])
                res.append(f'{sched}{"+guard" if guard else ""}/dneg {dneg:g}: {"EXACT" if ok else "MISMATCH"}')
        print(f'   {name}: ' + '; '.join(res) + f'  (retained negative entries at T: {negs})')

def part2():
    print('\n2. Four reactivation events (one action, instantaneous regrets g_t, |g| <= Delta = 3, retained R_0 = -20)')
    g = [-1., 2., -1., 1.] + [3.] * 10
    Q = 0.; R = -20.; signed = -20.; ev = {}
    for t, x in enumerate(g, 1):
        Q = max(0., Q + x)
        if 'RM+ reactivates (Q > 0)' not in ev and Q > 0: ev['RM+ reactivates (Q > 0)'] = t
        R = x if (R <= 0 and x > 0) else R + x
        if 'Brown retention recovers (R > 0)' not in ev and R > 0: ev['Brown retention recovers (R > 0)'] = t
        signed += x
        if 'signed sum recovers' not in ev and signed > 0: ev['signed sum recovers'] = t
    ev['predictive policy positive (Z_{t+1} > 0), #88'] = ev['RM+ reactivates (Q > 0)'] + 1
    ev['RBP deadline floor(|R_0| / Delta)'] = 20 // 3
    for k, v in sorted(ev.items(), key=lambda kv: kv[1]): print(f'   {k:48s} iteration {v}')
    print('   => unpruned, RM+ and Brown retention coincide (2) and both policies follow at 3; a pruned action is withheld until'
          ' the RBP deadline (6) although it would have been played from 3; the signed sum that pruned retention'
          ' reconstructs recovers only at', ev['signed sum recovers'])

def matrix_run(G, T, **kw):
    c = P(G, **kw); hist = []
    for _ in range(T):
        c.step(); hist.append((c.work + c.cwork + c.gwork, c.nc_avg()))
    return c, hist

def part3(T_k=400, T_l=200):
    print('\n3. Pruning matrix (work = terminal histories touched + catch-up + guard evaluations)')
    variants = (('P0 CFR', dict(sched='cfr', rep='clip')),
                ('P1 CFR+', dict(sched='cfr+', rep='clip')),
                ('P2 C-CFR+', dict(sched='cfr+', rep='brown')),
                ('P3 C-CFR+ RBP (linear avg)', dict(sched='cfr+', rep='brown', prune='rbp')),
                ('P3u C-CFR+ RBP (uniform avg)', dict(sched='cfr+', rep='brown', prune='rbp', avg='uniform')),
                ('P1u CFR+ (uniform avg)', dict(sched='cfr+', rep='clip', avg='uniform')),
                ('P4 PDCFR+', dict(sched='pdcfr+', rep='clip')),
                ('P5 C-PDCFR+', dict(sched='pdcfr+', rep='brown')),
                ('P6 C-PDCFR+ RBP', dict(sched='pdcfr+', rep='brown', prune='pred')),
                ('P6w C-PDCFR+ weighted deadline', dict(sched='pdcfr+', rep='brown', prune='pred', wdead=True)),
                ('P7 guarded P6w (R-PDCFR+)', dict(sched='pdcfr+', rep='brown', prune='pred', wdead=True, guard=True)),
                ('P7u R-PDCFR+ unpruned', dict(sched='pdcfr+', rep='clip', guard=True)),
                ('P8 signed predictive DCFR', dict(sched='pdcfr+', rep='signed', dneg=.5)))
    out = {}
    for name, g, T, target in (('KP13', Kuhn(13), T_k, 1e-3), ('Leduc', Leduc(), T_l, 2e-2)):
        G = efg(g); print(f'   {name} ({T} iterations; work to NC <= {target:g}):')
        for vn, kw in variants:
            c, hist = matrix_run(G, T, **kw)
            wt = next((w for w, nc in hist if nc <= target), None)
            certok = c.nc_avg() <= c.cert_ledger() + 1e-12
            line = (f'      {vn:32s} NC avg {c.nc_avg():.2e} cur {c.nc_cur():.2e}; work {c.work + c.cwork + c.gwork:>9d}'
                    f' (catch-up {c.cwork}, guard {c.gwork}); to target {wt}; rows {c.rows}')
            if kw.get('prune'):
                line += (f'; windows {len(c.windows)} median {int(np.median(c.windows)) if c.windows else 0} '
                         f'max {max(c.windows) if c.windows else 0}; reactivations {c.reacts}')
            if kw.get('guard'): line += f'; fallbacks {c.fallbacks}'
            line += f'; ledger cert {c.cert_ledger():.2e}{"" if certok else " (BELOW NC)"}'
            print(line); out[(name, vn)] = (c, hist)
    return out

def part4():
    print('\n4. Certificates under pruning (KP13, 300 iterations)')
    G = efg(Kuhn(13))
    # unjustified Q-based linear-averaging bound (Tammelin-type: weighted regret <= w_T Q_T) after pruning
    for vn, kw in (('C-CFR+ unpruned', dict(sched='cfr+', rep='brown')),
                   ('C-CFR+ RBP', dict(sched='cfr+', rep='brown', prune='rbp'))):
        c, _ = matrix_run(G, 300, **kw)
        qb = sum(sum(c.t * max(0., np.maximum(r, 0.).max()) for r in c.R[p]) for p in (0, 1)) / c.W
        print(f'   {vn:18s}: NC {c.nc_avg():.3e}; Q-based linear bound w_T sum max Q / W = {qb:.3e}'
              f'{"  (INVALID)" if c.nc_avg() > qb + 1e-12 else ""}; exact weighted ledger {c.cert_ledger():.3e}')
    for catch in ('weighted', 'unweighted'):
        c, _ = matrix_run(G, 300, sched='pdcfr+', rep='brown', prune='pred', guard=True, catch=catch)
        bad = c.nc_avg() > c.cert_ledger() + 1e-12
        print(f'   R-PDCFR+ pruned, {catch:10s} catch-up into the weighted ledger: NC {c.nc_avg():.3e}, ledger '
              f'{c.cert_ledger():.3e}{"  (INVALID)" if bad else ""}')

def part5():
    print('\n5. Transactional speculation (KP13, R-PDCFR+): every speculative pruned round is rolled back and redone '
          'unpruned')
    G = efg(Kuhn(13)); ref = P(G, 'pdcfr+', 'brown', True); spec = P(G, 'pdcfr+', 'brown', True, prune='pred', wdead=True)
    rejected = 0
    for _ in range(100):
        ref.step()
        snap = spec.snapshot(); spec.step()
        if spec.pr[0] or spec.pr[1] or spec.reacts:       # a speculative round that pruned: reject it
            spec.restore(snap); spec.prune = None; spec.step(); spec.prune = 'pred'; rejected += 1
            spec.reacts = 0
    same = all(np.array_equal(ref.avg[p], spec.avg[p]) for p in (0, 1)) and \
           all(np.array_equal(ref.R[p][i], spec.R[p][i]) for p in (0, 1) for i in range(len(ref.R[p])))
    print(f'   {rejected} speculative rounds rejected; committed state identical to the unpruned run: {same}')

def part6():
    print('\n6. Stale retained state and deadlines after problem changes (vanilla-sum replay as the oracle)')
    # range change: KP13, P0 card distribution changes after 150 iterations
    import c5_warm as W
    for label, g_old, g_new in (('range change (KP13)', KuhnDeal(13, np.ones(13)), KuhnDeal(13, np.r_[np.full(6, .2), np.full(7, 1.7)])),
                                ('continuation evaluation replaced (KP13, payoffs +0.6 noise)', W.Perturbed(Kuhn(13), 0., 1), W.Perturbed(Kuhn(13), .6, 1))):
        Go, Gn = efg(g_old), efg(g_new)
        c = P(Go, 'cfr+', 'brown'); rec = []
        for _ in range(150):
            b0, b1 = c.beh(0), c.beh(1); c.step(); rec.append((b0, c.beh(0), b1))
        # replay the signed history in the new problem
        Rn = [[np.zeros(len(I['seqs'])) for I in Gn.iset[p]] for p in (0, 1)]; cc = P(Gn, 'cfr+', 'brown')
        for b0, b0n, b1 in rec:
            q, V = cc.cfv(0, Gn.realization(1, b1), b0)
            for i, I in enumerate(Gn.iset[0]): Rn[0][i] += q[I['seqs']] - V[i]
            q, V = cc.cfv(1, Gn.realization(0, b0n), b1)
            for i, I in enumerate(Gn.iset[1]): Rn[1][i] += q[I['seqs']] - V[i]
        flips = sum(int(((c.R[p][i] < 0) & (Rn[p][i] > 0)).sum()) for p in (0, 1) for i in range(len(Rn[p])))
        dl_old = [c.delta[p] for p in (0, 1)]; dl_new = [cf_reach(Gn, p, np.ones(Gn.n[1 - p])) * (max(t[3] for t in Gn.terms) - min(t[3] for t in Gn.terms)) for p in (0, 1)]
        grown = sum(int((dl_new[p] > dl_old[p] + 1e-12).sum()) for p in (0, 1))
        print(f'   {label}: {flips} retained-negative entries are positive in the replayed history; '
              f'{grown} infosets whose per-step bound Delta grew (old deadlines too long)')
    print('   portfolio expansion (adding a rival witness): past searcher regrets stay exact (the new plan had zero'
          ' probability in the history) and worst-case RBP deadlines stay valid; average-based (BRP) conditions and'
          ' exclusion prices do not (F93).')

def part7():
    print('\n7. Outstanding S10 checks')
    # F92: DCFR(beta = 0) deadline vs worst-case simulation
    worst = 0
    for R0 in (-1., -3., -10., -50., -200., -1000.):
        for Dl in (.5, 1., 3.):
            R = R0; k = 0
            while True:
                R = R / 2. + Dl
                if R > 0: break
                k += 1
            formula = int(np.floor(np.log2(abs(R0) / (2 * Dl) + 1)))
            worst = max(worst, abs(formula - k))
    print(f'   F92: DCFR(beta=0) deadline closed form vs simulation, max |difference| over 18 cases = {worst}')
    # F94: permanent pruning vs deadline pruning on RPS*
    from c5_prune import Masked
    G = efg(Matrix(RPS_STAR))
    class Deadline(Masked):
        def step(self):
            if self.t == self.at: self.until = self.t + 25
            if getattr(self, 'until', None) is not None and self.t >= self.until: self.mask = [set(), set()]; self.until = None
            super().step()
    for name, cls in (('pruned forever', Masked), ('deadline 25 iterations', Deadline)):
        c = cls(G, 'cfr', 5)
        for _ in range(400): c.step()
        print(f'   F94: RPS*, negative-regret actions at t=5 {name:24s}: NC after 400 = {c.nc_avg():.2e}')

if __name__ == '__main__':
    part1(); part2(); part3(); part4(); part5(); part6(); part7(); part8()

def part8():
    print('\n8. Weighted-averaging failures (scalar witnesses and Leduc)')
    g = [-1.] * 10 + [.9] * 10; T = len(g)
    for name, wf in (('linear w_t = t', lambda t: float(t)), ('PDCFR+ w_t = t^5', lambda t: float(t) ** 5)):
        Q = 0.; Qp = 0.; L = 0.; Lu = 0.
        for t, x in enumerate(g, 1):
            L += wf(t) * x
            Q = max(0., Q + x)                                   # unpruned RM+
        Qp = max(0., -10. + sum(g[10:]))                         # pruned over t = 11..20 (deadline floor(10/1) = 10)
        Lc = sum(wf(t) * x for t, x in enumerate(g[:10], 1)) + sum(g[10:])   # unweighted catch-up into the weighted ledger
        print(f'   {name:18s}: true weighted regret {L:.4g}; unpruned bound w_T Q_T = {wf(T) * Q:.4g}; pruned w_T Q_T ='
              f' {wf(T) * Qp:.4g} (INVALID); ledger with unweighted catch-up {Lc:.4g} (INVALID: sign flipped)')
    G = efg(Leduc()); c = P(G, 'cfr+', 'brown', prune='rbp')
    for _ in range(200): c.step()
    viol = sum(1 for p in (0, 1) for i in range(len(c.L[p]))
               if c.L[p][i].max() > c.t * np.maximum(c.R[p][i], 0.).max() + 1e-9)
    u = P(G, 'cfr+', 'brown')
    for _ in range(200): u.step()
    viol_u = sum(1 for p in (0, 1) for i in range(len(u.L[p]))
                 if u.L[p][i].max() > u.t * np.maximum(u.R[p][i], 0.).max() + 1e-9)
    print(f'   Leduc, C-CFR+ with linear averaging, 200 iterations: infosets with weighted regret > w_T max Q: pruned {viol},'
          f' unpruned {viol_u}')
