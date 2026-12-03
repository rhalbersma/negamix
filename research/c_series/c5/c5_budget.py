# SPDX-License-Identifier: BSL-1.0
"""C5 S10: weighted pruning deadlines, certified pruning budgets and the signed-predictive-DCFR control
(docs/c5-pruning-budgets.md, #95). Builds on c5_pred_prune.P (Brown retention, exact weighted ledger)."""
import numpy as np
from c5_efg import Kuhn, Leduc, Matrix, RPS_STAR
from c5_warm import efg
from c5_pred_prune import P, disc

G5 = 5.

class B(P):
    """C-PDCFR+ with RBP windows truncated by a certified budget: the worst-case growth of the pruned action's
    weighted ledger entry, e(m) = [L(a) + Delta_I sum_{window} w_s]_+, is charged against theta * C_T * W_T."""
    def __init__(self, G, theta=None, **kw):
        super().__init__(G, **kw); self.theta = theta; self.E = 0.; self.hist_I = None; self.inc = 0
        self.mlog = []                                     # (m_unweighted, m_weighted, m_used)
    def cert(self): return self.cert_ledger() if self.W > 0 else np.inf
    def manage(self):
        G = self.G; T = self.t; C = self.cert(); budget = None if self.theta is None else self.theta * C * self.W
        for p in (0, 1):
            for key, (until, snap) in list(self.pr[p].items()):
                if until <= T: self.catch_up(p, key, snap)
            for i, I in enumerate(G.iset[p]):
                if i in self.frozen[p]: continue
                for a in range(len(I['seqs'])):
                    b, z = self.row(p, i)
                    if (i, a) in self.pr[p] or b[a] > 0 or self.R[p][i][a] >= 0: continue
                    if not (np.sum(z) - z[a]) > 0: continue
                    D = self.delta[p][i]; mu = int(-self.R[p][i][a] // D)
                    L = self.L[p][i][a]; acc = 0.; mw = 0
                    ws = [self.w(T + k) for k in range(1, mu + 1)]
                    for wk in ws:
                        if L + (acc + wk) * D > 0: break
                        acc += wk; mw += 1
                    m = mw if self.wdead else mu
                    if budget is not None:
                        m = mw; acc = sum(ws[:mw])
                        for wk in ws[mw:]:
                            e = max(0., L + (acc + wk) * D)
                            if self.E + e > budget: break
                            acc += wk; m += 1
                        self.E += max(0., L + acc * D)
                    self.mlog.append((mu, mw, m))
                    if m >= 1:
                        s = I['seqs'][a]
                        for key in [k for k in self.pr[p] if k[0] in self.sub[p][s]]:
                            self.catch_up(p, key, self.pr[p][key][1])
                        snap = (self.Fu[p].copy(), self.Fw[p].copy(), self.S[p][i], self.Sw[p][i])
                        self.pr[p][(i, a)] = (T + m, snap); self.windows.append(m)
                        for j in self.sub[p][s]: self.frozen[p].add(j)
                        self.inc += m * self.nhist(p, i)

    def nhist(self, p, i):
        if self.hist_I is None:
            G = self.G; self.hist_I = [np.zeros(len(G.iset[q]), int) for q in (0, 1)]
            def walk(st):
                g = G.g
                if g.terminal(st): return
                ch = g.chance(st)
                if ch is not None:
                    for _, t in ch: walk(t)
                    return
                q = g.player(st); self.hist_I[q][G.ikey[q][g.infoset(st)]] += 1
                for _, t in g.actions(st): walk(t)
            walk(G.g.root())
        return self.hist_I[p][i]

def partA():
    print('A. Deadlines in the weighted domain vs retained unweighted and discounted regret (C-PDCFR+, t^5 averaging)')
    for name, g, T in (('KP13', Kuhn(13), 400), ('Leduc', Leduc(), 150)):
        c = B(efg(g), sched='pdcfr+', rep='brown', prune='rbp')
        for _ in range(T): c.step()
        mu = np.array([x[0] for x in c.mlog]); mw = np.array([x[1] for x in c.mlog])
        sel = mu >= 4
        print(f'   {name}: {len(mu)} window opportunities; median unweighted {np.median(mu):.0f}, weighted {np.median(mw):.0f};'
              f' mean ratio weighted/unweighted on windows >= 4: {np.mean(mw[sel] / mu[sel]):.3f} (prediction for small'
              f' |L|/(Delta W)-rates: 1/(gamma+1) = {1 / (G5 + 1):.3f})')
    print('   discounted retention (nu = 1/2): floor(log2(|R|/(2 Delta) + 1)); for |R|/Delta = 10, 100, 1000: '
          + ', '.join(str(int(np.floor(np.log2(r / 2 + 1)))) for r in (10, 100, 1000)) + ' vs unweighted 10, 100, 1000')

def scalar_excess():
    print('\nS. One action, exogenous regrets (-1 up to t = 300, then +0.9 / -1 alternating every 20 steps), t^5 weights, Delta = 1:'
          ' optimizer-side positive-part excess E_pp = sum_windows w [g]_+ vs certificate-side excess E_c = sum over'
          ' windows of [L(a)]_+ at window end')
    T = 4000; g = np.array([(-1. if t <= 300 else (.9 if (t // 20) % 2 else -1.)) for t in range(1, T + 1)])
    for mode in ('unweighted', 'weighted'):
        R = 0.; L = 0.; Epp = 0.; Ec = 0.; W = 0.; until = 0; out = []; Lstart = None
        for t in range(1, T + 1):
            w = float(t) ** G5
            if t > until:
                if Lstart is not None: Ec += max(0., L); Lstart = None
                if R < 0:
                    if mode == 'unweighted': m = int(-R // 1.)
                    else:
                        m = 0; acc = 0.
                        while L + acc + float(t + m) ** G5 <= 0 and m < 10 ** 5: acc += float(t + m) ** G5; m += 1
                    if m >= 1: until = t + m - 1; Lstart = L
            pruned = t <= until; W += w; L += w * g[t - 1]
            if pruned: Epp += w * max(g[t - 1], 0.); R += g[t - 1]
            else: R = g[t - 1] if (R <= 0 and g[t - 1] > 0) else R + g[t - 1]
            if t in (500, 1000, 2000, 4000): out.append(f'T={t}: E_pp/W {Epp / W:.3f}, E_c/W {Ec / W:.3f}')
        print(f'   {mode:10s} deadlines: ' + '; '.join(out))

def partB(T_k=2000, T_l=800):
    print('\nB. Budgeted predictive pruning at longer horizons (work = terminals touched + catch-up; inc = incremental-ledger'
          ' cost estimate replacing catch-up for closed subtrees)')
    for name, g, T, marks, target in (('KP13', Kuhn(13), T_k, (200, 500, 1000, 2000), 1e-6),
                                       ('Leduc', Leduc(), T_l, (100, 200, 400, 800), 1e-2)):
        G = efg(g); print(f'   {name}:')
        for vn, kw in (('P4 PDCFR+', dict(rep='clip')),
                       ('P6 unweighted RBP', dict(rep='brown', prune='rbp')),
                       ('P6w weighted deadlines', dict(rep='brown', prune='rbp', wdead=True)),
                       ('P6b budget theta 0.1', dict(rep='brown', prune='rbp', theta=.1)),
                       ('P6b budget theta 0.5', dict(rep='brown', prune='rbp', theta=.5))):
            c = B(G, sched='pdcfr+', **kw); res = []; wt = None
            for t in range(1, T + 1):
                c.step(); nc = None
                if t in marks or (wt is None and t % 10 == 0):
                    nc = c.nc_avg()
                    if wt is None and nc <= target: wt = c.work + c.cwork
                if t in marks: res.append(f'{t}: {nc:.2e}')
            W = c.W
            print(f'      {vn:24s} NC ' + ', '.join(res) + f'; work {c.work + c.cwork} (catch-up {c.cwork}, inc est {c.inc});'
                  f' to {target:g}: {wt}; windows {len(c.windows)} median {int(np.median(c.windows)) if c.windows else 0};'
                  f' E/W {c.E / W:.2e}; cert {c.cert_ledger():.2e}')

def partC(T_k=2000, T_l=800):
    print('\nC. Signed predictive DCFR family (negative discount nu; nu = 0 is exactly PDCFR+): average NC by horizon')
    for name, g, T, marks in (('KP13', Kuhn(13), T_k, (100, 400, 1000, 2000)), ('Leduc', Leduc(), T_l, (100, 200, 400, 800))):
        G = efg(g); print(f'   {name}:')
        for nu in (0., .25, .5, .9, 1.):
            for pred in (True, False):
                c = P(G, sched='pdcfr+', rep='signed', dneg=nu)
                if not pred:
                    c.update_row = (lambda self: (lambda p, i, g, t: P.update_row(self, p, i, g, t) or
                                                  self.Z[p].__setitem__(i, np.maximum(self.R[p][i], 0.))))(c)
                res = []
                for t in range(1, T + 1):
                    c.step()
                    if t in marks: res.append(f'{t}: {c.nc_avg():.2e}')
                print(f'      nu {nu:4.2f} {"predictive" if pred else "no prediction":13s} ' + ', '.join(res))

if __name__ == '__main__':
    partA(); scalar_excess(); partB(); partC()
