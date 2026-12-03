# SPDX-License-Identifier: BSL-1.0
"""C5 S10 consolidation (#95): F107, F110, nonzero initialization of the #88 recurrence, and the mechanism of
prediction (fixed and adaptive coefficient lambda). docs/c5-initialization-and-prediction.md."""
import numpy as np
from c5_efg import Matrix, Kuhn, Leduc, RPS_STAR
from c5_warm import efg
from c5_pred_prune import P, disc, MP, RPS

G5 = 5.

# ------------------------------------------------------------------------------- F107

def f107(trials=3000, T=200):
    rng = np.random.default_rng(7); worst = [-np.inf, -np.inf, -np.inf]
    for _ in range(trials):
        n = rng.integers(2, 5); g = rng.uniform(-1, 1, (T, n)) * rng.uniform(.1, 1)
        # (i) Theorem 1 setting: RM+, nondecreasing weights, retained Q(a) = 0 inside windows and after each catch-up
        w = np.arange(1, T + 1, dtype=float) ** rng.choice([1., 2., 5.])
        Q = np.zeros(n); L = 0.; until = 0; ends = []
        for t in range(T):
            if t >= until and rng.random() < .1: until = t + rng.integers(1, 30)
            L += w[t] * g[t, 0]
            if t < until:
                Q[1:] = np.maximum(0., Q[1:] + g[t, 1:]); Q[0] = 0.
                if t + 1 == until: ends.append(L)
            else: Q = np.maximum(0., Q + g[t])
        if until > T: ends.append(L)                                       # T inside a window counts as a window end
        worst[0] = max(worst[0], (L - (w[-1] * Q[0] + sum(max(0., e) for e in ends))) / w[-1])
        # (ii) #88 interval inequality from an arbitrary nonnegative start, clock t0
        t0 = rng.integers(0, 50); Qs = rng.uniform(0, 3, n); Q = Qs.copy(); lhs = 0.
        ws = lambda t: float(t) ** G5
        for k in range(1, T + 1):
            t = t0 + k; Q = np.maximum(0., disc(t - 1) * Q + g[k - 1]); lhs += ws(t) * g[k - 1]
        rhs = ws(t0 + T) * Q - ws(t0 + 1) * disc(t0) * Qs
        worst[1] = max(worst[1], (lhs - rhs).max() / ws(t0 + T))
        # (iii) potential inequality with arbitrary prediction m_t chosen before g_t
        Q = Qs.copy(); ok = -np.inf
        for k in range(1, T + 1):
            t = t0 + k; b = disc(t - 1) * Q; m = rng.uniform(-1, 1, n); z = np.maximum(0., b + m)
            x = z / z.sum() if z.sum() > 0 else np.full(n, 1. / n)
            q = rng.uniform(-1, 1, n); gg = q - x @ q
            Qn = np.maximum(0., b + gg)
            ok = max(ok, Qn @ Qn - (b @ b + gg @ gg + .5 * (gg - m) @ (gg - m))); Q = Qn
        worst[2] = max(worst[2], ok)
    print(f'F107 (random sequences, {trials} trials): max violation of'
          f' (i) L_T <= w_T Q_T + sum_k [L_tau_k]_+ (RM+ with windows) = {worst[0]:.2e};'
          f' (ii) #88 interval inequality from a nonnegative start (normalized by w_T) = {worst[1]:.2e};'
          f' (iii) ||Q_t||^2 <= d^2||Q_(t-1)||^2 + ||g||^2 + ||g - m||^2/2 = {worst[2]:.2e}')

# ------------------------------------------------------------------------------- F110

def hist_terms(G, p, i, a, b0, b1):
    """(chance prob, opponent sequence, continuation value for p after action a) for each history of row i."""
    g = G.g; out = []
    deep = [False]
    def val(st):
        if g.terminal(st): return g.utility(st) * (1 if p == 0 else -1)
        ch = g.chance(st)
        if ch is not None: return sum(pr * val(t) for pr, t in ch)
        q = g.player(st); b = (b0 if q == 0 else b1)[G.ikey[q][g.infoset(st)]]; deep[0] = True
        return sum(pr * val(t) for pr, (_, t) in zip(b, g.actions(st)) if pr > 0)
    def walk(st, cp, so):
        if g.terminal(st): return
        ch = g.chance(st)
        if ch is not None:
            for pr, t in ch: walk(t, cp * pr, so)
            return
        q = g.player(st); j = G.ikey[q][g.infoset(st)]; I = G.iset[q][j]
        acts = g.actions(st)
        if q == p and j == i: out.append((cp, so, val(acts[a][1])))
        for k, (_, t) in enumerate(acts): walk(t, cp, I['seqs'][k] if q != p else so)
    walk(g.root(), 1., 0)
    return out, deep[0]

def f110(T=120):
    print('\nF110: incremental completion. Terms c(h) frozen at window start; checked against the engine each step,'
          ' split by whether the pruned subtree D contains decisions')
    for name, gm in (('KP13', Kuhn(13)), ('Leduc', Leduc())):
        G = efg(gm); c = P(G, 'pdcfr+', 'brown', prune='rbp'); store = {}; worst = {False: 0., True: 0.}; n = {False: 0, True: 0}
        for _ in range(T):
            c.step()
            for p in (0, 1):
                bp = c.beh(p); bo = c.beh(1 - p)
                for key in list(c.pr[p]):
                    i, a = key
                    if (p, key) not in store:
                        b0, b1 = (bp, bo) if p == 0 else (bo, bp)
                        store[(p, key)] = hist_terms(G, p, i, a, b0, b1)         # c(h) at window start (reused)
                    terms, deep = store[(p, key)]
                    if n[deep] > 400: continue
                    r_o = G.realization(1 - p, bo)
                    pred = sum(cp * r_o[so] * v for cp, so, v in terms)
                    q, _ = c.cfv(p, r_o, bp); s = G.iset[p][i]['seqs'][a]
                    worst[deep] = max(worst[deep], abs(pred - q[s])); n[deep] += 1
            for pk in [k for k in store if k[1] not in c.pr[k[0]]]: del store[pk]
        print(f'   {name}: max |sum_h w_s(h) c(h) - q_s(I,a)| over (window, step) checks: subtree without decisions'
              f' ({n[False]} checks) {worst[False]:.1e}; subtree with opponent/own decisions ({n[True]} checks) {worst[True]:.1e}')
    # exact reactivation: the pruned action's own retained regret is updated from the incremental g_s(a) (closed window),
    # so it resets and reactivates exactly when unpruned C would; only rows inside D stay frozen (empty for Kuhn leaves)
    class Exact(P):
        def seat(self, p, r_o, bp, t, w):
            keep = dict(self.pr[p]); self.pr[p] = {}
            q, V = P.seat(self, p, r_o, bp, t, w)                    # full C update for every non-frozen row
            for key, val in keep.items():
                i, a = key
                if self.R[p][i][a] > 0:                              # reset happened: reactivate now
                    s = self.G.iset[p][i]['seqs'][a]
                    for j in self.sub[p][s]: self.frozen[p].discard(j)
                    self.reacts += 1
                else: self.pr[p][key] = val
            return q, V
        def catch_up(self, p, key, snap):
            i, a = key; del self.pr[p][key]; s = self.G.iset[p][i]['seqs'][a]
            for j in self.sub[p][s]: self.frozen[p].discard(j)
    for name, gm, T in (('KP13', Kuhn(13), 300), ('Leduc', Leduc(), 100)):
        G = efg(gm); u = P(G, 'pdcfr+', 'brown'); ex = Exact(G, 'pdcfr+', 'brown', prune='rbp'); first = None
        for t in range(1, T + 1):
            u.step(); ex.step()
            same = all(np.array_equal(u.beh(p)[i], ex.beh(p)[i]) for p in (0, 1) for i in u.beh(p))
            if not same and first is None: first = t
        print(f'   {name}: a\'s own regret updated exactly each step, rows of D frozen; vs unpruned C-PDCFR+ ({T} iterations): first policy difference at'
              f' {first} (None = identical throughout); windows {len(ex.windows)}, reactivations {ex.reacts}')

# ------------------------------------------------------------------------------- initialization

def init_exp():
    print('\nI. Nonzero initial state for #88 (KP13): random inconsistent Q_0 (entries U[0, s]) injected at clock t0')
    c_inf = lambda t0: np.prod([disc(t) ** 2 for t in range(t0, 200000)])
    print('   discount-product factor c(t0) = prod_{t >= t0} d_t^2: ' +
          ', '.join(f't0={t0}: {c_inf(t0):.3f}' for t0 in (0, 1, 2, 10, 100, 1000)))
    G = efg(Kuhn(13)); rng = np.random.default_rng(3)
    base = P(G, 'pdcfr+', 'clip')
    for _ in range(200): base.step()
    for s in (1., 10., 100.):
        row = []
        for t0 in (0, 10, 100):
            c = P(G, 'pdcfr+', 'clip')
            for p in (0, 1):
                for i in range(len(c.R[p])): c.R[p][i] = rng.uniform(0, s, len(c.R[p][i])); c.Z[p][i] = c.R[p][i].copy()
            c.t = t0
            for _ in range(200): c.step()
            # the averages only contain post-injection iterates (W counts only them): compare with cold at 200
            row.append(f't0={t0}: {c.nc_avg():.2e}')
        print(f'   scale {s:5g}: NC after 200 iterations ' + ', '.join(row) + f' (cold {base.nc_avg():.2e})')
    c = P(G, 'pdcfr+', 'clip')
    for p in (0, 1):
        for i in range(len(c.R[p])): c.R[p][i] = rng.uniform(0, 100, len(c.R[p][i])); c.Z[p][i] = np.zeros_like(c.R[p][i])
    c.step(); d = P(G, 'pdcfr+', 'clip'); d.step()
    same = all(np.array_equal(c.R[p][i], d.R[p][i]) for p in (0, 1) for i in range(len(c.R[p])))
    print(f'   clock reset (t0 = 0) with zero initial prediction: state after one iteration equals the cold state: {same}')

# ------------------------------------------------------------------------------- prediction mechanism and lambda

SKEW = 3.   # first policy seeded through the initial prediction only (Z_0); the clock reset (d_0 = 0) keeps the rest cold

def seed(c):
    for p in (0, 1):
        for i in range(len(c.Z[p])):
            z = np.ones(len(c.Z[p][i])); z[0] = SKEW; c.Z[p][i] = z

class L(P):
    """#88 PDCFR+ with prediction coefficient lambda (fixed) or 'ls' (per-row past-measurable least squares, FTL on
    the squared prediction loss l_t(lam) = ||g_t - lam g_{t-1}||^2)."""
    def __init__(self, G, lam=1., simul=False, metrics=False):
        super().__init__(G, 'pdcfr+', 'clip'); self.lam = lam; self.simul = simul; self.metrics = metrics; seed(self)
        z = lambda: [[np.zeros(len(I['seqs'])) for I in G.iset[p]] for p in (0, 1)]
        self.gprev = z(); self.Sgm = [np.zeros(len(G.iset[p])) for p in (0, 1)]; self.Smm = [np.zeros(len(G.iset[p])) for p in (0, 1)]
        self.lr = [np.ones(len(G.iset[p])) for p in (0, 1)]
        self.depth = [np.array([len(G.iset_pub[p][i]) for i in range(len(G.iset[p]))]) for p in (0, 1)]
        self.A = {}; self.lams = []; self.supp = [0, 0]; self.tv = []; self.prev_r = [None, None]
    def acc(self, key, **kv):
        d = self.A.setdefault(key, {})
        for k, v in kv.items(): d[k] = d.get(k, 0.) + v
    def update_row(self, p, i, g, t):
        Qp = self.R[p][i]; b = disc(t - 1) * Qp; m = self.gprev[p][i]
        lam = self.lr[p][i] if self.lam == 'ls' else self.lam
        Rn = np.maximum(0., b + g); self.R[p][i] = Rn
        if self.metrics and t > 2:
            kv = dict(gg=g @ g, mm=m @ m, gm=g @ m, e=np.sum((g - lam * m) ** 2), nm=lam * np.linalg.norm(m),
                      nb=np.linalg.norm(b), clip=np.sum(b + g < 0), n=len(g))
            self.acc('all', **kv); self.acc(int(self.depth[p][i]), **kv)
        self.Sgm[p][i] += g @ m; self.Smm[p][i] += m @ m
        if self.lam == 'ls': self.lr[p][i] = float(np.clip(self.Sgm[p][i] / self.Smm[p][i], 0., 1.)) if self.Smm[p][i] > 0 else 1.
        lam_next = self.lr[p][i] if self.lam == 'ls' else self.lam
        if self.metrics and self.lam == 'ls': self.lams.append(lam_next)
        self.gprev[p][i] = g
        zo = self.Z[p][i] > 0
        self.Z[p][i] = np.maximum(0., disc(t) * Rn + lam_next * g)
        if self.metrics: self.supp[0] += int(np.any(zo != (self.Z[p][i] > 0))); self.supp[1] += 1
    def step(self):
        if self.metrics:
            r = [self.G.realization(p, self.beh(p)) for p in (0, 1)]
            if self.prev_r[0] is not None:
                self.tv.append(np.mean([np.abs(r[p] - self.prev_r[p]).sum() / np.abs(r[p]).sum() for p in (0, 1)]))
            self.prev_r = r
        if not self.simul: return super().step()
        G = self.G; self.t += 1; t = self.t; w = self.w(t)
        b0, b1 = self.beh(0), self.beh(1); x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        self.seat(0, y_t, b0, t, w); self.seat(1, x_t, b1, t, w)
        self.avg[0] += w * x_t; self.avg[1] += w * y_t; self.W += w

GAMES = lambda Ts, Tk, Tl: (('MP', Matrix(MP), Ts), ('RPS', Matrix(RPS), Ts), ('RPS*', Matrix(RPS_STAR), Ts),
                            ('KP3', Kuhn(3), Ts), ('KP13', Kuhn(13), Tk), ('Leduc', Leduc(), Tl))

def summ(d):
    return (d['e'] / d['gg'], d['gm'] / np.sqrt(d['gg'] * d['mm']), d['gm'] / d['mm'], d['nm'] / max(d['nb'], 1e-300),
            d['clip'] / d['n'])

def mech(Ts=1000, Tk=1000, Tl=300):
    print(f'\nM. Prediction mechanism (#88 PDCFR+; first policy skewed {SKEW}:1:... via Z_0 only). Aggregates over rows'
          ' and iterations t > 2 (sums before ratios): e = sum||g-m||^2/sum||g||^2 (lambda = 1 prediction error; < 1 means'
          ' the prediction helps the potential), rho = aggregate cos(g_t, g_t-1), lam* = sum<g,m>/sum||m||^2 (best fixed'
          ' lambda for the potential), |m|/|dQ|, clipped fraction, support changes per row update, reach TV per iteration')
    for name, gm, T in GAMES(Ts, Tk, Tl):
        G = efg(gm); out = []
        for lam in (1., 0.):
            c = L(G, lam, metrics=True); early = None
            for t in range(1, T + 1):
                c.step()
                if t == T // 10: early = {k: dict(v) for k, v in c.A.items()}
            out.append(f'lam {lam:g}: NC avg {c.nc_avg():.2e} cur {c.nc_cur():.2e}')
            if lam == 1.:
                e, rho, ls, mag, clip = summ(c.A['all']); e1, rho1, ls1, _, _ = summ(early['all'])
                met = (f'e {e:.2f} (first {T // 10}: {e1:.2f}), rho {rho:+.2f} ({rho1:+.2f}), lam* {ls:.2f} ({ls1:.2f}),'
                       f' |m|/|dQ| {mag:.2f}, clipped {clip:.2f}, support changes {c.supp[0] / c.supp[1]:.3f},'
                       f' reach TV {np.mean(c.tv):.3f}')
                depth = ', '.join(f'd{k}: e {summ(v)[0]:.2f} rho {summ(v)[1]:+.2f} lam* {summ(v)[2]:.2f}'
                                  for k, v in sorted((k, v) for k, v in c.A.items() if k != 'all'))
        print(f'   {name:5s} ({T} it): ' + '; '.join(out) + f'\n         {met}\n         by depth: {depth}')

def alt_exp(Tk=1000, Tl=300):
    print('\nA. Alternating vs simultaneous updates (average NC)')
    for name, gm, T in (('RPS*', Matrix(RPS_STAR), 1000), ('KP13', Kuhn(13), Tk), ('Leduc', Leduc(), Tl)):
        G = efg(gm); row = []
        for lam in (1., 0.):
            for simul in (False, True):
                c = L(G, lam, simul)
                for _ in range(T): c.step()
                row.append(f'lam {lam:g} {"simul" if simul else "alt"}: {c.nc_avg():.2e}')
        print(f'   {name}: ' + '; '.join(row))

def lam_exp(Ts=1000, Tk=1000, Tl=800):
    print('\nN. Fixed lambda vs adaptive least-squares lambda (matched iterations = matched traversal work; the adaptive rule'
          ' adds O(row size) arithmetic per row update): average NC at T/4 / T')
    for name, gm, T in GAMES(Ts, Tk, Tl):
        G = efg(gm); row = []; marks = (T // 4, T)
        for lam in (0., .25, .5, .75, 1., 'ls'):
            c = L(G, lam, metrics=(lam == 'ls')); r = []
            for t in range(1, T + 1):
                c.step()
                if t in marks: r.append(f'{c.nc_avg():.1e}')
            extra = f' (mean lambda {np.mean(c.lams):.2f})' if lam == 'ls' else ''
            row.append(f'{lam}: ' + '/'.join(r) + extra)
        print(f'   {name:5s} at {marks[0]}/{marks[1]}: ' + '; '.join(row))

if __name__ == '__main__':
    f107(); f110(); init_exp(); mech(); alt_exp(); lam_exp()
