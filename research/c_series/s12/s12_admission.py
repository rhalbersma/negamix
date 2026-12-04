# SPDX-License-Identifier: BSL-1.0
"""S12 exact tabular fixtures: neural proposal admission into #88 PDCFR+ (alternating, played mode).
docs/s12-proposal-admission.md. Proposals are tabular stand-ins for a frozen network: an exact equilibrium, a perturbed
equilibrium and an earlier strategic iterate. No neural training.

Played mode (as in #105's Played admission): each seat plays sigma' = mix(rec, proposal); regrets, prediction and the
realization average are all computed against the played policy; seat 1 faces seat 0's updated recommendation.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'c5'))
import numpy as np
from c5_efg import Matrix, Kuhn, Leduc, RPS_STAR
from c5_warm import efg
from c5_pred_prune import P, disc, MP, RPS

LAG = 16; FIT_ERR = .02
PASS_ROUND = 6          # #88 accounting: forward + evaluate + forward per seat
PASS_BR = 1             # one best-response pass for one seat

SKEW = 3.
def seed(c):                       # first policy skewed through Z_0 only; the clock reset (d_0 = 0) keeps the rest cold
    for p in (0, 1):
        for i in range(len(c.Z[p])):
            z = np.ones(len(c.Z[p][i])); z[0] = SKEW; c.Z[p][i] = z

class Adm(P):
    def __init__(self, G, prop, ctrl='zero', alpha=0., space='beh', every=1, kappa=.5, check=True):
        super().__init__(G, 'pdcfr+', 'clip')
        self.prop, self.ctrl, self.a, self.space, self.every, self.kappa, self.check = prop, ctrl, alpha, space, every, kappa, check
        if not (isinstance(prop, tuple) and prop[0] == 'loop'): self.Xp = [G.realization(p, prop[p]) for p in (0, 1)]
        self.gprev = [[np.zeros(len(I['seqs'])) for I in G.iset[p]] for p in (0, 1)]
        self.A = 0.; self.avgf0 = np.zeros(G.n[0])
        self.Pot = 0.; self.Pot0 = 0.; self.extra = 0; self.alog = []; self.Dsum = 0.; self.Ssum = 0.
        self.adv = [np.zeros(len(G.iset[p])) for p in (0, 1)]                 # stale local advantage per row
        if ctrl in ('slack', 'local', 'cert'): self.a = 1.
        self.loop = isinstance(prop, tuple) and prop[0] == 'loop'; self.lagged = None
        if self.loop:
            self.noise = prop[1]; self.prop = [{i: np.full(len(I['seqs']), 1. / len(I['seqs'])) for i, I in enumerate(G.iset[p])}
                                              for p in (0, 1)]
            self.Xp = [G.realization(p, self.prop[p]) for p in (0, 1)]
        seed(self)
        self.gprev = [[z.copy() for z in self.Z[p]] for p in (0, 1)]       # m_1 = Z_0 - d_0 Q_0 = Z_0 (first prediction)
    def wk(self): return PASS_ROUND * self.t + self.extra
    def refresh(self):
        # closed-loop model: the 'network' is refitted every LAG rounds to the played average LAG rounds ago,
        # with a fixed fit error (mixture with a fixed random policy, weight FIT_ERR)
        if self.t % LAG == 0 and self.W > 0:
            x, y = self.average(); snap = [self.G.behaviour(0, x), self.G.behaviour(1, y)]
            if self.lagged is not None:
                self.prop = [{i: (1 - FIT_ERR) * self.lagged[p][i] + FIT_ERR * self.noise[p][i] for i in self.lagged[p]}
                             for p in (0, 1)]
                self.Xp = [self.G.realization(p, self.prop[p]) for p in (0, 1)]
            self.lagged = snap
    def rec(self, p): return P.beh(self, p)
    def mix(self, p, rec, a):
        if a == 0: return rec
        if self.ctrl == 'local':                                             # per-row admission from stale advantage
            return {i: (a * self.prop[p][i] + (1 - a) * rec[i]) if self.adv[p][i] > 0 else rec[i] for i in rec}
        if self.space == 'beh':
            return {i: (1 - a) * rec[i] + a * self.prop[p][i] for i in rec}
        X = (1 - a) * self.G.realization(p, rec) + a * self.Xp[p]
        return self.G.behaviour(p, X)
    def choose(self):
        if self.t % self.every: return 0.
        if self.ctrl == 'exact':                                             # exact improvement of the new average
            G = self.G; best = (np.inf, 0.); w = self.w(self.t + 1)
            rec = [self.rec(0), self.rec(1)]
            for a in (0., .25, .5, 1.):
                X = [(1 - a) * G.realization(p, rec[p]) + a * self.Xp[p] for p in (0, 1)]
                nx = [(self.avg[p] + w * X[p]) / (self.W + w) for p in (0, 1)]
                best = min(best, (G.nashconv(nx[0], nx[1]), a)); self.extra += 2 * PASS_BR
            return best[1]
        return self.a
    def step(self):
        if self.loop: self.refresh()
        G = self.G; self.t += 1; t = self.t; w = self.w(t)
        a = self.choose(); self.alog.append(a)
        D = 0.; S = 0.; pl = {}; z0 = {}
        rec0 = self.rec(0); z0[0] = {i: self.row(0, i)[1].sum() for i in rec0}
        b0 = self.mix(0, rec0, a); rec1 = self.rec(1); z0[1] = {i: self.row(1, i)[1].sum() for i in rec1}
        b1 = self.mix(1, rec1, a)
        x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        for p, (rec, b, r_o) in enumerate(((rec0, b0, y_t), (rec1, b1, None))):
            if p == 1:
                x_n = G.realization(0, self.rec(0)); r_o = x_n                   # seat 1 faces seat 0's update
                self.A += w * (G.value(x_t, y_t) - G.value(x_n, y_t))           # alternation term, played vs faced
            q, V = self.seat(p, r_o, b, t, w)
            for i, I in enumerate(G.iset[p]):
                qi = q[I['seqs']]; g = qi - V[i]; m = self.gprev[p][i]
                D += 2 * z0[p][i] * float((rec[i] - b[i]) @ qi)
                S += float(g @ g + .5 * (g - m) @ (g - m))
                self.adv[p][i] = float((self.prop[p][i] - rec[i]) @ qi)
                self.gprev[p][i] = g
        self.avg[0] += w * x_t; self.avg[1] += w * y_t; self.W += w; self.avgf0 += w * x_n
        dd = disc(t - 1) ** 2
        self.Pot = dd * self.Pot + S + D; self.Pot0 = dd * self.Pot0 + S; self.Dsum += D; self.Ssum += S
        if self.check:
            q2 = sum(float(self.Q(p, i) @ self.Q(p, i)) for p in (0, 1) for i in range(len(G.iset[p])))
            assert q2 <= self.Pot * (1 + 1e-9) + 1e-12, (t, q2, self.Pot)
        if self.ctrl in ('slack', 'local'):                                  # certified potential-slack controller
            self.a = min(1., 2 * self.a) if self.Pot <= (1 + self.kappa) * self.Pot0 else self.a / 4
        if self.ctrl == 'cert':                                              # potential slack AND alternation budget
            ok = self.Pot <= (1 + self.kappa) * self.Pot0 and self.A <= self.kappa * w * np.sqrt(self.Pot0)
            self.a = min(1., 2 * self.a) if ok else self.a / 4
        self.played = (b0, b1)
    def nc_faced(self): return self.G.nashconv(self.avgf0 / self.W, self.avg[1] / self.W)
    def cert(self): return self.cert_ledger() + max(self.A, 0.) / self.W   # (R_x + R_y + A)/W, ledger form
    def nc_played(self):
        b0, b1 = self.played; return self.G.nashconv(self.G.realization(0, b0), self.G.realization(1, b1))

def proposals(G, rng, T_early=16):
    eq = [G.behaviour(p, G.equilibrium(p)) for p in (0, 1)]
    pert = []
    for p in (0, 1):
        d = {}
        for i, I in enumerate(G.iset[p]):
            k = len(I['seqs']); d[i] = .8 * eq[p][i] + .2 * rng.dirichlet(np.ones(k))
        pert.append(d)
    c = P(G, 'pdcfr+', 'clip'); seed(c)
    for _ in range(T_early): c.step()
    x, y = c.average(); early = [G.behaviour(0, x), G.behaviour(1, y)]
    noise = [{i: rng.dirichlet(np.ones(len(I['seqs']))) for i, I in enumerate(G.iset[p])} for p in (0, 1)]
    return {'eq': eq, 'pert': pert, 'early': early, 'loop': ('loop', noise)}

def nc_of(G, pr): return G.nashconv(G.realization(0, pr[0]), G.realization(1, pr[1]))

CTRLS = [('zero', 'zero', 0., 'beh'), ('tiny', 'fixed', 1 / 4096, 'beh'), ('1/16', 'fixed', 1 / 16, 'beh'),
         ('1/2 beh', 'fixed', .5, 'beh'), ('1/2 real', 'fixed', .5, 'real'), ('full', 'fixed', 1., 'beh'),
         ('slack beh', 'slack', 1., 'beh'), ('slack real', 'slack', 1., 'real'), ('local', 'local', 1., 'beh'),
         ('exact', 'exact', 0., 'real'), ('cert', 'cert', 1., 'beh')]

def run(name, gm, T, targets, every=1, ctrls=CTRLS):
    G = efg(gm); rng = np.random.default_rng(0); props = proposals(G, rng)
    print(f'\n{name} ({T} rounds, admission every {every}): proposal NC ' +
          ', '.join(f'{k} {nc_of(G, v):.2e}' for k, v in props.items() if k != 'loop') +
          f'; loop = average {LAG} rounds earlier with fit error {FIT_ERR}', flush=True)
    for pk, pr in props.items():
        print(f'  proposal {pk}:')
        for lab, ctrl, a, sp in ctrls:
            c = Adm(G, pr, ctrl, a, sp, every); hit = {}; hitf = {}
            for _ in range(T):
                c.step(); nc = c.nc_avg(); ncf = c.nc_faced()
                for h, v in ((hit, nc), (hitf, ncf)):
                    for tau in targets:                                      # sustained: stays <= tau until T
                        if v > tau: h.pop(tau, None)
                        elif tau not in h: h[tau] = c.wk()
            ncf, cf = c.nc_faced(), c.cert()
            assert ncf <= cf * (1 + 1e-6) + 1e-12, (lab, ncf, cf)                # certificate check (seat-faced average)
            fmt = lambda h: '/'.join(f'{h[tau]:.0f}' if tau in h else '-' for tau in targets)
            print(f'    {lab:10s} NC played-avg {c.nc_avg():.1e} faced-avg {ncf:.1e} <= cert {cf:.1e} (A/W {c.A / c.W:+.0e})'
                  f' rec-cur {c.nc_cur():.0e} | alpha {np.mean(c.alog):.3f} pot/pot0 {c.Pot / max(c.Pot0, 1e-300):5.1f}'
                  f' +passes {c.extra:4d} | work to {"/".join(f"{x:g}" for x in targets)}: played {fmt(hit)}, faced {fmt(hitf)}',
                  flush=True)

if __name__ == '__main__':
    which = sys.argv[1:] or ['MP', 'RPS', 'RPS*', 'KP3', 'KP13', 'LP3', 'K16']
    T = dict(MP=1000, RPS=1000, RPS_=1000)
    tg = (1e-2, 1e-4, 1e-6)
    if 'MP' in which: run('MP', Matrix(MP), 1000, tg)
    if 'RPS' in which: run('RPS', Matrix(RPS), 1000, tg)
    if 'RPS*' in which: run('RPS*', Matrix(RPS_STAR), 1000, tg)
    if 'KP3' in which: run('KP3', Kuhn(3), 1000, tg)
    if 'KP13' in which: run('KP13', Kuhn(13), 600, tg)
    if 'LP3' in which: run('LP3', Leduc(), 200, (1e-1, 1e-2, 1e-3))
    if 'K16' in which:
        sel = [c for c in CTRLS if c[0] in ('zero', 'tiny', '1/16', 'full', 'slack beh', 'cert')]
        run('KP13', Kuhn(13), 600, tg, every=16, ctrls=sel)
