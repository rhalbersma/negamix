# SPDX-License-Identifier: BSL-1.0
"""S12 proof-audit fixtures (docs/s12-proposal-admission.md, section 7). Reuses s12_admission.Adm unchanged.
(1) Played-average certificate: NC(xbar, ybar) <= (R_x + R_y + A)/W + sum_s |xbar(s) - xbar_f(s)| K(s), K = |A| 1.
(2) Rollback slack controller: the round is redone with alpha = 0 whenever P_t > (1+kappa) P0_t, so the invariant
    holds at every round by construction (cost: one extra round of work per rollback).
(3) Theorem S5 under the alternating schedule: per-seat size of the played gains under full equilibrium admission.
"""
import copy
import numpy as np
from s12_admission import Adm, proposals, PASS_ROUND, efg, Matrix, Kuhn, Leduc, RPS_STAR, MP, RPS

class Roll(Adm):
    def __init__(self, G, prop, **kw):
        super().__init__(G, prop, 'roll', 1., 'beh', 1, **kw); self.a = 1.; self.rollbacks = 0; self.maxratio = 0.
    def step(self):
        save = copy.deepcopy({k: v for k, v in self.__dict__.items() if k != 'G'})
        Adm.step(self)
        if self.Pot > (1 + self.kappa) * self.Pot0 * (1 + 1e-12) + 1e-15:
            for k, v in save.items(): setattr(self, k, v)
            a = self.a; self.a = 0.; Adm.step(self); self.a = a; self.alog[-1] = 0.
            self.extra += PASS_ROUND; self.rollbacks += 1; self.a = self.a / 4
        else:
            self.a = min(1., 2 * self.a)
        self.maxratio = max(self.maxratio, self.Pot / max((1 + self.kappa) * self.Pot0, 1e-300))
        assert self.Pot <= (1 + self.kappa) * self.Pot0 * (1 + 1e-9) + 1e-12

def disc(c):
    K = np.asarray(abs(c.G.A).sum(axis=1)).ravel()
    return float(np.abs(c.avg[0] - c.avgf0) @ K) / c.W

GAMES = (('MP', Matrix(MP), 1000), ('RPS', Matrix(RPS), 1000), ('RPS*', Matrix(RPS_STAR), 1000),
         ('KP3', Kuhn(3), 1000), ('KP13', Kuhn(13), 600), ('LP3', Leduc(), 200))

def part1_2():
    print('(1) played-average certificate and (2) rollback controller')
    viol = 0; n = 0; tight = []
    for name, gm, T in GAMES:
        G = efg(gm); props = proposals(G, np.random.default_rng(0))
        for pk, pr in props.items():
            runs = [(lab, Adm(G, pr, ctrl, a, sp, 1)) for lab, ctrl, a, sp in
                    (('zero', 'zero', 0., 'beh'), ('1/16', 'fixed', 1 / 16, 'beh'), ('1/2', 'fixed', .5, 'beh'),
                     ('full', 'fixed', 1., 'beh'), ('slack', 'slack', 1., 'beh'))] + [('rollback', Roll(G, pr))]
            row = []; hit = {}
            for lab, c in runs:
                for _ in range(T):
                    c.step()
                    if lab in ('zero', 'rollback'):
                        v = c.nc_faced(); tau = 1e-4 if name != 'LP3' else 1e-1
                        if v > tau: hit.pop(lab, None)
                        elif lab not in hit: hit[lab] = c.wk()
                nc = c.nc_avg(); b = c.cert() + disc(c); n += 1
                if nc > b * (1 + 1e-6) + 1e-12: viol += 1
                if nc > 1e-9: tight.append(nc / b)
                if lab == 'rollback':
                    row.append(f'rollback: faced {c.nc_faced():.1e} played {nc:.1e}, rollbacks {c.rollbacks}/{T},'
                               f' max P/((1+k)P0) {c.maxratio:.3f}, mean alpha {np.mean(c.alog):.3f},'
                               f' work to {1e-4 if name != "LP3" else 1e-1:g} (faced) {hit.get("rollback", "-")} vs zero {hit.get("zero", "-")}')
                elif lab == 'slack':
                    row.append(f'slack (retrospective): final P/((1+k)P0) {c.Pot / ((1 + c.kappa) * c.Pot0):.3f}')
            print(f'   {name:5s} {pk:5s}: ' + '; '.join(row), flush=True)
    print(f'   played-average bound NC(xbar, ybar) <= cert + discrepancy: {n - viol}/{n} hold;'
          f' tightness NC/bound median {np.median(tight):.2f}, min {np.min(tight):.2g}')

def part3():
    print('(3) Theorem S5 under alternation (full admission of the exact equilibrium, 200 rounds): max |played gains|'
          ' per seat over rounds 2..T; seat-0 recommendation exploitability vs faced-average NC')
    for name, gm in (('MP', Matrix(MP)), ('RPS', Matrix(RPS)), ('RPS*', Matrix(RPS_STAR)), ('KP3', Kuhn(3))):
        G = efg(gm); eq = proposals(G, np.random.default_rng(0))['eq']
        c = Adm(G, eq, 'fixed', 1., 'beh', 1); mx = [0., 0.]
        for t in range(200):
            c.step()
            if t >= 1:
                for p in (0, 1): mx[p] = max(mx[p], max(float(np.abs(g).max()) for g in c.gprev[p]))
        x0 = G.realization(0, c.rec(0)); y_eq = G.realization(1, eq[1])
        print(f'   {name:5s}: max|g~| seat 0 {mx[0]:.1e}, seat 1 {mx[1]:.1e}; NC(rec_0, eq_1) {G.nashconv(x0, y_eq):.2e},'
              f' faced-average NC {c.nc_faced():.2e}', flush=True)

if __name__ == '__main__':
    part3(); part1_2()
