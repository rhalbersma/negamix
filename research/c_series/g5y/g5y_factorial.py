# SPDX-License-Identifier: BSL-1.0
"""G5 factorial (docs/g5-factorial.md): learning leaves {br, onpolicy} x continuation {K8, LP} on the G5
balanced-shallow control (same seed, horizons, #88). Cell (onpolicy, LP) is new; the other three reproduce #134.

Extra instrumentation over g5x (which is imported unchanged):
  Gamma^B decomposition along every trajectory (BR-leaf roots): E_eq = r0 + r1_pre, A = r1 - r1_pre
  discrepancy split: played  = sum_J x_T(J) (B_J - l_J)      (trunk plan actually played)
                     offpath = D_t - played                   (max-plan excess)
  zero-reach audit:  boundary types with positive rival mass and zero own trunk reach, and those with B_J > l_J
"""
import sys, json
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'g5x'))
import numpy as np
import g5x_diagnostics as gx
from g5x_diagnostics import Diag, run as _run, W

class Diag2(Diag):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.EB = 0.; self.AB = 0.; self.GB = 0.; self.played = 0.; self.Dw = 0.
        self.z_types = []; self.z_gap = []; self.z_gapsum = 0.; self._pl = 0.; self._z = [0, 0]; self.pl_seat = [0., 0.]
    def seat(self, p, r_o, bp, t):
        root, dmax = super().seat(p, r_o, bp, t)
        G, ev = self.G, self.ev; rp = G.realization(p, bp)
        _, _, VB, M = ev.run(p, r_o, bp, self.trunk[p])
        for J in self.bnd[p]:
            l = self.prev_l[p][J]; gap = VB[J] - l; xJ = rp[G.iset[p][J]['parent']]
            self._pl += xJ * gap; self.pl_seat[p] += W(t) * xJ * gap
            if M[J] > 0 and xJ < 1e-12:
                self._z[0] += 1
                if gap > 1e-9: self._z[1] += 1; self.z_gapsum += W(t) * gap
        self.Dw += W(t) * dmax
        return root, dmax
    def step(self):
        G, ev = self.G, self.ev; self._pl = 0.; self._z = [0, 0]
        t = self.t + 1; w = W(t)
        tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
        # replicate Diag.step exactly, adding BR-leaf roots
        self.t = t
        cont = self.resolver.solve(tb); self.rho = [{**self.rho[p], **cont[p]} for p in (0, 1)]; self.conts.append(cont)
        b0, b1 = self.beh(0), self.beh(1); x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        r0B = ev.run(0, y_t, b0, self.trunk[0])[0]; r1preB = ev.run(1, x_t, b1, self.trunk[1])[0]
        r0, d0 = self.seat(0, y_t, b0, t)
        b0n = self.beh(0); x_n = G.realization(0, b0n)
        r1B = ev.run(1, x_n, b1, self.trunk[1])[0]
        r1, d1 = self.seat(1, x_n, b1, t)
        self.EB += w * (r0B + r1preB); self.AB += w * (r1B - r1preB); self.GB += w * (r0B + r1B)
        self.played += w * self._pl; self.z_types.append(self._z[0]); self.z_gap.append(self._z[1])
        self.sum_x += w * x_t; self.sum_xf += w * x_n; self.sum_y += w * y_t; self.Wsum += w
        self.Gam += w * (r0 + r1); self.Def += w * (d0 + d1)

def run(name, learn, solver):
    gx.Diag = Diag2                                   # instrumented subclass, same update semantics
    s_holder = {}
    orig = Diag2.__init__
    def init(self, *a, **k): orig(self, *a, **k); s_holder['s'] = self
    Diag2.__init__ = init
    try: o = _run(name, learn, solver)
    finally: Diag2.__init__ = orig; gx.Diag = Diag
    s = s_holder['s']; Wt = s.Wsum; n = len(s.z_types) // 2
    o.update(EeqB=s.EB / Wt, AltB=s.AB / Wt, GamB=s.GB / Wt, played=s.played / Wt, offpath=(s.Dw - s.played) / Wt,
             played0=s.pl_seat[0] / Wt, played1=s.pl_seat[1] / Wt, z_types=float(np.mean(s.z_types[n:])), z_gap=float(np.mean(s.z_gap[n:])), z_gapsum=s.z_gapsum / Wt)
    return o

CELLS = [('br', 'K8'), ('br', 'LP'), ('onpolicy', 'K8'), ('onpolicy', 'LP')]

def factorial(res):
    """Main and interaction effects on log10 scale (positive = larger = worse for NC/bound)."""
    keys = [('NC', lambda o: o['rows'][-1][3]), ('bound', lambda o: o['rows'][-1][4]), ('ledger/W', lambda o: o['rows'][-1][7])]
    for name in sorted(set(o['name'] for o in res)):
        cell = {(o['learn'], o['solver']): o for o in res if o['name'] == name}
        for k, f in keys:
            m = {c: np.log10(f(cell[c])) for c in cell}
            sb, so = m[('br', 'LP')] - m[('br', 'K8')], m[('onpolicy', 'LP')] - m[('onpolicy', 'K8')]
            lk, ll = m[('onpolicy', 'K8')] - m[('br', 'K8')], m[('onpolicy', 'LP')] - m[('br', 'LP')]
            print(f'{name} log10 {k:8s}: LP effect | BR leaves {sb:+.3f}, | on-policy {so:+.3f}; on-policy effect | K8'
                  f' {lk:+.3f}, | LP {ll:+.3f}; interaction {so - sb:+.3f}', flush=True)

if __name__ == '__main__':
    res = []
    for name in sys.argv[1:] or ['KP13', 'LP3']:
        for learn, solver in CELLS:
            o = run(name, learn, solver); gx.report(o); res.append(o)
            print(f"    Gamma^B along trajectory {o['GamB']:.3e} = E_eq {o['EeqB']:.3e} + A {o['AltB']:.3e};"
                  f" discrepancy played {o['played']:.3e} (seat 0 {o['played0']:.2e}, seat 1 {o['played1']:.2e}), off-path {o['offpath']:.3e}; zero-own-reach types with"
                  f" rival mass {o['z_types']:.1f}/round, of which B > l {o['z_gap']:.1f}/round"
                  f" (weighted gap {o['z_gapsum']:.3e})", flush=True)
    for o in res: o.pop('rows_full', None)
    json.dump(res, open(here / 'g5y_factorial.json', 'w'))
    factorial(res)
