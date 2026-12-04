# SPDX-License-Identifier: BSL-1.0
"""Staleness S_t and reduced-game alternation R_t on the existing exact-LP trajectories (docs/g5-staleness.md).

Trajectories: the exact-LP cells of #134/#135 (best-response leaves and on-policy leaves), KP13 and LP3, unchanged.
Per round, after seat 0's half-step, a separate diagnostic LP re-solves the continuation at the intermediate trunks
(x^f_t, y_t). With V(x, y) the continuation-equilibrium value for seat 0:

  V(x_t, y_t)   = r0B          (seat 0 BR-leaf root vs y_t + C_t)         ; also -r1preB (check E_eq ~ 0)
  V(x^f_t, y_t) = r0B'         (seat 0 BR-leaf root, trunk x^f_t, vs y_t + C'_t)  ; also -r1B' (check E'_eq ~ 0)
  R_t = r0B - r0B'             (seat-0 values only)
  S_t = r1B - r1B'             (seat-1 values only: BR vs stale C_t,0 minus BR vs fresh C'_t,0; claimed >= 0)
  check  A_t = r1B - r1preB = R_t + S_t + (E'_eq - E_eq)
The diagnostic LP has its own solver instance and touches no optimizer state; the final NC and bound are compared
with the #135 values to confirm the trajectory is unchanged.
"""
import sys, json, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('g5x', 'g5y'): sys.path.insert(0, str(here.parent / d))
import numpy as np
import g5x_diagnostics as gx
from g5x_diagnostics import LPResolve, W
from g5y_factorial import Diag2

class Diag3(Diag2):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.rec = []; self.diag_lp = None
    def step(self):
        G, ev = self.G, self.ev; self._pl = 0.; self._z = [0, 0]
        if self.diag_lp is None: self.diag_lp = LPResolve(G, ev, self.trunk)
        t = self.t + 1; w = W(t)
        tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
        self.t = t
        cont = self.resolver.solve(tb); self.rho = [{**self.rho[p], **cont[p]} for p in (0, 1)]; self.conts.append(cont)
        b0, b1 = self.beh(0), self.beh(1); x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        r0B = ev.run(0, y_t, b0, self.trunk[0])[0]; r1preB = ev.run(1, x_t, b1, self.trunk[1])[0]
        r0, d0 = self.seat(0, y_t, b0, t)
        b0n = self.beh(0); x_n = G.realization(0, b0n)
        r1B = ev.run(1, x_n, b1, self.trunk[1])[0]
        # ---- diagnostic: fresh continuation at the intermediate trunks (x^f_t, y_t); no state is modified
        tbm = [{i: self.pol(0, i) for i in self.trunk[0]}, tb[1]]
        c2 = self.diag_lp.solve(tbm)
        b0p = {**b0n, **c2[0]}; b1p = {**b1, **c2[1]}
        r0Bp = ev.run(0, G.realization(1, b1p), b0p, self.trunk[0])[0]
        r1Bp = ev.run(1, G.realization(0, b0p), b1, self.trunk[1])[0]
        self.rec.append((t, w, r0B - r0Bp, r1B - r1Bp, r0B + r1preB, r0Bp + r1Bp, r1B - r1preB))
        # ---- trajectory continues exactly as in g5y Diag2
        r1, d1 = self.seat(1, x_n, b1, t)
        self.EB += w * (r0B + r1preB); self.AB += w * (r1B - r1preB); self.GB += w * (r0B + r1B)
        self.played += w * self._pl; self.z_types.append(self._z[0]); self.z_gap.append(self._z[1])
        self.sum_x += w * x_t; self.sum_xf += w * x_n; self.sum_y += w * y_t; self.Wsum += w
        self.Gam += w * (r0 + r1); self.Def += w * (d0 + d1)

def run(name, learn):
    holder = {}; orig = Diag3.__init__
    def init(self, *a, **k): orig(self, *a, **k); holder['s'] = self
    base = gx.Diag; Diag3.__init__ = init; gx.Diag = Diag3
    try: o = gx.run(name, learn, 'LP')
    finally: Diag3.__init__ = orig; gx.Diag = base
    s = holder['s']; R = np.array(s.rec); Wt = s.Wsum; o['AltB'] = s.AB / Wt
    t, w, Rt, St, E, Ep, A = R.T
    res = A - (Rt + St + Ep - E)
    T = len(t); q = [slice(k * T // 4, (k + 1) * T // 4) for k in range(4)]
    o.update(sumR=float(w @ Rt / Wt), sumS=float(w @ St / Wt), absR=float(w @ abs(Rt) / Wt), absS=float(w @ abs(St) / Wt),
             maxR=float(abs(Rt).max()), maxS=float(St.max()), minS=float(St.min()), nneg=int((St < 0).sum()),
             nneg_tol=int((St < -1e-9).sum()), maxE=float(max(abs(E).max(), abs(Ep).max())), maxres=float(abs(res).max()),
             quarters=[(float(w[k] @ Rt[k] / w[k].sum()), float(w[k] @ St[k] / w[k].sum()),
                        float(abs(Rt[k]).max()), float(St[k].max())) for k in q],
             diag_lp_secs=s.diag_lp.secs, traj_lp_secs=s.resolver.secs, n_lp=2 * T,
             lp_size=lp_size(s.G, s.trunk))
    return o

def lp_size(G, trunk):
    """Variables / constraints of one seat's continuation LP (seat 0 and seat 1)."""
    out = []
    for s in (0, 1):
        o = 1 - s; nv = G.n[s] + len(G.iset[o])
        nub = sum(len(G.iset[o][I]['seqs']) for I in range(len(G.iset[o])) if I not in trunk[o])
        neq = sum(1 for I in range(len(G.iset[o])) if I in trunk[o]) + 1 + len(G.iset[s])
        out.append((nv, nub, neq))
    return out

if __name__ == '__main__':
    ref = {(o['name'], o['learn'], o['solver']): o for o in json.load(open(here.parent / 'g5y' / 'g5y_factorial.json'))}
    res = []
    for name in ('KP13', 'LP3'):
        for learn in ('br', 'onpolicy'):
            o = run(name, learn); r = o['rows'][-1]; rr = ref[(name, learn, 'LP')]['rows'][-1]
            same = all(abs(a - b) <= 1e-12 * (1 + abs(b)) for a, b in zip(r[3:], rr[3:]))
            print(f"{name} {learn:8s} LP: trajectory identical to #135: {same} (NC {r[3]:.6e}, bound {r[4]:.6e});"
                  f" ledger/W {r[7]:.3e}, Gamma/W {r[8]:.3e}, D/W {r[9]:.3e}, A^B/W {o['AltB']:.3e}", flush=True)
            print(f"    R: signed {o['sumR']:+.3e}, |.| {o['absR']:.3e}, max|R_t| {o['maxR']:.3e};"
                  f"  S: signed {o['sumS']:+.3e}, |.| {o['absS']:.3e}, max S_t {o['maxS']:.3e}, min S_t {o['minS']:+.2e}"
                  f" (S_t < 0: {o['nneg']} rounds, < -1e-9: {o['nneg_tol']})", flush=True)
            print(f"    checks: max |E_eq|, |E'_eq| {o['maxE']:.1e}; max |A_t - (R_t + S_t + E'_eq - E_eq)| {o['maxres']:.1e}",
                  flush=True)
            print('    quarters (weighted mean R, weighted mean S, max|R|, max S): ' +
                  '; '.join(f'Q{k + 1} {a:+.2e} {b:+.2e} {c:.1e} {d:.1e}' for k, (a, b, c, d) in enumerate(o['quarters'])),
                  flush=True)
            print(f"    diagnostic LP work: {o['n_lp']} LPs, {o['diag_lp_secs']:.1f} s (trajectory LPs {o['traj_lp_secs']:.1f} s);"
                  f" per-seat LP size (vars, ineq, eq) {o['lp_size']}", flush=True)
            o.pop('rows', None); res.append(o)
    json.dump(res, open(here / 'g5z_staleness.json', 'w'))
