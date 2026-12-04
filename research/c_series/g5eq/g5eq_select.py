# SPDX-License-Identifier: BSL-1.0
"""Exact continuation equilibrium sets and selection among them (docs/g5-eq.md).

For seat s at fixed trunks (a fixed PBS), the continuation equilibrium set of s is
   Y*_s = { r_s in the continuation polytope : opponent's best-response value (trunk on-policy) <= v*_s + tol },
written with the same dual variables z as LPResolve (#134, unchanged): z_I >= q(sigma) at opponent continuation
infosets, z_I = sum_a b_I(a) q(sigma_a) at opponent trunk infosets. v*_s is the LPResolve optimum. tol = 1e-9 (1+|v*|).
Selections (each followed by the #137 counterfactual completion, unchanged):
   orig       the LPResolve solution (HiGHS), as in #137/#139
   secondary  minimize a fixed generic linear functional w.r_s over Y*_s (deterministic)
   proximal   minimize ||r_s - r_s,prev||_1 over Y*_s (continuation sequences), then the secondary functional among
              the minimizers (lexicographic, second LP with the distance bounded by d* + tol)
"""
import sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5', 'g5x', 'g5r'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from scipy.optimize import linprog
from g5r_reference import complete, CompletedLP
from g1_depth_limited import boundary

PHI = (5 ** .5 - 1) / 2

class EqLP:
    """Seat-s continuation LP at fixed trunk behaviours tb (both seats)."""
    def __init__(self, G, trunk, tb, s, M):
        self.G, self.trunk, self.s = G, trunk, s; o = 1 - s; ns, nz = G.n[s], len(G.iset[o]); self.ns, self.nz = ns, nz
        nv = ns + nz; Mo = M[1] if o == 1 else M[0]; sign = -1. if o == 1 else 1.
        def q(sg):
            row = np.zeros(nv); row[:ns] = sign * Mo[sg]
            for j in G.children[o][sg]: row[ns + j] += 1.
            return row
        ub, eq, beq = [], [], []
        for I, info in enumerate(G.iset[o]):
            if I in trunk[o]:
                row = np.zeros(nv); row[ns + I] = 1.
                for sg, b in zip(info['seqs'], tb[o][I]): row -= b * q(sg)
                eq.append(row); beq.append(0.)
            else:
                for sg in info['seqs']:
                    row = q(sg); row[ns + I] -= 1.; ub.append(row)
        e0 = np.zeros(nv); e0[0] = 1.; eq.append(e0); beq.append(1.)
        for info in G.iset[s]:
            row = np.zeros(nv); row[info['parent']] = -1.; row[info['seqs']] = 1.; eq.append(row); beq.append(0.)
        fixb = {i: (tb[s][i] if i in trunk[s] else np.full(len(G.iset[s][i]['seqs']), 1. / len(G.iset[s][i]['seqs'])))
                for i in range(len(G.iset[s]))}
        rfix = G.realization(s, fixb); self.bounds = [(0, None)] * ns + [(None, None)] * nz
        self.cont_seqs = [sq for sq in range(1, ns) if G.seq_iset[s][sq] not in trunk[s]]
        for sq in range(1, ns):
            if G.seq_iset[s][sq] in trunk[s]: self.bounds[sq] = (rfix[sq], rfix[sq])
        self.c0 = q(0); self.Aub = np.array(ub); self.Aeq = np.array(eq); self.beq = np.array(beq); self.n_lp = 0
        self.w = np.zeros(nv); self.w[self.cont_seqs] = [((k + 1) * PHI) % 1. + .5 for k in range(len(self.cont_seqs))]
    def lp(self, c, Aub=None, bub=None, extra_bounds=None):
        A = self.Aub if Aub is None else Aub; b = np.zeros(A.shape[0]) if bub is None else bub
        bounds = self.bounds + (extra_bounds or [])
        Aeq = self.Aeq if extra_bounds is None else np.hstack([self.Aeq, np.zeros((self.Aeq.shape[0], len(extra_bounds)))])
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=self.beq, bounds=bounds, method='highs'); self.n_lp += 1
        assert res.status == 0, res.message
        return res
    def value(self):
        res = self.lp(self.c0); self.v = res.fun; self.tol = 1e-9 * (1 + abs(self.v)); return res.x
    def eqset(self, nextra=0):
        """(A_ub, b_ub) for Y*_s with nextra extra columns appended."""
        A = np.vstack([self.Aub, self.c0]); b = np.concatenate([np.zeros(self.Aub.shape[0]), [self.v + self.tol]])
        if nextra: A = np.hstack([A, np.zeros((A.shape[0], nextra))])
        return A, b
    def optimize(self, c):
        """min c.x over Y*_s (c over the LP variables)."""
        A, b = self.eqset(); return self.lp(c, A, b)
    def select(self, mode, prev=None):
        x = self.value()
        if mode == 'orig': return x
        if mode == 'secondary': return self.optimize(self.w).x
        # proximal: L1 distance on continuation sequences, then secondary functional among minimizers
        cs = self.cont_seqs; k = len(cs); nv = self.ns + self.nz
        A, b = self.eqset(k); rows = []; rhs = []
        for j, sq in enumerate(cs):
            r = np.zeros(nv + k); r[sq] = 1.; r[nv + j] = -1.; rows.append(r); rhs.append(prev[sq])
            r = np.zeros(nv + k); r[sq] = -1.; r[nv + j] = -1.; rows.append(r); rhs.append(-prev[sq])
        A2 = np.vstack([A, rows]); b2 = np.concatenate([b, rhs]); c = np.zeros(nv + k); c[nv:] = 1.
        res = self.lp(c, A2, b2, [(0, None)] * k); d = res.fun
        row = np.zeros(nv + k); row[nv:] = 1.
        A3 = np.vstack([A2, row]); b3 = np.concatenate([b2, [d + 1e-7 * (1 + d)]]); c3 = np.concatenate([self.w, np.zeros(k)])
        try: return self.lp(c3, A3, b3, [(0, None)] * k).x[:nv]
        except AssertionError:                          # tie-break infeasible at solver tolerance: keep the proximal point
            self.fallback = getattr(self, 'fallback', 0) + 1; return res.x[:nv]

class SelectingLP(CompletedLP):
    """Drop-in for CompletedLP (#137): exact equilibrium selected by `mode`, then counterfactual completion."""
    def __init__(self, G, ev, trunk, mode):
        super().__init__(G, ev, trunk); self.mode = mode; self.prev = [None, None]; self.eq_err = []
    def solve(self, tb):
        t0 = time.perf_counter(); G = self.G; raw = []
        for s in (0, 1):
            e = EqLP(G, self.trunk, tb, s, self.M)
            m = self.mode if (self.mode != 'proximal' or self.prev[s] is not None) else 'secondary'
            x = e.select(m, self.prev[s]); r = np.maximum(x[:G.n[s]], 0.); self.prev[s] = r; self.n_lp += e.n_lp
            self.fallbacks = getattr(self, 'fallbacks', 0) + getattr(e, 'fallback', 0)
            b = G.behaviour(s, r); raw.append({i: b[i] for i in self.cont[s]})
        self.secs += time.perf_counter() - t0
        t1 = time.perf_counter()
        beh = [{**tb[p], **raw[p]} for p in (0, 1)]; rr = [G.realization(p, beh[p]) for p in (0, 1)]; out = []
        for p in (0, 1):
            bb, n = complete(G, self.trunk[p], beh[p], rr[1 - p], p); self.n_completed += n
            out.append({i: bb[i] for i in self.cont[p]})
        self.comp_secs += time.perf_counter() - t1
        cb = [{**tb[p], **out[p]} for p in (0, 1)]; rc = [G.realization(p, cb[p]) for p in (0, 1)]
        self.eq_err.append(self.ev.run(0, rc[1], cb[0], self.trunk[0])[0] + self.ev.run(1, rc[0], cb[1], self.trunk[1])[0])
        return out
