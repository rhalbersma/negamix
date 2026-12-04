# SPDX-License-Identifier: BSL-1.0
"""G5 follow-up diagnostics (docs/g5-diagnostics.md), on the G5 balanced-shallow control (same seed and horizon).

Arm 1  exact continuation equilibrium: the K-iteration CFR-D re-solve is replaced by an exact sequence-form LP
       equilibrium of the continuation given both trunk behaviours of the round (each seat: minimize the opponent's
       value with the opponent's trunk on-policy and the opponent free below the cut).
Arm 2  separated learning and certification: the trunk's #88 update uses on-policy continuation values at the
       boundary; certification keeps exact best-response leaves through the D term of Theorem G5-D.

Every round asserts NC <= certified bound for both the per-round D and the cumulative D_cum version.
"""
import sys, time, json
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from scipy.optimize import linprog
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from g1_depth_limited import boundary, Eval, DL, Resolve, eq_rho, W
from c5_pred_prune import disc
from g5_selective_schedules import design, Costs

class LPResolve:
    """Exact continuation equilibrium given the round's trunk behaviours (sequence-form LP per seat)."""
    def __init__(self, G, ev, trunk):
        self.G, self.ev, self.trunk = G, ev, trunk
        self.cont = [set(range(len(G.iset[p]))) - trunk[p] for p in (0, 1)]
        self.M = [G.A.toarray(), G.A.T.toarray()]; self.secs = 0.; self.status = []
    def seat_lp(self, s, tb):
        G = self.G; o = 1 - s; ns, no, nz = G.n[s], G.n[o], len(G.iset[o]); nv = ns + nz
        M = self.M[1] if o == 1 else self.M[0]; sign = -1. if o == 1 else 1.
        def q(sg):
            row = np.zeros(nv); row[:ns] = sign * M[sg]
            for j in G.children[o][sg]: row[ns + j] += 1.
            return row
        ub, rhs, eq, beq = [], [], [], []
        for I, info in enumerate(G.iset[o]):
            if I in self.trunk[o]:                                  # opponent trunk: on-policy, z_I = sum b q
                row = np.zeros(nv); row[ns + I] = 1.
                for sg, b in zip(info['seqs'], tb[o][I]): row -= b * q(sg)
                eq.append(row); beq.append(0.)
            else:                                                   # opponent continuation: free best response
                for sg in info['seqs']:
                    row = q(sg); row[ns + I] -= 1.; ub.append(row); rhs.append(0.)
        e0 = np.zeros(nv); e0[0] = 1.; eq.append(e0); beq.append(1.)
        for info in G.iset[s]:
            row = np.zeros(nv); row[info['parent']] = -1.; row[info['seqs']] = 1.; eq.append(row); beq.append(0.)
        fixb = {i: (tb[s][i] if i in self.trunk[s] else np.full(len(G.iset[s][i]['seqs']), 1. / len(G.iset[s][i]['seqs'])))
                for i in range(len(G.iset[s]))}
        rfix = G.realization(s, fixb); bounds = [(0, None)] * ns + [(None, None)] * nz
        for sq in range(1, ns):
            if G.seq_iset[s][sq] in self.trunk[s]: bounds[sq] = (rfix[sq], rfix[sq])
        res = linprog(q(0), A_ub=np.array(ub) if ub else None, b_ub=np.array(rhs) if ub else None,
                      A_eq=np.array(eq), b_eq=np.array(beq), bounds=bounds, method='highs')
        assert res.status == 0, res.message
        b = G.behaviour(s, np.maximum(res.x[:ns], 0.)); return {i: b[i] for i in self.cont[s]}
    def solve(self, tb):
        t0 = time.perf_counter(); out = [self.seat_lp(s, tb) for s in (0, 1)]; self.secs += time.perf_counter() - t0
        return out

class Diag(DL):
    """DL with learning leaves 'br' (G5 control) or 'onpolicy' (Arm 2) and full instrumentation."""
    def __init__(self, *a, learn='br', **k):
        super().__init__(*a, **k); self.learn = learn
        self.Delta = [dict(), dict()]; self.prev_g = [dict(), dict()]; self.prev_l = [dict(), dict()]
        self.Eeq = 0.; self.Alt = 0.; self.pe = []; self.tm = []; self.conts = []
    def seat(self, p, r_o, bp, t):
        G, ev = self.G, self.ev
        _, _, VB, M = ev.run(p, r_o, bp, self.trunk[p])
        e = {}
        if self.learn == 'onpolicy':
            _, _, Von, _ = ev.run(p, r_o, bp, self.trunk[p], onpolicy=True)
            e = {J: Von[J] - VB[J] for J in self.bnd[p]}
        root, q, V, _ = ev.run(p, r_o, bp, self.trunk[p], e)
        w = W(t); dprev, dcur = disc(t - 1), disc(t); pe = 0.
        for i in self.trunk[p]:
            s = G.iset[p][i]['seqs']; gi = q[s] - V[i]
            if i in self.prev_g[p]: pe += float(np.abs(gi - self.prev_g[p][i]).max())
            self.prev_g[p][i] = gi
            Rn = np.maximum(0., dprev * self.Q[p][i] + gi); self.Q[p][i] = Rn
            self.Z[p][i] = np.maximum(0., dcur * Rn + gi); self.L[p][i] += w * gi
        tm = 0.
        for J in self.bnd[p]:
            l = VB[J] + e.get(J, 0.)
            if J in self.prev_l[p]: tm += abs(l - self.prev_l[p][J])
            self.prev_l[p][J] = l; self.Delta[p][J] = self.Delta[p].get(J, 0.) + w * (VB[J] - l)
        self.pe.append(pe); self.tm.append(tm)
        dmax = self.ev.maxplan(p, self.trunk[p], {J: max(0., -v) for J, v in e.items()})
        return root, dmax
    def step(self):
        G = self.G; self.t += 1; t = self.t; w = W(t)
        tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
        cont = self.resolver.solve(tb); self.rho = [{**self.rho[p], **cont[p]} for p in (0, 1)]
        self.conts.append(cont)
        b0, b1 = self.beh(0), self.beh(1)
        x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        r0, d0 = self.seat(0, y_t, b0, t)
        b0n = self.beh(0); x_n = G.realization(0, b0n)
        r1, d1 = self.seat(1, x_n, b1, t)
        if self.learn == 'br':                                       # Gamma = E_eq + A, exactly
            r1pre = self.ev.run(1, x_t, b1, self.trunk[1])[0]
            self.Eeq += w * (r0 + r1pre); self.Alt += w * (r1 - r1pre)
        self.sum_x += w * x_t; self.sum_xf += w * x_n; self.sum_y += w * y_t; self.Wsum += w
        self.Gam += w * (r0 + r1); self.Def += w * (d0 + d1)
    def dcum(self):
        return sum(max(0., self.ev.maxplan(p, self.trunk[p], self.Delta[p])) for p in (0, 1))

def cont_nc(G, ev, trunk, beh):
    """Continuation NashConv: both seats best-respond below the cut, trunks on-policy, same profile."""
    r = [G.realization(p, beh[p]) for p in (0, 1)]
    return ev.run(0, r[1], beh[0], trunk[0])[0] + ev.run(1, r[0], beh[1], trunk[1])[0]

def slope(ts, ys):
    ts, ys = np.asarray(ts, float), np.asarray(ys, float); m = ys > 0
    return float(np.polyfit(np.log(ts[m]), np.log(ys[m]), 1)[0]) if m.sum() > 2 else float('nan')

TH = {'KP13': (1e-2, 1e-4, 1e-6), 'LP3': (0.3, 0.2, 0.1, 0.05)}
GAMES = {'KP13': (Kuhn(13), 300), 'LP3': (Leduc(), 200)}

def run(name, learn, solver):
    gm, T = GAMES[name]; G = efg(gm); ev = Eval(G); S, _, _ = design(name, G)
    trunk = [set(S[0]), set(S[1])]; cost = Costs(G)
    s = Diag(G, ev, trunk, eq_rho(G, np.random.default_rng(1), 0.), 'exact', 0., np.random.default_rng(7), learn=learn)
    s.resolver = Resolve(G, ev, trunk, 8) if solver == 'K8' else LPResolve(G, ev, trunk)
    c = cost.counts(trunk); wa = wi = 0.; acc = np.inf; rows = []; t0 = time.perf_counter()
    for t in range(1, T + 1):
        s.step()
        a, i_ = cost.round(trunk, 8); wi += sum(i_.values())
        wa += sum(a.values()) - (a['resolve'] if solver == 'LP' else 0)   # LP solve: wall time only, not node visits
        if learn == 'onpolicy': wa += 2 * c['ct']; wi += 2 * c['bnd']                # on-policy leaf pass
        Wt = s.Wsum; L = s.ledger(); Dc = s.dcum()
        B = (L + s.Gam + s.Def) / Wt; Bc = (L + s.Gam + Dc) / Wt
        nc = s.G.nashconv(s.sum_xf / Wt, s.sum_y / Wt)
        assert nc <= Bc + 1e-9 * (1 + abs(Bc)) and Bc <= B + 1e-9 * (1 + abs(B)), (name, learn, solver, t, nc, Bc, B)
        acc = min(acc, Bc); rows.append((t, wa, wi, nc, Bc, B, acc, L / Wt, s.Gam / Wt, s.Def / Wt, Dc / Wt))
    secs = time.perf_counter() - t0
    # moving-range and averaging effects at the final average ranges
    Wt = s.Wsum; xb = [G.behaviour(0, s.sum_xf / Wt), G.behaviour(1, s.sum_y / Wt)]
    Cavg = cont_nc(G, ev, trunk, xb); Mbar = 0.
    for t, cont in enumerate(s.conts, 1):
        beh = [{**xb[p], **cont[p]} for p in (0, 1)]; Mbar += W(t) * cont_nc(G, ev, trunk, beh)
    Mbar /= Wt
    half = [r for r in rows if r[0] > T // 2]; ts = [r[0] for r in half]
    n = len(s.pe) // 2
    out = dict(name=name, learn=learn, solver=solver, T=T, rows=rows, secs=secs,
               lp_secs=getattr(s.resolver, 'secs', None), Eeq=s.Eeq / Wt, Alt=s.Alt / Wt, Cavg=Cavg, Mbar=Mbar,
               pe=float(np.mean(s.pe[n:])), tm=float(np.mean(s.tm[n:])),
               slopes={k: slope(ts, [r[j] for r in half]) for k, j in
                       (('NC', 3), ('bound', 4), ('ledger', 7), ('Gamma', 8), ('D', 9), ('Dcum', 10))})
    hits = {}
    for col, model in ((1, 'actual'), (2, 'idealized')):
        hits[model] = [next((r[col] for r in rows if r[6] <= th), None) for th in TH[name]]
    out['hits'] = hits
    return out

def report(o):
    r = o['rows'][-1]; fmt = lambda h: ', '.join('-' if x is None else f'{x / 1e3:.0f}k' for x in h)
    print(f"{o['name']} {o['learn']:8s} {o['solver']}: NC {r[3]:.3e}; certified (D_cum) {r[4]:.3e}, (per-round D)"
          f" {r[5]:.3e}, accepted {r[6]:.3e}; ledger/W {r[7]:.3e}, Gamma/W {r[8]:.3e}, D/W {r[9]:.3e},"
          f" D_cum/W {r[10]:.3e}", flush=True)
    if o['learn'] == 'br':
        print(f"    Gamma split: equilibrium error E_eq/W {o['Eeq']:.3e}, alternation A/W {o['Alt']:.3e};"
              f" continuation NC of the average C_avg {o['Cavg']:.3e}; moving-range M_bar {o['Mbar']:.3e}", flush=True)
    else:
        print(f"    C_avg {o['Cavg']:.3e}; M_bar {o['Mbar']:.3e}", flush=True)
    sl = ', '.join(f'{k} {v:+.2f}' for k, v in o['slopes'].items())
    print(f"    prediction error (mean last half) {o['pe']:.3e}; target motion {o['tm']:.3e}; empirical slopes"
          f" over [T/2, T]: {sl}", flush=True)
    print(f"    work to accepted {TH[o['name']]}: actual {fmt(o['hits']['actual'])}; idealized (CF)"
          f" {fmt(o['hits']['idealized'])}; wall {o['secs']:.0f} s" +
          (f" (LP {o['lp_secs']:.0f} s)" if o['lp_secs'] is not None else ''), flush=True)

PLAN = {'arm2': [('KP13', 'br', 'K8'), ('KP13', 'onpolicy', 'K8'), ('LP3', 'br', 'K8'), ('LP3', 'onpolicy', 'K8')],
        'arm1': [('LP3', 'br', 'LP'), ('KP13', 'br', 'LP')]}

if __name__ == '__main__':
    for arm in sys.argv[1:] or ['arm2', 'arm1']:
        res = []
        for cfg in PLAN[arm]:
            o = run(*cfg); report(o); res.append(o)
        json.dump(res, open(here / f'g5x_{arm}.json', 'w'))
