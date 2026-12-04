# SPDX-License-Identifier: BSL-1.0
"""G5 reference algorithms (docs/g5-reference.md): exact LP continuation equilibrium + mutual counterfactual
best-response completion (stage 1), and the arms S0, S1, A1 (stage 2) on the G5 balanced-shallow frontier.

#88 (g1_depth_limited.DL / g5x Diag) is imported unchanged. S0 and S1 are separate classes in this file.
"""
import sys, json, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5', 'g5x'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from ld4_game import LD4
from c5_pred_prune import disc
from g1_depth_limited import boundary, Eval, W, eq_rho
from g5_selective_schedules import design, Costs
import g5x_diagnostics as gx
from g5x_diagnostics import LPResolve, Diag, slope

ZERO = 0.0                                             # own reach treated as zero only when exactly zero

# ----------------------------------------------------------------------------------------------- completion

def complete(G, trunk_p, beh_p, r_o, p, zero=ZERO):
    """Counterfactual best-response completion of seat p's continuation against the rival realization r_o.
    Bottom-up; at continuation infosets with own reach <= zero, play the action maximizing counterfactual value
    (children already completed). Returns (completed behaviour, number of infosets completed)."""
    g = G.payoff_vec(p, r_o); rp = G.realization(p, beh_p); q = g.copy(); V = np.zeros(len(G.iset[p]))
    out = dict(beh_p); n = 0
    for i in range(len(G.iset[p]) - 1, -1, -1):
        I = G.iset[p][i]; s = I['seqs']
        for k in s: q[k] = g[k] + sum(V[j] for j in G.children[p][k])
        if i not in trunk_p and rp[I['parent']] <= zero:
            a = int(np.argmax(q[s])); out[i] = np.eye(len(s))[a]; n += 1
        V[i] = float(out[i] @ q[s])
    return out, n

def cf_regret(G, trunk_p, beh_p, r_o, p):
    """max over p's continuation infosets of (max action cf value - policy cf value), against r_o."""
    g = G.payoff_vec(p, r_o); q = g.copy(); V = np.zeros(len(G.iset[p])); worst = 0.
    for i in range(len(G.iset[p]) - 1, -1, -1):
        I = G.iset[p][i]; s = I['seqs']
        for k in s: q[k] = g[k] + sum(V[j] for j in G.children[p][k])
        V[i] = float(beh_p[i] @ q[s])
        if i not in trunk_p: worst = max(worst, float(q[s].max()) - V[i])
    return worst

class CompletedLP(LPResolve):
    """Exact continuation equilibrium (LPResolve, unchanged) followed by mutual counterfactual BR completion."""
    def __init__(self, G, ev, trunk):
        super().__init__(G, ev, trunk); self.n_lp = 0; self.n_completed = 0; self.comp_secs = 0.
    def solve(self, tb):
        raw = super().solve(tb); self.n_lp += 2
        t0 = time.perf_counter(); G = self.G
        beh = [{**tb[p], **raw[p]} for p in (0, 1)]; r = [G.realization(p, beh[p]) for p in (0, 1)]
        out = []
        for p in (0, 1):
            b, n = complete(G, self.trunk[p], beh[p], r[1 - p], p); self.n_completed += n
            out.append({i: b[i] for i in self.cont[p]})
        self.comp_secs += time.perf_counter() - t0
        return out

# ----------------------------------------------------------------------------------------------- stage 1

def stage1(name, gm, n_states=12, seed=3):
    """Independent tests of Lemma R1 at random trunk states (with exact zeros) and at the equilibrium trunk."""
    G = efg(gm); ev = Eval(G); S, _, _ = design(name, G); trunk = [set(S[0]), set(S[1])]
    lp = LPResolve(G, ev, trunk); rng = np.random.default_rng(seed); eq = [G.behaviour(p, G.equilibrium(p)) for p in (0, 1)]
    stats = dict(states=0, zr_pos_mass=0, zr_bnd_pos_mass=0, nested=0, completed=0, worst_cfr_before=0.,
                 worst_cfr_after=0., worst_R1=0., worst_R1_raw=0., real_change=0., order_diff=0., iter_diff=0.,
                 value_change=0., eq_err_after=0., feas=0.)
    for k in range(n_states):
        if k == 0: tb = [{i: eq[p][i] for i in trunk[p]} for p in (0, 1)]
        else:
            tb = []
            for p in (0, 1):
                d = {}
                for i in trunk[p]:
                    n = len(G.iset[p][i]['seqs']); v = rng.dirichlet(np.ones(n))
                    if k % 2 == 0: v[rng.random(n) < .5] = 0.                 # exact zeros
                    if k % 3 == 0: v = np.eye(n)[rng.integers(n)]             # pure trunk
                    if v.sum() == 0: v[rng.integers(n)] = 1.
                    d[i] = v / v.sum()
                tb.append(d)
        raw = lp.solve(tb); beh = [{**tb[p], **raw[p]} for p in (0, 1)]
        r = [G.realization(p, beh[p]) for p in (0, 1)]
        # completion in both orders, and iterated
        c01_0, n0 = complete(G, trunk[0], beh[0], r[1], 0)
        c01_1, n1 = complete(G, trunk[1], beh[1], G.realization(0, c01_0), 1)
        c10_1, _ = complete(G, trunk[1], beh[1], r[0], 1)
        c10_0, _ = complete(G, trunk[0], beh[0], G.realization(1, c10_1), 0)
        it0, _ = complete(G, trunk[0], c01_0, G.realization(1, c01_1), 0)
        it1, _ = complete(G, trunk[1], c01_1, G.realization(0, it0), 1)
        comp = [c01_0, c01_1]; rc = [G.realization(p, comp[p]) for p in (0, 1)]
        stats['order_diff'] = max(stats['order_diff'], max(float(np.abs(c01_0[i] - c10_0[i]).max()) for i in c01_0),
                                  max(float(np.abs(c01_1[i] - c10_1[i]).max()) for i in c01_1))
        stats['iter_diff'] = max(stats['iter_diff'], max(float(np.abs(it0[i] - c01_0[i]).max()) for i in it0),
                                 max(float(np.abs(it1[i] - c01_1[i]).max()) for i in it1))
        stats['real_change'] = max(stats['real_change'], float(np.abs(rc[0] - r[0]).max()), float(np.abs(rc[1] - r[1]).max()))
        stats['value_change'] = max(stats['value_change'], abs(G.value(rc[0], rc[1]) - G.value(r[0], r[1])))
        for p in (0, 1):                                                     # feasibility of completed behaviour
            for i, b in comp[p].items(): stats['feas'] = max(stats['feas'], abs(b.sum() - 1.), float(max(0., -b.min())))
        stats['completed'] += n0 + n1; stats['states'] += 1
        # counterfactual BR property at every continuation infoset, before and after
        for p in (0, 1):
            stats['worst_cfr_before'] = max(stats['worst_cfr_before'], cf_regret(G, trunk[p], beh[p], r[1 - p], p))
            stats['worst_cfr_after'] = max(stats['worst_cfr_after'], cf_regret(G, trunk[p], comp[p], rc[1 - p], p))
        # Lemma R1: on-policy value = BR value at every boundary type, both seats
        for p in (0, 1):
            for bb, rr, key in ((comp, rc, 'worst_R1'), (beh, r, 'worst_R1_raw')):
                _, _, VB, M = ev.run(p, rr[1 - p], bb[p], trunk[p]); _, _, Von, _ = ev.run(p, rr[1 - p], bb[p], trunk[p], onpolicy=True)
                stats[key] = max(stats[key], max((VB[J] - Von[J] for J in boundary(G, trunk)[p]), default=0.))
            # zero-reach categories (own reach of infoset = realization of its parent sequence)
            _, _, _, M = ev.run(p, rc[1 - p], comp[p], trunk[p]); rp = r[p]
            bnd = set(boundary(G, trunk)[p])
            for i in range(len(G.iset[p])):
                if i in trunk[p]: continue
                if rp[G.iset[p][i]['parent']] <= ZERO and M[i] > 0:
                    stats['zr_pos_mass'] += 1; stats['zr_bnd_pos_mass'] += i in bnd
                    par = G.iset[p][i]['parent']
                    if par != 0:
                        pi = G.seq_iset[p][par]
                        if pi not in trunk[p] and rp[G.iset[p][pi]['parent']] <= ZERO: stats['nested'] += 1
        # equilibrium error after completion (both seats BR in continuation against the completed profile)
        e = ev.run(0, rc[1], comp[0], trunk[0])[0] + ev.run(1, rc[0], comp[1], trunk[1])[0]
        stats['eq_err_after'] = max(stats['eq_err_after'], abs(e))
    return stats

# ----------------------------------------------------------------------------------------------- stage 2: arms

class Sim:
    """Simultaneous trunk updates from one profile per round. kind 'S0': plain regret matching, uniform average;
    'S1': predictive discounted CFR+ with the #88 recurrence and w_t = t^5 (experimental variant, not #88)."""
    def __init__(self, G, ev, trunk, kind):
        self.G, self.ev, self.trunk, self.kind = G, ev, trunk, kind; self.bnd = boundary(G, trunk)
        z = lambda p: {i: np.zeros(len(G.iset[p][i]['seqs'])) for i in trunk[p]}
        self.R = [z(0), z(1)]; self.Q = [z(0), z(1)]; self.Z = [z(0), z(1)]; self.L = [z(0), z(1)]
        self.sum_x = np.zeros(G.n[0]); self.sum_y = np.zeros(G.n[1]); self.Wsum = 0.; self.Gam = 0.; self.Def = 0.
        self.t = 0; self.prev_g = [{}, {}]; self.prev_l = [{}, {}]; self.pe = []; self.tm = []; self.Delta = [{}, {}]
        self.resolver = CompletedLP(G, ev, trunk); self.rho = [{}, {}]; self.r1gap = 0.
    def pol(self, p, i):
        v = self.Z[p][i] if self.kind == 'S1' else np.maximum(self.R[p][i], 0.)
        s = v.sum(); return v / s if s > 0 else np.full(len(v), 1. / len(v))
    def step(self):
        G, ev = self.G, self.ev; self.t += 1; t = self.t; w = 1. if self.kind == 'S0' else W(t)
        tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
        cont = self.resolver.solve(tb); self.rho = cont
        beh = [{**tb[p], **cont[p]} for p in (0, 1)]; real = [G.realization(p, beh[p]) for p in (0, 1)]
        gs, roots, ds = [], [], []
        pe = tm = 0.
        for p in (0, 1):
            r_o = real[1 - p]
            _, _, VB, M = ev.run(p, r_o, beh[p], self.trunk[p]); _, _, Von, _ = ev.run(p, r_o, beh[p], self.trunk[p], onpolicy=True)
            e = {J: Von[J] - VB[J] for J in self.bnd[p]}
            root, q, V, _ = ev.run(p, r_o, beh[p], self.trunk[p], e)
            g = {i: q[G.iset[p][i]['seqs']] - V[i] for i in self.trunk[p]}
            for i, gi in g.items():
                if i in self.prev_g[p]: pe += float(np.abs(gi - self.prev_g[p][i]).max())
                self.prev_g[p][i] = gi
            for J in self.bnd[p]:
                l = Von[J]
                if J in self.prev_l[p]: tm += abs(l - self.prev_l[p][J])
                self.prev_l[p][J] = l; self.Delta[p][J] = self.Delta[p].get(J, 0.) + w * (VB[J] - l)
            ds.append(ev.maxplan(p, self.trunk[p], {J: max(0., -v) for J, v in e.items()}))
            gs.append(g); roots.append(root)
        self.pe.append(pe); self.tm.append(tm)
        for p in (0, 1):                                   # simultaneous: both updates from the same profile
            for i, gi in gs[p].items():
                if self.kind == 'S0': self.R[p][i] += gi
                else:
                    Rn = np.maximum(0., disc(t - 1) * self.Q[p][i] + gi); self.Q[p][i] = Rn
                    self.Z[p][i] = np.maximum(0., disc(t) * Rn + gi)
                self.L[p][i] += w * gi
        self.sum_x += w * real[0]; self.sum_y += w * real[1]; self.Wsum += w
        self.Gam += w * (roots[0] + roots[1]); self.Def += w * (ds[0] + ds[1])
    def ledger(self): return sum(max(0., float(l.max())) for p in (0, 1) for l in self.L[p].values())
    def dcum(self): return sum(max(0., self.ev.maxplan(p, self.trunk[p], self.Delta[p])) for p in (0, 1))
    def avg(self): return self.sum_x / self.Wsum, self.sum_y / self.Wsum

class A1(Diag):
    """Original alternating #88 (Diag/DL update, unchanged) with fresh completed LP before each half-step."""
    def step(self):
        G, ev = self.G, self.ev; self.t += 1; t = self.t; w = W(t)
        tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
        ca = self.resolver.solve(tb); self.rho = [{**self.rho[p], **ca[p]} for p in (0, 1)]
        b0, b1 = self.beh(0), self.beh(1); y_t = G.realization(1, b1)
        r0, d0 = self.seat(0, y_t, b0, t)                                      # #88 half-step, seat 0
        tbm = [{i: self.pol(0, i) for i in self.trunk[0]}, tb[1]]
        cb = self.resolver.solve(tbm); self.rho = [{**self.rho[p], **cb[p]} for p in (0, 1)]
        b0n, b1n = self.beh(0), self.beh(1); x_n = G.realization(0, b0n)
        r1, d1 = self.seat(1, x_n, b1n, t)                                     # #88 half-step, seat 1 (fresh)
        self.sum_xf += w * x_n; self.sum_y += w * y_t; self.Wsum += w
        self.Gam += w * (r0 + r1); self.Def += w * (d0 + d1)

GAMES = {'KP13': (Kuhn(13), 300), 'LP3': (Leduc(), 200)}
TH = {'KP13': (1e-2, 1e-4, 1e-6), 'LP3': (0.3, 0.2, 0.1, 0.05)}

def arm(name, kind):
    gm, T = GAMES[name]; G = efg(gm); ev = Eval(G); S, _, _ = design(name, G); trunk = [set(S[0]), set(S[1])]
    cost = Costs(G); c = cost.counts(trunk); solves = 2 if kind == 'A1' else 1
    if kind == 'A1':
        s = A1(G, ev, trunk, eq_rho(G, np.random.default_rng(1), 0.), 'exact', 0., np.random.default_rng(7), learn='onpolicy')
        s.resolver = CompletedLP(G, ev, trunk)
    else: s = Sim(G, ev, trunk, kind)
    rows = []; acc = np.inf; wa = wi = 0.; t0 = time.perf_counter()
    for t in range(1, T + 1):
        s.step()
        # work: trunk pass, BR-leaf oracle + on-policy pass, completion pass per solve, accumulation, certification
        wa += 2 * (c['tt'] + c['bnd']) + 2 * c['ct'] + 2 * c['ct'] + solves * 2 * c['ct'] + c['all'] + c['ts']
        wi += 2 * (c['tt'] + c['bnd']) + 2 * c['bnd'] + solves * 2 * c['bnd'] + c['ts'] + c['bnd'] + c['ts']
        Wt = s.Wsum; L = s.ledger(); Dc = s.dcum()
        if kind == 'A1': xa, ya = s.sum_xf / Wt, s.sum_y / Wt
        else: xa, ya = s.avg()
        B = (L + s.Gam + s.Def) / Wt; Bc = (L + s.Gam + Dc) / Wt; nc = G.nashconv(xa, ya)
        assert nc <= Bc + 1e-9 * (1 + abs(Bc)) and Bc <= B + 1e-9 * (1 + abs(B)), (name, kind, t, nc, Bc, B)
        acc = min(acc, Bc); rows.append((t, wa, wi, nc, Bc, B, acc, L / Wt, s.Gam / Wt, s.Def / Wt, Dc / Wt))
    rs = s.resolver; half = [r for r in rows if r[0] > T // 2]; ts = [r[0] for r in half]; n = len(s.pe) // 2
    o = dict(name=name, kind=kind, T=T, rows=rows, secs=time.perf_counter() - t0, n_lp=rs.n_lp, lp_secs=rs.secs,
             n_completed=rs.n_completed, comp_secs=rs.comp_secs, pe=float(np.mean(s.pe[n:])), tm=float(np.mean(s.tm[n:])),
             slopes={k: slope(ts, [r[j] for r in half]) for k, j in (('NC', 3), ('bound', 4), ('ledger', 7), ('Gamma', 8))},
             hits={m: [next((r[col] for r in rows if r[6] <= th), None) for th in TH[name]] for col, m in ((1, 'actual'), (2, 'idealized'))})
    return o

def report(o):
    r = o['rows'][-1]; fmt = lambda h: ', '.join('-' if x is None else f'{x / 1e3:.0f}k' for x in h)
    print(f"{o['name']} {o['kind']}: NC {r[3]:.3e}; certified {r[4]:.3e} (accepted {r[6]:.3e}); ledger/W {r[7]:.3e},"
          f" Gamma/W {r[8]:.3e} (= R/W for A1; = E_eq/W for S0/S1), D/W {r[9]:.3e}, D_cum/W {r[10]:.3e}", flush=True)
    print(f"    prediction error {o['pe']:.3e}; target motion {o['tm']:.3e}; slopes over [T/2, T]: " +
          ', '.join(f'{k} {v:+.2f}' for k, v in o['slopes'].items()), flush=True)
    print(f"    LP solves {o['n_lp']} ({o['lp_secs']:.1f} s); completed infosets {o['n_completed']} ({o['comp_secs']:.2f} s);"
          f" work to accepted {TH[o['name']]}: actual {fmt(o['hits']['actual'])}; idealized (CF) {fmt(o['hits']['idealized'])}", flush=True)

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'stage1':
        res = {}
        for name, gm in (('KP13', Kuhn(13)), ('LP3', Leduc()), ('LD4', LD4())):
            st = stage1(name, gm); res[name] = st
            print(name, ', '.join(f'{k} {v:.2e}' if isinstance(v, float) else f'{k} {v}' for k, v in st.items()), flush=True)
        json.dump(res, open(here / 'g5r_stage1.json', 'w'))
    else:
        res = []
        for name in sys.argv[2:] or ['KP13', 'LP3']:
            for kind in ('S0', 'S1', 'A1'):
                o = arm(name, kind); report(o); res.append(o)
        json.dump(res, open(here / f'g5r_stage2_{"_".join(sys.argv[2:]) or "all"}.json', 'w'))
