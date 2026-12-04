# SPDX-License-Identifier: BSL-1.0
"""G5-EQ part B: equilibrium multiplicity and target motion on the #139 LD4 S1 trajectory (optimizer unchanged).

The S1 trajectory is regenerated deterministically through a recording subclass of CompletedLP (#137) and checked
bit-for-bit against #139. For seat s's continuation r_s at round t, seat p = 1 - s has typed values
B_J(r_s) at its boundary types J. For J with positive own reach rho_p(J) > 0, B_J(y) = L_J(y) for every y in Y*_s,
where L_J(y) = (1/rho) <x*_p restricted below J, A_p y> and x*_p is seat p's (completed) equilibrium continuation
(interchangeability); L_J is linear, so its range over Y*_s is two LPs. For zero own reach, the minimum of B_J over
Y*_s is an LP (minimize the dual variable z_J); the maximum is non-convex and only a lower bound is computed (three
alternating best-response / LP steps)."""
import sys, json, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5', 'g5x', 'g5r', 'g5rr'): sys.path.insert(0, str(here.parent / d))
sys.path.insert(0, str(here))
import numpy as np
from c5_warm import efg
from ld4_game import LD4
from g1_depth_limited import Eval, boundary, Resolve
from g5_selective_schedules import design
import g5x_diagnostics as gx
from g5r_reference import Sim, CompletedLP
from g5eq_select import EqLP, PHI

class Rec(CompletedLP):
    def __init__(self, *a):
        super().__init__(*a); self.log = []
    def solve(self, tb):
        out = super().solve(tb); self.log.append(([dict(tb[0]), dict(tb[1])], out)); return out

def desc_seqs(G, p):
    """Own sequences at and below each information set of seat p."""
    D = {}
    for i in range(len(G.iset[p]) - 1, -1, -1):
        s = list(G.iset[p][i]['seqs'])
        for sq in G.iset[p][i]['seqs']:
            for j in G.children[p][sq]: s += D[j]
        D[i] = s
    return D

class State:
    """Profile at one PBS: completed behaviours, realizations, typed values, masses, own reach per boundary type."""
    def __init__(self, G, ev, trunk, tb, cont):
        self.beh = [{**tb[p], **cont[p]} for p in (0, 1)]; self.r = [G.realization(p, self.beh[p]) for p in (0, 1)]
        self.l, self.M, self.rho = [{}, {}], [{}, {}], [{}, {}]
        for p in (0, 1):
            _, _, V, M = ev.run(p, self.r[1 - p], self.beh[p], trunk[p], onpolicy=True)
            for J in boundary(G, trunk)[p]:
                self.l[p][J] = V[J]; self.M[p][J] = M[J]; self.rho[p][J] = self.r[p][G.iset[p][J]['parent']]

def lin_coef(G, p, x, D, J, rho):
    """Coefficient vector over seat (1-p)'s sequences of L_J(y) = (1/rho) <x below J, A_p y>."""
    v = np.zeros(G.n[p]); idx = D[J]; v[idx] = x[idx]
    return (G.A.T @ v) / rho if p == 0 else -(G.A @ v) / rho

def decomposition(G, trunk, D, st_prev, st, s, M):
    """Minimal (belief-induced) and actual typed motion of seat p = 1 - s over its positive-reach, positive-mass
    types: min over y in Y*_s of sum |L_J(y) - l_prev,J| versus the selected sum |l_J - l_prev,J|."""
    p = 1 - s; e = EqLP(G, trunk, [{i: st.beh[q][i] for i in trunk[q]} for q in (0, 1)], s, M); e.value()
    P = [J for J in st.l[p] if st.rho[p][J] > 0 and st.M[p][J] > 0]
    if not P: return 0., 0., e.n_lp
    nv = e.ns + e.nz; k = len(P); A, b = e.eqset(k); rows, rhs = [], []
    for j, J in enumerate(P):
        c = np.zeros(nv + k); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]); c[nv + j] = -1.
        rows.append(c); rhs.append(st_prev.l[p][J])
        c2 = -c; c2[nv + j] = -1.; rows.append(c2); rhs.append(-st_prev.l[p][J])
    obj = np.zeros(nv + k); obj[nv:] = 1.
    res = e.lp(obj, np.vstack([A, rows]), np.concatenate([b, rhs]), [(0, None)] * k)
    actual = sum(abs(st.l[p][J] - st_prev.l[p][J]) for J in P)
    return res.fun, actual, e.n_lp

def multiplicity(G, ev, trunk, D, st, M, n_dirs=6, alt=3):
    out = {}
    for s in (0, 1):
        p = 1 - s; tb = [{i: st.beh[q][i] for i in trunk[q]} for q in (0, 1)]
        e = EqLP(G, trunk, tb, s, M); e.value(); nv = e.ns + e.nz
        pos, zr, zm = [], [], 0
        for J in st.l[p]:
            if st.M[p][J] <= 0: zm += 1; continue
            if st.rho[p][J] > 0:
                c = np.zeros(nv); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J])
                lo = e.optimize(c).fun; hi = -e.optimize(-c).fun; pos.append((hi - lo) / st.M[p][J])
            else:
                c = np.zeros(nv); c[e.ns + J] = 1.; lo = e.optimize(c).fun
                # lower bound on the maximum: alternate p's best response below J and an LP over Y*_s
                y = st.r[s]; hi = st.l[p][J]
                for _ in range(alt):
                    g = G.payoff_vec(p, y); x = np.zeros(G.n[p]); V = {}
                    for i in sorted([i for i in range(len(G.iset[p])) if set(G.iset[p][i]['seqs']) <= set(D[p][J])], reverse=True):
                        qv = [g[sq] + sum(V[j] for j in G.children[p][sq]) for sq in G.iset[p][i]['seqs']]; V[i] = max(qv)
                    # realize the BR plan below J with reach 1 at J
                    def realize(i, w):
                        sqs = G.iset[p][i]['seqs']; qv = [g[sq] + sum(V[j] for j in G.children[p][sq]) for sq in sqs]
                        a = int(np.argmax(qv)); x[sqs[a]] = w
                        for j in G.children[p][sqs[a]]: realize(j, w)
                    realize(J, 1.)
                    c = np.zeros(nv); c[:e.ns] = -((G.A.T @ x) if p == 0 else -(G.A @ x))
                    res = e.optimize(c); y = np.maximum(res.x[:e.ns], 0.); hi = max(hi, -res.fun)
                zr.append(((hi - lo) / st.M[p][J], lo, hi, st.l[p][J]))
        sols = []
        for k in range(n_dirs):
            w = np.zeros(nv); w[e.cont_seqs] = [((j + 1) * PHI * (k + 1) + .37 * k) % 1. - .5 for j in range(len(e.cont_seqs))]
            sols.append(np.maximum(e.optimize(w).x[e.cont_seqs], 0.))
        diam = max(float(np.abs(a - b).sum()) for a in sols for b in sols)
        out[s] = dict(seat_values=p, n_pos=len(pos), pos_spread_max=max(pos, default=0.), pos_spread_med=float(np.median(pos)) if pos else 0.,
                      n_zr=len(zr), zr_spread_lb_max=max((z[0] for z in zr), default=0.), zr_spread_lb_med=float(np.median([z[0] for z in zr])) if zr else 0.,
                      zr_selected_minus_min_max=max((z[3] - z[1]) / 1 for z in zr) if zr else 0., n_zero_mass=zm, diam_lb=diam, n_lp=e.n_lp)
    return out

def k8_targets(G, ev, trunk, tb, cont):
    """Typed BR leaves of the K8 control at the pre-update profile (both seats)."""
    st = State(G, ev, trunk, tb, cont); out = [{}, {}]
    for p in (0, 1):
        _, _, VB, _ = ev.run(p, st.r[1 - p], st.beh[p], trunk[p])
        for J in boundary(G, trunk)[p]: out[p][J] = VB[J]
    return out

if __name__ == '__main__':
    G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]; T = 160
    D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
    # ---- S1 trajectory (#139), recorded
    s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk); rows = []
    for t in range(1, T + 1):
        s.step(); xa, ya = s.avg(); rows.append((G.nashconv(xa, ya), (s.ledger() + s.Gam + s.dcum()) / s.Wsum))
    ref = [o for o in json.load(open(here.parent / 'g5rr' / 'g5rr_LD4.json')) if o['kind'] == 'S1'][0]['rows']
    same = all(a[0] == b[3] and a[1] == b[4] for a, b in zip(rows, ref))
    print(f'S1 LD4 trajectory regenerated: bit-identical to #139 in all {T} rounds: {same}', flush=True)
    states = [State(G, ev, trunk, tb, c) for tb, c in s.resolver.log]
    # ---- B2: strategy motion vs typed motion; belief-induced vs selection-induced
    t0 = time.perf_counter(); traj = []; nlp = 0
    for t in range(1, T):
        a, b = states[t - 1], states[t]; rec = dict(t=t + 1)
        for sd in (0, 1):
            cont = [sq for sq in range(1, G.n[sd]) if G.seq_iset[sd][sq] not in trunk[sd]]
            rec[f'strat{sd}'] = float(np.abs(b.r[sd][cont] - a.r[sd][cont]).sum())
            m, act, n = decomposition(G, trunk, D, a, b, sd, Mden); nlp += n
            p = 1 - sd; rec[f'min{p}'] = m; rec[f'act{p}'] = act
            rec[f'zr{p}'] = sum(abs(b.l[p][J] - a.l[p][J]) for J in b.l[p] if b.rho[p][J] == 0 and b.M[p][J] > 0)
        traj.append(rec)
    print(f'B2 done: {nlp} LPs, {time.perf_counter() - t0:.0f} s', flush=True)
    for q in range(4):
        seg = traj[q * len(traj) // 4:(q + 1) * len(traj) // 4]
        f = lambda k: float(np.mean([r[k] for r in seg]))
        print(f'  rounds {seg[0]["t"]}-{seg[-1]["t"]}: strategy motion (seat 0 / 1) {f("strat0"):.3f} / {f("strat1"):.3f};'
              f' typed motion on reached types: actual {f("act0") + f("act1"):.3e}, belief-induced minimum {f("min0") + f("min1"):.3e},'
              f' selection-induced {f("act0") + f("act1") - f("min0") - f("min1"):.3e}; zero-own-reach types {f("zr0") + f("zr1"):.3e}', flush=True)
    # ---- B1: multiplicity at fixed PBS inputs
    mult = {}
    for t in (1, 40, 80, 120, 160):
        t0 = time.perf_counter(); m = multiplicity(G, ev, trunk, D, states[t - 1], Mden); mult[t] = m
        for sd, d in m.items():
            print(f'  PBS t={t} seat {d["seat_values"]} typed values (rival continuation = seat {sd}): reached types {d["n_pos"]},'
                  f' spread per unit mass max {d["pos_spread_max"]:.2e} (median {d["pos_spread_med"]:.1e}); zero-own-reach types {d["n_zr"]},'
                  f' spread >= {d["zr_spread_lb_max"]:.3f} (median {d["zr_spread_lb_med"]:.3f}), selected minus min (max) {d["zr_selected_minus_min_max"]:.2e};'
                  f' zero-mass {d["n_zero_mass"]}; equilibrium-set diameter (L1, continuation) >= {d["diam_lb"]:.3f}; {d["n_lp"]} LPs', flush=True)
        print(f'    ({time.perf_counter() - t0:.0f} s)', flush=True)
    # ---- B3: K8 continuation targets (control #133) vs exact targets at the same PBS
    rec = []
    class RecK8(Resolve):
        def solve(self, tb):
            out = super().solve(tb); rec.append((tb, out)); return out
    gx.GAMES['LD4'] = (LD4(), T); gx.TH['LD4'] = (0.3, 0.2, 0.1, 0.05); gx.Resolve = RecK8
    o = gx.run('LD4', 'br', 'K8'); ctrl = json.load(open(here.parent / 'g5' / 'g5_traces_LD4.json'))['LD4|exact|balanced-shallow']['trace']
    print(f'K8 control regenerated: final accepted {o["rows"][-1][6]:.6e} vs #133 {ctrl[-1][4]:.6e}; target motion (2nd half mean)'
          f' K8 {o["tm"]:.3e} vs S1 exact {float(np.mean([sum(abs(states[t].l[p][J] - states[t-1].l[p][J]) for p in (0, 1) for J in states[t].l[p]) for t in range(T // 2, T)])):.3e}', flush=True)
    dist = {}
    for t in (1, 40, 80, 120, 160):
        tb, cont = rec[t - 1]; lk = k8_targets(G, ev, trunk, tb, cont)
        # exact completed equilibrium at the K8 PBS, then distance from the K8 targets to the exact typed set
        cl = CompletedLP(G, ev, trunk); ce = cl.solve(tb); st = State(G, ev, trunk, tb, ce)
        fake = type('X', (), {})(); fake.l = lk
        tot = []
        for sd in (0, 1):
            m, act, _ = decomposition(G, trunk, D, fake, st, sd, Mden); p = 1 - sd
            mass = sum(st.M[p][J] for J in st.l[p] if st.rho[p][J] > 0 and st.M[p][J] > 0)
            tot.append((m, act, mass))
        dist[t] = tot
        print(f'  K8 PBS t={t}: L1 distance of K8 targets to the exact equilibrium typed set (reached types), seat 0 / 1:'
              f' {tot[1][0]:.3e} / {tot[0][0]:.3e} (exact-LP selection itself: {tot[1][1]:.3e} / {tot[0][1]:.3e}; reached cf mass {tot[1][2]:.2f} / {tot[0][2]:.2f})', flush=True)
    json.dump(dict(traj=traj, mult={str(k): v for k, v in mult.items()}, k8=dict(tm=o['tm'], dist={str(k): v for k, v in dist.items()})),
              open(here / 'g5eq_diag.json', 'w'))
