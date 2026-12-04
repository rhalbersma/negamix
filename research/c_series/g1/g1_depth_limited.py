# SPDX-License-Identifier: BSL-1.0
"""G1 exact-reference fixtures for docs/g1-depth-limited-certificate.md (#124 stage 1: O1.2 and O2.1).

Depth-limited #88 PDCFR+ (alpha 2.3, gamma 5, alternating) on a trunk cut at public states. The leaves of seat p are
the typed best-response values of p's boundary infosets against the rival's *deployed* continuation rho_{1-p},
plus a controlled typed error e (degree-1 in rival reach). The deployed strategy is the realization average of
complete profiles (trunk iterate + the continuation in force that round). Every round checks:

  (B)  NC(xbar_f, ybar) <= [sum_I max_a L(I,a)^+ + sum_t w_t Gamma_t + sum_t w_t Dmax_t] / W      (Theorem G1)
  (A1) L(I,a) <= w_t Q_t(I,a)                                                                       (Lemma A1, #88)
  (Q)  the #88-native form of (B) with sum_I w_t max_a Q_t(I,a) in place of the ledger
  (P)  played average: NC(xbar, ybar) <= (B) + sum_s K(s)|xbar - xbar_f|(s) <= (B) + 2 (w_t/W) sum_s K(s)   (Thm S3')

and, with a frontier change at round tau (continuation replacement or deepening), the continuing-clock and
clock-reset (fictitious weight lambda) ledgers of Theorem G2. Counterexamples (expected to fail) are counted, not
asserted: the bound without the deficit term under negative bias, and deploying the final continuation for all
rounds after a replacement.

Reuses the C5 sequence-form engine (research/c_series/c5). Run: python g1_depth_limited.py [KP13|LP3] (default both).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'c5'))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from c5_pred_prune import disc

GAMMA = 5.
KRES = 8                       # inner #88 iterations per round for the CFR-D-style continuation
W = lambda t: float(t) ** GAMMA

# ------------------------------------------------------------------------------------------------ cuts

def cut(G, name, kind):
    """trunk[p] = set of p's trunk infosets (cut at public states: an infoset is trunk iff its public history is)."""
    def trunk_pub(pub):
        if name == 'KP13':
            return pub in ('', 'c', 'b') if kind == 'balanced' else pub in ('', 'c')     # unbalanced: 'b' cut early
        if '/' not in pub: return True                                                    # LP3 preflop
        return kind == 'unbalanced' and '[0]' in pub                                     # board rank 0 expanded
    return [set(i for i in range(len(G.iset[p])) if trunk_pub(G.iset_pub[p][i])) for p in (0, 1)]

def boundary(G, trunk):
    """p's continuation infosets whose parent sequence lies in the trunk (or is the root sequence)."""
    out = [[], []]
    for p in (0, 1):
        for i, I in enumerate(G.iset[p]):
            if i in trunk[p]: continue
            ps = I['parent']; pi = G.seq_iset[p][ps]
            if ps == 0 or pi in trunk[p]: out[p].append(i)
    return out

# ------------------------------------------------------------------------------------------------ evaluator

class Eval:
    def __init__(self, G):
        self.G = G; self.Aabs = abs(G.A); self.ATabs = self.Aabs.T.tocsr()
    def run(self, p, r_o, beh, trunk, err=None, onpolicy=False):
        """Bottom-up: current behaviour at trunk infosets, best response at continuation infosets; err[J] added to
        the value of boundary infoset J. Returns (root value, q per sequence, V per infoset, mass per infoset)."""
        G = self.G
        g = G.payoff_vec(p, r_o); m = (self.Aabs @ r_o) if p == 0 else (self.ATabs @ r_o)
        V = np.zeros(len(G.iset[p])); M = np.zeros(len(G.iset[p])); q = g.copy(); mq = np.asarray(m).ravel().copy()
        for i in range(len(G.iset[p]) - 1, -1, -1):
            I = G.iset[p][i]; s = I['seqs']
            for k in s:
                q[k] = g[k] + sum(V[j] for j in G.children[p][k]); mq[k] = mq[k] + sum(M[j] for j in G.children[p][k])
            V[i] = float(beh[i] @ q[s]) if (i in trunk or onpolicy) else float(q[s].max())
            M[i] = mq[s].sum()
            if err is not None and i in err: V[i] += err[i]
        root = g[0] + sum(V[j] for j in G.children[p][0])
        return root, q, V, M
    def maxplan(self, p, trunk, leaf):
        """max over p's trunk plans of sum_J reach(J) leaf[J] (leaf values at boundary infosets)."""
        G = self.G; V = np.zeros(len(G.iset[p])); q = np.zeros(G.n[p])
        for i in range(len(G.iset[p]) - 1, -1, -1):
            I = G.iset[p][i]
            if i not in trunk: V[i] = leaf.get(i, 0.); continue
            for k in I['seqs']: q[k] = sum(V[j] for j in G.children[p][k])
            V[i] = float(q[I['seqs']].max())
        return sum(V[j] for j in G.children[p][0])

# ------------------------------------------------------------------------------------------------ solver

class Resolve:
    """CFR-D-style continuation: each round, k warm-started #88 iterations on the continuation rows with the trunk
    fixed at the current trunk iterate; the round's continuation is the realization average of those k iterations
    (an approximate subgame solve; its inexactness is measured exactly by Gamma_t)."""
    def __init__(self, G, ev, trunk, k):
        self.G, self.ev, self.k = G, ev, k; self.set(trunk)
    def set(self, trunk):
        G = self.G; self.trunk = trunk
        self.cont = [set(range(len(G.iset[p]))) - trunk[p] for p in (0, 1)]
        self.Q = [{i: np.zeros(len(G.iset[p][i]['seqs'])) for i in self.cont[p]} for p in (0, 1)]
        self.Z = [{i: np.zeros(len(G.iset[p][i]['seqs'])) for i in self.cont[p]} for p in (0, 1)]; self.t = 0
    def pol(self, p, i):
        z = self.Z[p][i]; s = z.sum(); return z / s if s > 0 else np.full(len(z), 1. / len(z))
    def solve(self, trunk_beh):
        G = self.G; acc = [np.zeros(G.n[p]) for p in (0, 1)]; Wk = 0.
        for _ in range(self.k):
            self.t += 1; t = self.t; w = W(t)
            beh = [{i: (self.pol(p, i) if i in self.cont[p] else trunk_beh[p][i]) for i in range(len(G.iset[p]))}
                   for p in (0, 1)]
            for p in (0, 1):
                r_o = G.realization(1 - p, beh[1 - p])
                _, q, V, _ = self.ev.run(p, r_o, beh[p], self.cont[p], onpolicy=True)
                for i in self.cont[p]:
                    sq = G.iset[p][i]['seqs']; gi = q[sq] - V[i]
                    Rn = np.maximum(0., disc(t - 1) * self.Q[p][i] + gi); self.Q[p][i] = Rn
                    self.Z[p][i] = np.maximum(0., disc(t) * Rn + gi)
                beh[p] = {i: (self.pol(p, i) if i in self.cont[p] else trunk_beh[p][i]) for i in range(len(G.iset[p]))}
                acc[p] += w * G.realization(p, beh[p])
            Wk += w
        out = []
        for p in (0, 1):
            b = G.behaviour(p, acc[p] / Wk); out.append({i: b[i] for i in self.cont[p]})
        return out

class DL:
    """Depth-limited alternating #88 on the trunk, with exact ledger and Theorem G1 accounting."""
    def __init__(self, G, ev, trunk, rho, mode, eps, rng):
        self.G, self.ev, self.trunk, self.rho, self.mode, self.eps, self.rng = G, ev, trunk, rho, mode, eps, rng
        self.bnd = boundary(G, trunk)
        self.reset_state()
        self.sum_xf = np.zeros(G.n[0]); self.sum_x = np.zeros(G.n[0]); self.sum_y = np.zeros(G.n[1])
        self.Wsum = 0.; self.Gam = 0.; self.Def = 0.; self.Lold = None; self.lam = 1.
        self.xi = [{J: rng.standard_normal() for J in self.bnd[p]} for p in (0, 1)]
        self.resolver = None
    def reset_state(self):
        G = self.G; self.t = 0
        self.Q = [{i: np.zeros(len(G.iset[p][i]['seqs'])) for i in self.trunk[p]} for p in (0, 1)]
        self.Z = [{i: np.zeros(len(G.iset[p][i]['seqs'])) for i in self.trunk[p]} for p in (0, 1)]
        self.L = [{i: np.zeros(len(G.iset[p][i]['seqs'])) for i in self.trunk[p]} for p in (0, 1)]
    def set_trunk(self, trunk):                                       # deepening: new rows start at zero
        G = self.G; self.trunk = trunk; self.bnd = boundary(G, trunk)
        for p in (0, 1):
            for i in trunk[p]:
                for D in (self.Q, self.Z, self.L): D[p].setdefault(i, np.zeros(len(G.iset[p][i]['seqs'])))
            for J in self.bnd[p]: self.xi[p].setdefault(J, self.rng.standard_normal())
    def pol(self, p, i):
        z = self.Z[p][i]; s = z.sum(); return z / s if s > 0 else np.full(len(z), 1. / len(z))
    def beh(self, p):
        G = self.G
        return {i: (self.pol(p, i) if i in self.trunk[p] else self.rho[p][i]) for i in range(len(G.iset[p]))}
    def errors(self, p, M):
        if self.mode == 'exact': return {}
        out = {}
        for J in self.bnd[p]:
            if self.mode == 'noise': z = self.rng.standard_normal()
            elif self.mode == 'bias+': z = abs(self.xi[p][J]) + .5
            else: z = -(abs(self.xi[p][J]) + .5)                         # 'bias-': violates domination (C)
            out[J] = self.eps * z * M[J]
        return out
    def seat(self, p, r_o, bp, t):
        G = self.G
        _, _, _, M = self.ev.run(p, r_o, bp, self.trunk[p])            # masses (degree-1 in rival reach)
        e = self.errors(p, M)
        root, q, V, _ = self.ev.run(p, r_o, bp, self.trunk[p], e)
        w = W(t); dprev, dcur = disc(t - 1), disc(t)
        for i in self.trunk[p]:
            s = G.iset[p][i]['seqs']; gi = q[s] - V[i]
            Rn = np.maximum(0., dprev * self.Q[p][i] + gi); self.Q[p][i] = Rn
            self.Z[p][i] = np.maximum(0., dcur * Rn + gi); self.L[p][i] += w * gi
        dmax = self.ev.maxplan(p, self.trunk[p], {J: max(0., -v) for J, v in e.items()})
        return root, dmax
    def step(self):
        G = self.G; self.t += 1; t = self.t; w = W(t)
        if self.resolver is not None:                                 # CFR-D: re-solve the continuation this round
            tb = [{i: self.pol(p, i) for i in self.trunk[p]} for p in (0, 1)]
            cont = self.resolver.solve(tb); self.rho = [{**self.rho[p], **cont[p]} for p in (0, 1)]
        b0, b1 = self.beh(0), self.beh(1)
        x_t, y_t = G.realization(0, b0), G.realization(1, b1)
        r0, d0 = self.seat(0, y_t, b0, t)
        b0n = self.beh(0); x_n = G.realization(0, b0n)
        r1, d1 = self.seat(1, x_n, b1, t)
        self.sum_x += w * x_t; self.sum_xf += w * x_n; self.sum_y += w * y_t; self.Wsum += w
        self.Gam += w * (r0 + r1); self.Def += w * (d0 + d1)
    # ---- certificates
    def ledger(self):
        tot = 0.
        for p in (0, 1):
            for i, l in self.L[p].items():
                lo = self.Lold[p].get(i) if self.Lold is not None else None
                tot += max(0., float((l + (self.lam * lo if lo is not None else 0.)).max()))
        return tot
    def qform(self):
        return sum(W(self.t) * max(0., float(Q.max())) for p in (0, 1) for Q in self.Q[p].values())
    def a1_violation(self):
        return max(float((self.L[p][i] - W(self.t) * self.Q[p][i]).max()) for p in (0, 1) for i in self.trunk[p])

def eq_rho(G, rng, pert):
    rho = []
    for p in (0, 1):
        b = G.behaviour(p, G.equilibrium(p))
        if pert > 0: b = {i: (1 - pert) * v + pert * rng.dirichlet(np.ones(len(v))) for i, v in b.items()}
        rho.append(b)
    return rho

# ------------------------------------------------------------------------------------------------ fixtures

def fixed(name, gm, T, eps=.05):
    G = efg(gm); ev = Ev = Eval(G); K = np.asarray(abs(G.A).sum(axis=1)).ravel(); Ksum = K.sum()
    rng = np.random.default_rng(1)
    rhos = {'eq': eq_rho(G, rng, 0.), 'pert': eq_rho(G, rng, .2), 'cfrd': None}
    print(f'\n{name}: fixed frontiers, {T} rounds; every round checks (B), (A1), (Q), (P); ε = {eps}')
    for kind in ('balanced', 'unbalanced'):
        tr = cut(G, name, kind)
        for rk, rho in rhos.items():
            for mode in ('exact', 'noise', 'bias+', 'bias-'):
                s = DL(G, ev, tr, rho if rho is not None else eq_rho(G, rng, 0.), mode, eps, np.random.default_rng(7))
                if rho is None: s.resolver = Resolve(G, ev, tr, KRES)
                viol = dict(B=0, A1=0, Q=0, P=0, Pa=0, noD=0); worst = 0.; first = {}
                for _ in range(T):
                    s.step(); Wt = s.Wsum
                    xf, x, y = s.sum_xf / Wt, s.sum_x / Wt, s.sum_y / Wt
                    nc_f, nc_p = G.nashconv(xf, y), G.nashconv(x, y)
                    B = (s.ledger() + s.Gam + s.Def) / Wt; Bq = (s.qform() + s.Gam + s.Def) / Wt
                    noD = (s.ledger() + s.Gam) / Wt
                    tol = 1e-9 * (1 + abs(B))
                    viol['B'] += nc_f > B + tol; viol['A1'] += s.a1_violation() > 1e-7 * W(s.t)
                    viol['Q'] += nc_f > Bq + tol
                    viol['P'] += nc_p > B + float(np.abs(x - xf) @ K) + tol
                    if rho is not None: viol['Pa'] += nc_p > B + 2 * W(s.t) / Wt * Ksum + tol
                    viol['noD'] += nc_f > noD + tol
                    worst = max(worst, nc_f / max(B, 1e-300))
                print(f'   {kind:10s} rho={rk:4s} {mode:6s}: final NC faced {nc_f:.2e} played {nc_p:.2e} <= B {B:.2e}'
                      f' (ledger {s.ledger() / Wt:.1e}, Gamma {s.Gam / Wt:+.1e}, deficit {s.Def / Wt:.1e});'
                      f' violations over {T} rounds: B {viol["B"]}, A1 {viol["A1"]}, Q {viol["Q"]}, P {viol["P"]},'
                      f' P-apriori {viol["Pa"]} | counterexample (no deficit term) {viol["noD"]}', flush=True)

def changing(name, gm, T, tau, eps=.05):
    G = efg(gm); ev = Eval(G); rng = np.random.default_rng(1)
    rA, rB = eq_rho(G, rng, .2), eq_rho(G, rng, 0.)
    trA = cut(G, name, 'balanced' if name == 'LP3' else 'unbalanced')
    trB = cut(G, name, 'unbalanced' if name == 'LP3' else 'balanced')
    print(f'\n{name}: frontier change at round {tau} of {T}; (i) continuation replacement (perturbed -> equilibrium),'
          f' (↑ perturbed -> equilibrium, ↓ equilibrium -> perturbed), (ii) deepening (trunk grows).'
          f' Every round after tau checks Theorem G2')
    for event in ('replace↑', 'replace↓', 'deepen'):
        for variant in ('continue', 'reset λ=0', 'reset λ=1', 'final-rho (counterexample)'):
            for mode in ('exact', 'noise'):
                start = rB if event == 'replace↓' else rA
                s = DL(G, ev, trA, start, mode, eps, np.random.default_rng(7)); viol = 0; last = None
                old = None
                for t in range(1, T + 1):
                    if t == tau + 1:
                        if event == 'replace↑': s.rho = rB
                        elif event == 'replace↓': s.rho = rA
                        else: s.set_trunk([trA[p] | trB[p] for p in (0, 1)]); s.rho = rA
                        if variant.startswith('reset'):
                            lam = 0. if 'λ=0' in variant else 1.
                            old = dict(xf=s.sum_xf.copy(), x=s.sum_x.copy(), y=s.sum_y.copy(), W=s.Wsum, G=s.Gam,
                                       D=s.Def, L=[{i: l.copy() for i, l in s.L[p].items()} for p in (0, 1)], lam=lam)
                            s.reset_state(); s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
                            s.Lold, s.lam = old['L'], lam
                        if variant.startswith('final'):
                            final_old = (s.sum_xf.copy(), s.sum_y.copy())
                    s.step()
                    if t <= tau: continue
                    if old is not None:
                        lam = old['lam']; Wt = lam * old['W'] + s.Wsum
                        xf = (lam * old['xf'] + s.sum_xf) / Wt; y = (lam * old['y'] + s.sum_y) / Wt
                        B = (s.ledger() + lam * (old['G'] + old['D']) + s.Gam + s.Def) / Wt
                    else:
                        Wt = s.Wsum; xf, y = s.sum_xf / Wt, s.sum_y / Wt
                        B = (s.ledger() + s.Gam + s.Def) / Wt
                        if variant.startswith('final'):
                            # deploy the final continuation for every round: replace each round's continuation part
                            bx = G.behaviour(0, xf); by = G.behaviour(1, y)
                            bx = {i: (bx[i] if i in s.trunk[0] else s.rho[0][i]) for i in bx}
                            by = {i: (by[i] if i in s.trunk[1] else s.rho[1][i]) for i in by}
                            xf, y = G.realization(0, bx), G.realization(1, by)
                    nc = G.nashconv(xf, y); viol += nc > B + 1e-9 * (1 + abs(B)); last = (nc, B)
                tag = 'counterexample count' if variant.startswith('final') else 'violations'
                print(f'   {event:7s} {variant:27s} {mode:5s}: final NC {last[0]:.2e} vs bound {last[1]:.2e};'
                      f' {tag} over rounds {tau + 1}..{T}: {viol}', flush=True)

if __name__ == '__main__':
    which = sys.argv[1:] or ['KP13', 'LP3']
    if 'KP13' in which:
        fixed('KP13', Kuhn(13), 300); changing('KP13', Kuhn(13), 300, 100)
    if 'LP3' in which:
        fixed('LP3', Leduc(), 150); changing('LP3', Leduc(), 150, 50)
