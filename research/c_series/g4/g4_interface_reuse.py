# SPDX-License-Identifier: BSL-1.0
"""Fixture G4 (#124): certificate-aware interface reuse and closure. docs/g4-interface-reuse.md.

Exact tests on KP13, LP3 and LD4 (#128 rules) of which frontier objects stay valid, stay useful only as heuristics, or
need repair, under range changes, continuation replacement, nested expansion, contraction, zero/tiny reach and
straddling information sets; plus continuation-policy transport across deepening (untested in G3).

Cap representations for seat i's boundary type J, all computed against the rival continuation rho:
  scalar     U_J = B_J(rho) at the entry ranges where it was computed (counterfactual units)
  floor      scalar + eps, eps = 1e-3 max_J M_J  (a positive width floor)
  rescaled   scalar x (new mass / old mass) of J               (heuristic)
  typed      sum_o M_J^o(new) t_J(o): per-rival-type values per unit mass, t_J(o) obtained from a structural probe
             (rival trunk uniform, so every rival type reaches J); zero rival mass gives an exactly zero cap
  witness    the old best-response plan's value at the new ranges (a lower bound)
"""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g3'): sys.path.insert(0, str(here.parent / d))
sys.path.insert(0, str(here))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from ld4_game import LD4
from g1_depth_limited import boundary, Eval, DL, Resolve, W
from c5_pred_prune import disc

# ------------------------------------------------------------------------------------------------ cuts

def cuts(name, G):
    def mk(pred): return [set(i for i in range(len(G.iset[p])) if pred(G.iset_pub[p][i])) for p in (0, 1)]
    if name == 'KP13':
        return {'A': mk(lambda u: u in ('', 'c')), 'B': mk(lambda u: u in ('', 'c', 'b'))}
    if name == 'LP3':
        return {'A': mk(lambda u: '/' not in u), 'B': mk(lambda u: '/' not in u or '[0]' in u),
                'C': mk(lambda u: '/' not in u or '[0]' in u or '[1]' in u)}
    nb = lambda u: 0 if u == '' else len(u.split(','))
    return {'A': mk(lambda u: nb(u) < 1), 'B': mk(lambda u: nb(u) < 2), 'C': mk(lambda u: nb(u) < 3)}

# ------------------------------------------------------------------------------------------------ helpers

def private(G, p, i): return list(G.ikey[p].keys())[list(G.ikey[p].values()).index(i)][1]

class Ctx:
    def __init__(self, G):
        self.G = G; self.ev = Eval(G)
        self.priv = [[None] * len(G.iset[p]) for p in (0, 1)]
        for p in (0, 1):
            for key, i in G.ikey[p].items(): self.priv[p][i] = key[1]
        self.types = [sorted(set(self.priv[p])) for p in (0, 1)]
        self.seqpriv = [np.array([-1] + [self.priv[p][G.seq_iset[p][s]] for s in range(1, G.n[p])]) for p in (0, 1)]
    def masked(self, o, r, priv):
        out = r.copy(); keep = self.seqpriv[o] == priv; keep[0] = True; out[~keep] = 0.; return out
    def BM(self, i, trunk, beh_i, r_o):
        _, _, V, M = self.ev.run(i, r_o, beh_i, trunk[i]); return V, M
    def inside(self, i, trunk):
        """Rival rows inside the subtrees of seat i's boundary types (public extension of a boundary state)."""
        G = self.G; o = 1 - i; P = [G.iset_pub[i][J] for J in boundary(G, trunk)[i]]
        return set(k for k in range(len(G.iset[o])) if any(G.iset_pub[o][k].startswith(u) and G.iset_pub[o][k] != u
                                                             for u in P))
    def typed_values(self, i, trunk, beh_i, rho_o):
        """t_J(o) per unit mass from a structural probe: every rival row outside the boundary subtrees uniform (so
        every structurally possible rival type reaches J), rival rows inside the subtrees = rho_o."""
        G = self.G; o = 1 - i; ins = self.inside(i, trunk)
        probe = {k: (rho_o[k] if k in ins else np.full(len(G.iset[o][k]['seqs']), 1. / len(G.iset[o][k]['seqs'])))
                 for k in range(len(G.iset[o]))}
        r = G.realization(o, probe); bnd = boundary(G, trunk)[i]; t = {}
        for q in self.types[o]:
            V, M = self.BM(i, trunk, beh_i, self.masked(o, r, q))
            for J in bnd: t[(J, q)] = V[J] / M[J] if M[J] > 0 else 0.
        return t
    def masses(self, i, trunk, beh_i, r_o):
        bnd = boundary(self.G, trunk)[i]; out = {}
        for q in self.types[1 - i]:
            _, M = self.BM(i, trunk, beh_i, self.masked(1 - i, r_o, q))
            for J in bnd: out[(J, q)] = M[J]
        return out

def eq_beh(G): return [G.behaviour(p, G.equilibrium(p)) for p in (0, 1)]
def perturb(beh, rows, rng, a):
    return {k: ((1 - a) * v + a * rng.dirichlet(np.ones(len(v))) if k in rows else v) for k, v in beh.items()}
def full(G, beh, p): return G.realization(p, beh)

# ------------------------------------------------------------------------------------------------ tests

def caps_under_change(c, trunk, trunk0, trunk1, rho0, rho1, label):
    """Caps computed at (trunk0, rho0) checked against exact B at (trunk1, rho1), same cut."""
    G = c.G; res = {}
    for i in (0, 1):
        o = 1 - i; bnd = boundary(G, trunk)[i]
        if not bnd: continue
        b0, b1 = trunk0[o], trunk1[o]                         # complete rival behaviours
        r0, r1 = full(G, b0, o), full(G, b1, o)
        V0, M0 = c.BM(i, trunk, trunk0[i], r0); V1, M1 = c.BM(i, trunk, trunk1[i], r1)
        eps = 1e-3 * max(M0.max(), 1e-300)
        t = c.typed_values(i, trunk, trunk0[i], trunk0[o]); m1 = c.masses(i, trunk, trunk1[i], r1)
        # witness: old BR plan below each J, evaluated at the new ranges and continuation
        _, bry, _ = G.br(i, r0); wb = G.behaviour(i, bry)
        beh_w = {k: (trunk1[i][k] if k in trunk[i] else wb[k]) for k in range(len(G.iset[i]))}
        _, _, Vw, _ = c.ev.run(i, r1, beh_w, trunk[i], onpolicy=True)
        cnt = dict(zero_new=0, zero_exact=0, scalar=0, floor=0, rescaled=0, typed=0, witness_lb=0, zero_old=0, zero_to_pos=0, n=0)
        loose = []
        for J in bnd:
            B = V1[J]; tol = 1e-9 * (1 + abs(B)); cnt['n'] += 1
            cnt['scalar'] += B > V0[J] + tol; cnt['floor'] += B > V0[J] + eps + tol
            resc = V0[J] * M1[J] / M0[J] if M0[J] > 0 else eps
            cnt['rescaled'] += B > resc + tol
            ty = sum(t[(J, q)] * m1[(J, q)] for q in c.types[o]); cnt['typed'] += B > ty + tol
            cnt['witness_lb'] += Vw[J] > B + tol
            if M1[J] == 0:
                cnt['zero_new'] += 1; cnt['zero_exact'] += (ty == 0.) and (B == 0.)
            if M0[J] == 0:
                cnt['zero_old'] += 1; cnt['zero_to_pos'] += M1[J] > 0
            if abs(B) > 1e-12: loose.append((ty - B) / max(M1[J], 1e-300))
        res[i] = (cnt, np.median(loose) if loose else 0.)
    for i, (cnt, lo) in res.items():
        print(f'      {label} seat {i}: types {cnt["n"]} (zero old mass {cnt["zero_old"]}, of which positive after'
              f' {cnt["zero_to_pos"]}; zero new mass {cnt["zero_new"]}, typed cap and exact both exactly 0 at'
              f' {cnt["zero_exact"]}); violations: scalar {cnt["scalar"]}, floor {cnt["floor"]}, rescaled'
              f' {cnt["rescaled"]}, typed {cnt["typed"]}; witness above exact {cnt["witness_lb"]};'
              f' typed looseness per unit mass (median) {lo:.3f}', flush=True)
    return res

def contraction(c, cutB, cutA, trunkB_beh, rho, label='B -> A'):
    """B -> A: rows of B outside A move into the continuation with their trunk policy. New boundary caps by
    nested composition (trunk BR over the moved rows with leaves = typed caps of B's boundary types) vs exact."""
    G = c.G; out = []
    for i in (0, 1):
        o = 1 - i
        rho_new = [{k: (trunkB_beh[p][k] if (k in cutB[p] and k not in cutA[p]) else rho[p][k])
                    for k in range(len(G.iset[p]))} for p in (0, 1)]
        bA = boundary(G, cutA)[i]
        if not bA: continue
        ro = full(G, {**trunkB_beh[o], **{k: rho_new[o][k] for k in range(len(G.iset[o])) if k not in cutA[o]}}, o)
        V, M = c.BM(i, cutA, trunkB_beh[i], ro)                     # exact new caps (repair by a pass)
        # composition: B's boundary typed caps as leaves, BR over seat-i rows in B \ A
        VB, _ = c.BM(i, cutB, trunkB_beh[i], ro)
        bB = set(boundary(G, cutB)[i]); g = G.payoff_vec(i, ro); Vc = np.zeros(len(G.iset[i])); q = g.copy()
        for k in range(len(G.iset[i]) - 1, -1, -1):
            I = G.iset[i][k]
            if k in bB: Vc[k] = VB[k]; continue
            if k in cutA[i] or k not in cutB[i]: continue
            for sq in I['seqs']: q[sq] = g[sq] + sum(Vc[j] for j in G.children[i][sq])
            Vc[k] = float(q[I['seqs']].max())
        viol = sum(Vc[J] < V[J] - 1e-9 * (1 + abs(V[J])) for J in bA)
        gap = max((Vc[J] - V[J]) for J in bA)
        out.append(f'seat {i}: {len(bA)} new boundary types; composed cap below exact: {viol}; max composition'
                   f' slack {gap:.1e}')
    print(f'      contraction {label}: ' + '; '.join(out), flush=True)

def straddle(c, name, pub, seat=0, iters=20):
    """Freeze exactly the rows of a region and run #88 on every other row. The region's interface is seat 0's typed
    best-response values per unit mass at its entry types (they depend only on the rival's rows inside the region).
    (a) closed public region (all infosets under the public prefix): every infoset meeting it lies inside it;
    (b) non-public region (seat 0's rows under the prefix for one private value): the rival infosets inside it also
        contain seat 0's other private values, so they are not region rows and keep being updated."""
    G = c.G
    under = [set(k for k in range(len(G.iset[p])) if G.iset_pub[p][k].startswith(pub)) for p in (0, 1)]
    trunk = [set(range(len(G.iset[p]))) - under[p] for p in (0, 1)]
    i = seat; c0 = c.types[i][0]
    entry_all = boundary(G, trunk)[i]; entry_c0 = [J for J in entry_all if c.priv[i][J] == c0]
    def run(frozen, entry):
        beh = [perturb(b, set(range(len(b))), np.random.default_rng(5), .3) for b in eq_beh(G)]
        Q = [{k: np.zeros(len(G.iset[p][k]['seqs'])) for k in range(len(G.iset[p]))} for p in (0, 1)]
        def iface():
            t = c.typed_values(i, trunk, beh[i], beh[1 - i])
            return np.array([t[(J, q)] for J in entry for q in c.types[1 - i]])
        f0 = iface(); drift = 0.
        for t in range(1, iters + 1):
            for p in (0, 1):
                ro = full(G, beh[1 - p], 1 - p); _, q, V, _ = c.ev.run(p, ro, beh[p], set(range(len(G.iset[p]))))
                for k in range(len(G.iset[p])):
                    if k in frozen[p]: continue
                    sq = G.iset[p][k]['seqs']; gk = q[sq] - V[k]
                    Q[p][k] = np.maximum(0., disc(t - 1) * Q[p][k] + gk); z = np.maximum(0., disc(t) * Q[p][k] + gk)
                    beh[p][k] = z / z.sum() if z.sum() > 0 else np.full(len(z), 1. / len(z))
            drift = max(drift, float(np.abs(iface() - f0).max()))
        return drift
    dA = run(under, entry_all)
    fz = [set(), set()]; fz[i] = set(k for k in under[i] if c.priv[i][k] == c0)
    dB = run(fz, entry_c0)
    print(f'      straddling ({name}, public prefix "{pub}"): max drift of the stored typed interface over {iters}'
          f' #88 iterations outside the frozen region: closed public region {dA:.1e}; non-closed region (seat {i}\'s'
          f' rows for one private value) {dB:.1e}; rival rows inside the entry subtrees: {len(c.inside(i, trunk))}', flush=True)

def transport_policy(name, gm, cutsel, tau, T, k, thresholds):
    """G3 'cold' arm (clock restart) with and without compatible continuation-policy transport at the deepening."""
    G = efg(gm); c = Ctx(G); cs = cuts(name, G); trA, trB = cs[cutsel[0]], cs[cutsel[1]]
    from g3_iterative_deepening import region_counts, Work
    cA, cB = region_counts(G, trA), region_counts(G, trB)
    print(f'\n  {name} continuation-policy transport across deepening {cutsel[0]} -> {cutsel[1]} at {tau}/{T}, K = {k}')
    for arm in ('reinit (G3)', 'policy transport', 'state transport'):
        s = DL(G, c.ev, trA, eq_beh(G), 'exact', 0., np.random.default_rng(7)); s.resolver = Resolve(G, c.ev, trA, k)
        work = Work(); acc = np.inf; hits = {}
        for t in range(1, T + 1):
            if t == tau + 1:
                old = s.resolver; s.set_trunk(trB); s.reset_state()
                s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
                new = Resolve(G, c.ev, trB, k)
                if arm != 'reinit (G3)':
                    for p in (0, 1):
                        for r in new.cont[p]:
                            if r in old.cont[p]:
                                new.Z[p][r] = old.Z[p][r].copy()
                                if arm == 'state transport': new.Q[p][r] = old.Q[p][r].copy()
                        for r in trB[p] - trA[p]:                   # rows moving into the trunk: first policy
                            if r in old.cont[p]: s.Z[p][r] = old.Z[p][r].copy()
                    if arm == 'state transport': new.t = old.t
                s.resolver = new
            s.step(); work.round(cA if t <= tau else cB, k)
            Wt = s.Wsum; B = (s.ledger() + s.Gam + s.Def) / Wt
            nc = G.nashconv(s.sum_xf / Wt, s.sum_y / Wt); assert nc <= B + 1e-9 * (1 + abs(B))
            acc = min(acc, B)
            if t > tau:
                for th in thresholds:
                    if th not in hits and acc <= th: hits[th] = work.total()
        print(f'    {arm:17s}: final bound {B:.2e} (NC {nc:.2e}); work to accepted bound {thresholds}: '
              + ', '.join(f'{hits[th] / 1e3:.0f}k' if th in hits else '-' for th in thresholds), flush=True)

def main(name, gm):
    G = efg(gm); c = Ctx(G); cs = cuts(name, G); rng = np.random.default_rng(11)
    eq = eq_beh(G); rhoP = [perturb(eq[p], set(range(len(G.iset[p]))), np.random.default_rng(13), .3) for p in (0, 1)]
    print(f'\n{name}: infosets {len(G.iset[0])}/{len(G.iset[1])}, cuts ' +
          ', '.join(f'{k}: trunk {len(v[0])}/{len(v[1])}' for k, v in cs.items()), flush=True)
    for ck, tr in cs.items():
        if ck == 'A' and name != 'LD4': continue
        ins = [c.inside(1, tr), c.inside(0, tr)]                            # rows inside seat p's opponents' subtrees
        outside = [set(range(len(G.iset[p]))) - ins[p] for p in (0, 1)]
        print(f'  cut {ck}:', flush=True)
        x1 = [perturb(eq[p], outside[p], rng, .4) for p in (0, 1)]          # entry-range change (zero -> positive)
        caps_under_change(c, tr, eq, x1, eq, eq, 'entry ranges      ')
        xt = [{k: ((v + 1e-6) / (v + 1e-6).sum() if k in outside[p] else v) for k, v in eq[p].items()} for p in (0, 1)]
        caps_under_change(c, tr, eq, xt, eq, eq, 'tiny reach opened ')
        xr = [perturb(eq[p], ins[p], np.random.default_rng(13), .3) for p in (0, 1)]
        caps_under_change(c, tr, eq, xr, eq, eq, 'continuation repl.')
    keys = list(cs.keys())
    for a, b in zip(keys, keys[1:]):
        print(f'  nested expansion {a} -> {b} with a trunk re-solve (caps computed at the start, cut {b}):', flush=True)
        ins = [c.inside(1, cs[b]), c.inside(0, cs[b])]
        xb = [perturb(eq[p], set(range(len(G.iset[p]))) - ins[p], rng, .4) for p in (0, 1)]
        caps_under_change(c, cs[b], eq, xb, eq, eq, f'expand {a}->{b}     ')
        contraction(c, cs[b], cs[a], xb, eq, f'{b} -> {a}')
    if name == 'KP13': straddle(c, name, 'c', seat=1)
    elif name == 'LP3': straddle(c, name, 'bc')
    else: straddle(c, name, '0')

if __name__ == '__main__':
    which = sys.argv[1:] or ['KP13', 'LP3', 'LD4']
    G_ = {'KP13': Kuhn(13), 'LP3': Leduc(), 'LD4': LD4()}
    for n in which: main(n, G_[n])
    if 'KP13' in which: transport_policy('KP13', Kuhn(13), ('A', 'B'), 60, 300, 8, (1e-3, 1e-5, 1e-7))
    if 'LP3' in which: transport_policy('LP3', Leduc(), ('A', 'B'), 50, 200, 8, (0.25, 0.21, 0.2))
    if 'LD4' in which: transport_policy('LD4', LD4(), ('B', 'C'), 40, 160, 8, (0.4, 0.25, 0.18))
