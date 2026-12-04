# SPDX-License-Identifier: BSL-1.0
"""[Class membership: every type with positive own reach, whatever its mass at the LP point -- mass is endogenous
for seat 1, and L_J = B_J holds on all of Y* for every rho_J > 0.]
Tie classes on LD4 (docs/g5-eq2.md A.3): boundary types of seat p sharing an own parent sequence always have equal
own reach, so reachable PBS lie in the subspace rho_J = rho_J' within classes. Over the exact equilibrium set at fixed
PBS of the #139 S1 trajectory (regenerated, unchanged), compare the spread of each class sum sum_{J in C} L_J(y) with the
spread of the individual L_J (reached, positive-mass types). Seat 0's classes are separated by seat 1's trunk bid
(exogenous mass); seat 1's by seat 0's continuation bid (endogenous mass)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
for t in (40, 160):
    st = State(G, ev, trunk, *s.resolver.log[t - 1])
    for sd in (1, 0):
        p = 1 - sd; tb = [{i: st.beh[q][i] for i in trunk[q]} for q in (0, 1)]; e = EqLP(G, trunk, tb, sd, Mden); e.value(); nv = e.ns + e.nz
        cls = {}
        for J in st.l[p]:
            if st.rho[p][J] > 0: cls.setdefault(G.iset[p][J]['parent'], []).append(J)
        cls = {k: v for k, v in cls.items() if len(v) >= 2}
        ind, sums = [], []
        for k, Js in cls.items():
            cs = [lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]) for J in Js]
            for c in cs:
                x = np.zeros(nv); x[:e.ns] = c; ind.append(-e.optimize(-x).fun - e.optimize(x).fun)
            x = np.zeros(nv); x[:e.ns] = sum(cs); sums.append(-e.optimize(-x).fun - e.optimize(x).fun)
        sep = 'seat 1 trunk bid (exogenous)' if p == 0 else "seat 0's continuation bid (endogenous)"
        print(f't={t} seat {p} (classes separated by {sep}): {len(cls)} tie classes with >= 2 positive-reach types;'
              f' max individual spread {max(ind, default=0):.2e} ({sum(x > 1e-6 for x in ind)}/{len(ind)} > 1e-6);'
              f' max class-sum spread {max(sums, default=0):.2e} ({sum(x > 1e-6 for x in sums)}/{len(sums)} > 1e-6)', flush=True)

# Differences of class sums within one trunk information set of seat p: S_sigma - S_sigma0 for sigma, sigma0 in I.
# Reachable PBS move only along directions with sum_{sigma in I} d_sigma = 0 (behaviour simplex), so differentiability
# of V restricted to the reachable set can determine only these differences (and not a per-I constant).
print('--- within-infoset differences of class sums', flush=True)
for t in (40, 160):
    st = State(G, ev, trunk, *s.resolver.log[t - 1])
    for sd in (1, 0):
        p = 1 - sd; tb = [{i: st.beh[q][i] for i in trunk[q]} for q in (0, 1)]; e = EqLP(G, trunk, tb, sd, Mden); e.value(); nv = e.ns + e.nz
        by = {}
        for J in st.l[p]:
            if st.rho[p][J] > 0:
                sg = G.iset[p][J]['parent']; by.setdefault(G.seq_iset[p][sg], {}).setdefault(sg, []).append(J)
        diffs, tots = [], []
        for I, cl in by.items():
            S_ = {sg: sum(lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]) for J in Js) for sg, Js in cl.items()}
            ks = sorted(S_); x = np.zeros(nv); x[:e.ns] = sum(S_[k] * st.rho[p][cl[k][0]] for k in ks)
            tots.append(-e.optimize(-x).fun - e.optimize(x).fun)          # rho-weighted infoset total
            for k in ks[1:]:
                x = np.zeros(nv); x[:e.ns] = S_[k] - S_[ks[0]]; diffs.append(-e.optimize(-x).fun - e.optimize(x).fun)
        print(f't={t} seat {p}: {len(by)} trunk infosets; max spread of within-infoset class-sum differences {max(diffs, default=0):.2e}'
              f' ({sum(x > 1e-6 for x in diffs)}/{len(diffs)} > 1e-6); max spread of rho-weighted infoset totals {max(tots, default=0):.2e}'
              f' ({sum(x > 1e-6 for x in tots)}/{len(tots)} > 1e-6)', flush=True)
