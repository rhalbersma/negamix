# SPDX-License-Identifier: BSL-1.0
"""[All positive-own-reach types included, whatever their mass at the LP point.]
Is LD4 seat-1 typed-value non-uniqueness forced on all reachable PBS, or specific to the trajectory? Same exact
test as g5eq2_tieclasses.py at random full-support reachable PBS (Dirichlet trunk behaviours, seeds 0-2)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    tb = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
    cont = CompletedLP(G, ev, trunk).solve(tb); st = State(G, ev, trunk, tb, cont)
    for sd in (1, 0):
        p = 1 - sd; e = EqLP(G, trunk, tb, sd, Mden); e.value(); nv = e.ns + e.nz; ind, diffs = [], []
        by = {}
        for J in st.l[p]:
            if st.rho[p][J] > 0:
                c = np.zeros(nv); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]); ind.append(-e.optimize(-c).fun - e.optimize(c).fun)
                sg = G.iset[p][J]['parent']; by.setdefault(G.seq_iset[p][sg], {}).setdefault(sg, []).append(J)
        for I, cl in by.items():
            S_ = {sg: sum(lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]) for J in Js) for sg, Js in cl.items()}; ks = sorted(S_)
            for k in ks[1:]:
                x = np.zeros(nv); x[:e.ns] = S_[k] - S_[ks[0]]; diffs.append(-e.optimize(-x).fun - e.optimize(x).fun)
        print(f'random PBS seed {seed} seat {p}: reached types {len(ind)}, individual spread max {max(ind, default=0):.2e}'
              f' ({sum(x > 1e-6 for x in ind)} > 1e-6); within-infoset class-sum differences max {max(diffs, default=0):.2e}'
              f' ({sum(x > 1e-6 for x in diffs)}/{len(diffs)} > 1e-6)', flush=True)
