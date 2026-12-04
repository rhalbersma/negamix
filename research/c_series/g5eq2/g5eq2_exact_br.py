# SPDX-License-Identifier: BSL-1.0
"""Audit of the linear surrogate L_J (G5-EQ B.1, g5eq2 tie-class tests). On Y*, L_J(y) = B_J(y) only if x*_p is an
exact best response at J. For each reached type with surrogate spread > 1e-6, take the two LP solutions y_lo, y_hi that
attain the surrogate's min and max over Y*_tol, and evaluate the exact best-response value B_J at both (tree pass).
Also the exact spread of within-infoset class-sum differences evaluated with B_J at those points."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
cases = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed); tb = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
    cases.append((f'random seed {seed}', tb, CompletedLP(G, ev, trunk).solve(tb)))
cases += [(f'trajectory t={t}',) + tuple(s.resolver.log[t - 1]) for t in (1, 40, 160)]
for name, tb, cont in cases:
    st = State(G, ev, trunk, tb, cont)
    for sd in (0, 1):
        p = 1 - sd; e = EqLP(G, trunk, tb, sd, Mden); e.value(); nv = e.ns + e.nz
        sur, exa = [], []
        for J in st.l[p]:
            if not (st.M[p][J] > 0 and st.rho[p][J] > 0): continue
            c = np.zeros(nv); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J])
            lo = e.optimize(c); hi = e.optimize(-c); sp = -hi.fun - lo.fun
            if sp <= 1e-6: continue
            Bs = []
            for res in (lo, hi):
                y = np.maximum(res.x[:e.ns], 0.); _, _, VB, _ = ev.run(p, y, st.beh[p], trunk[p]); Bs.append(VB[J])
            sur.append(sp); exa.append(abs(Bs[1] - Bs[0]))
        print(f'{name} seat {p}: reached types with surrogate spread > 1e-6: {len(sur)}; max surrogate spread {max(sur, default=0):.2e};'
              f' exact B_J difference at the same two equilibria: max {max(exa, default=0):.2e}, # > 1e-6: {sum(x > 1e-6 for x in exa)}', flush=True)
