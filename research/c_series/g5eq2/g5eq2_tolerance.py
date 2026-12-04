# SPDX-License-Identifier: BSL-1.0
"""Tolerance audit of the multiplicity measurements (G5-EQ B.1 and this note). The measured set is
Y*_tol = {y : opponent BR value <= v* + tol}, not Y*. If V is weakly sharp along some direction (tiny counterfactual
mass), Y*_tol can be wide although Y* is a point. Spreads that shrink with tol are relaxation artifacts; spreads that
stay constant as tol -> 0 are genuine. Checked at the random PBS (seed 1) and at the #139 trajectory PBS t = 160."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
rng = np.random.default_rng(1); tb1 = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
cases = [('random seed 1', tb1, CompletedLP(G, ev, trunk).solve(tb1)), ('trajectory t=160',) + tuple(s.resolver.log[159])]
from scipy.optimize import linprog
class TightLP(EqLP):
    """EqLP with HiGHS primal/dual feasibility tolerances 1e-10 (default 1e-7)."""
    def lp(self, c, Aub=None, bub=None, extra_bounds=None):
        A = self.Aub if Aub is None else Aub; b = np.zeros(A.shape[0]) if bub is None else bub
        res = linprog(c, A_ub=A, b_ub=b, A_eq=self.Aeq, b_eq=self.beq, bounds=self.bounds, method='highs',
                      options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)); self.n_lp += 1
        assert res.status == 0, res.message
        return res
for LPC, lab in ((EqLP, 'HiGHS default'), (TightLP, 'HiGHS 1e-10')):
  for name, tb, cont in cases:
    st = State(G, ev, trunk, tb, cont); p, sd = 1, 0
    for rel in ((1e-7, 1e-9, 1e-11, 0.) if LPC is EqLP else (1e-9, 0.)):
        e = LPC(G, trunk, tb, sd, Mden); e.value(); e.tol = rel * (1 + abs(e.v)); nv = e.ns + e.nz; sp = []
        for J in st.l[p]:
            if st.M[p][J] > 0 and st.rho[p][J] > 0:
                c = np.zeros(nv); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J])
                try: sp.append((-e.optimize(-c).fun - e.optimize(c).fun, st.M[p][J]))
                except AssertionError: sp.append((float('nan'), st.M[p][J]))
        big = [x for x in sp if x[0] > 1e-6]
        print(f'[{lab}] {name}: tol = {rel:.0e}(1+|v*|): seat 1 reached types {len(sp)}, max spread {max(x[0] for x in sp):.2e},'
              f' # > 1e-6: {len(big)}, min mass among those {min((x[1] for x in big), default=float("nan")):.1e}', flush=True)
