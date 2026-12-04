# SPDX-License-Identifier: BSL-1.0
"""Per-type detail of the reached-type typed-value spreads at selected PBS of the #139 LD4 S1 trajectory:
own reach rho, counterfactual mass, raw spread (cf units) and spread per unit mass, split by rho thresholds."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here))
from g5eq_diag import *

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
for t in (1, 40, 160):
    st = State(G, ev, trunk, *s.resolver.log[t - 1])
    for sd in (0, 1):
        p = 1 - sd; tb = [{i: st.beh[q][i] for i in trunk[q]} for q in (0, 1)]; e = EqLP(G, trunk, tb, sd, Mden); e.value(); nv = e.ns + e.nz
        rows = []
        for J in st.l[p]:
            if st.M[p][J] <= 0 or st.rho[p][J] <= 0: continue
            c = np.zeros(nv); c[:e.ns] = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J])
            lo = e.optimize(c).fun; hi = -e.optimize(-c).fun; rows.append((hi - lo, st.rho[p][J], st.M[p][J]))
        big = [r for r in rows if r[1] >= 1e-6]; tiny = [r for r in rows if r[1] < 1e-6]
        f = lambda rs: (max((r[0] for r in rs), default=0.), sum(r[0] > 1e-6 for r in rs), len(rs))
        print(f't={t} seat {p}: reached types with rho >= 1e-6: max raw spread {f(big)[0]:.2e}, # spread > 1e-6: {f(big)[1]}/{f(big)[2]};'
              f' rho < 1e-6: max raw spread {f(tiny)[0]:.2e}, # > 1e-6: {f(tiny)[1]}/{f(tiny)[2]}, min rho {min((r[1] for r in tiny), default=float("nan")):.1e};'
              f' top-3 (raw spread, rho, mass): ' + ', '.join(f'({a:.2e}, {b:.1e}, {c:.1e})' for a, b, c in sorted(rows, reverse=True)[:3]), flush=True)
