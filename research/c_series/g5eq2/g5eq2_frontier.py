# SPDX-License-Identifier: BSL-1.0
"""Corrected decomposition (docs/g5-eq2.md A.1'): max_x u_p(x, y) = c_T + sum_sigma rho_sigma q_sigma(y), where sigma runs
over p's frontier sequences (trunk sequences with continuation children or rival-continuation terminals) and
q_sigma(y) = g_sigma(y) + sum_{J child of sigma} B_J(y); g_sigma(y) is the payoff of terminals whose p-sequence is sigma
(it depends on y when the rival acts in its continuation before p's next decision -- LD4: seat 0 doubting at depth 2).
Reachable PBS move rho_sigma inside each trunk information set's simplex, so differentiability along reachable
directions determines the within-information-set differences of q_sigma. Spreads over the exact equilibrium set are
measured with the eps-extrapolation of g5eq2_sharpness.py (intercept s0)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
EPS = np.array([1e-5, 1e-6, 1e-7])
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
        p = 1 - sd; e = EqLP(G, trunk, tb, sd, Mden); e.value(); v = e.v; nv = e.ns + e.nz
        gcoef = lambda sg: (G.A.toarray()[sg, :] if p == 0 else -G.A.toarray()[:, sg])
        q, Ssum = {}, {}
        for sg in range(1, G.n[p]):
            I = G.seq_iset[p][sg]
            if I not in trunk[p] or st.r[p][sg] <= 0: continue
            kids = [J for J in G.children[p][sg]]
            if not kids and not np.any(gcoef(sg)): continue
            Bs = sum((lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]) for J in kids), np.zeros(G.n[sd]))
            q.setdefault(I, {})[sg] = gcoef(sg) + Bs; Ssum.setdefault(I, {})[sg] = Bs
        def s0(c):
            sp = []
            for eps in EPS:
                e.tol = eps; x = np.zeros(nv); x[:e.ns] = c; sp.append(-e.optimize(-x).fun - e.optimize(x).fun)
            return np.polyfit(EPS, sp, 1)[1]
        dq, ds = [], []
        for I in q:
            ks = sorted(q[I])
            for k in ks[1:]: dq.append(s0(q[I][k] - q[I][ks[0]])); ds.append(s0(Ssum[I][k] - Ssum[I][ks[0]]))
        print(f'{name} seat {p}: {len(dq)} within-infoset differences; exact-set spread (eps-intercept) of q_sigma differences:'
              f' max {max(dq, default=0):.1e} (# > 1e-6: {sum(x > 1e-6 for x in dq)}); of boundary-only class sums: max {max(ds, default=0):.1e}'
              f' (# > 1e-6: {sum(x > 1e-6 for x in ds)})', flush=True)
