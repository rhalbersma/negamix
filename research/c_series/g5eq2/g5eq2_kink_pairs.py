# SPDX-License-Identifier: BSL-1.0
"""For every within-information-set pair (sigma0, sigma) of seat 1 whose q-difference spread exceeds 1e-6 (eps-intercept),
the exact second difference of V along the reachable direction moving behaviour probability from sigma0 to sigma, with
h = 1e-2 and 1e-3 times the smaller of the two probabilities. Kink: (V+ + V- - 2V)/h < 0 and stable in h."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]; EPS = np.array([1e-5, 1e-6, 1e-7])
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
cases = []
for seed in (0, 1):
    rng = np.random.default_rng(seed); tb = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
    cases.append((f'random seed {seed}', tb, CompletedLP(G, ev, trunk).solve(tb)))
cases += [('trajectory t=160',) + tuple(s.resolver.log[159])]
def V(tbx): ee = EqLP(G, trunk, tbx, 0, Mden); ee.value(); return ee.v
for name, tb, cont in cases:
    st = State(G, ev, trunk, tb, cont); p, sd = 1, 0; e = EqLP(G, trunk, tb, sd, Mden); e.value(); v = e.v; nv = e.ns + e.nz
    A = G.A.toarray(); q = {}
    for sg in range(1, G.n[p]):
        I = G.seq_iset[p][sg]
        if I not in trunk[p] or st.r[p][sg] <= 0: continue
        q.setdefault(I, {})[sg] = -A[:, sg] + sum((lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]) for J in G.children[p][sg]), np.zeros(G.n[sd]))
    res = []
    for I in q:
        ks = sorted(q[I])
        for k in ks[1:]:
            sp = []
            for eps in EPS:
                e.tol = eps; x = np.zeros(nv); x[:e.ns] = q[I][k] - q[I][ks[0]]; sp.append(-e.optimize(-x).fun - e.optimize(x).fun)
            s0 = np.polyfit(EPS, sp, 1)[1]
            if s0 <= 1e-6: continue
            a0, a1 = G.iset[p][I]['seqs'].index(ks[0]), G.iset[p][I]['seqs'].index(k); m = min(tb[1][I][a0], tb[1][I][a1]); sds = []
            for f in (1e-2, 1e-3):
                h = f * m; d = np.zeros(len(tb[1][I])); d[a1], d[a0] = h, -h
                sds.append((V([tb[0], {**tb[1], I: tb[1][I] + d}]) + V([tb[0], {**tb[1], I: tb[1][I] - d}]) - 2 * v) / h)
            res.append((s0, sds))
    print(f'{name}: {len(res)} pairs with q-difference spread > 1e-6; (spread, second differences / h at h = 1e-2, 1e-3 x prob): ' +
          '; '.join(f'{a:.1e}: {b[0]:+.1e}, {b[1]:+.1e}' for a, b in res[:8]), flush=True)
