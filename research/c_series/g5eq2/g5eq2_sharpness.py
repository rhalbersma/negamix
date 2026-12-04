# SPDX-License-Identifier: BSL-1.0
"""Weak-sharpness audit of every multiplicity measurement (G5-EQ B.1; this note). The LP-measured set is the
eps-optimal set Y*_eps = {y : V-objective <= v* + eps}; the exact equilibrium set is Y*_0. For a piecewise-linear V the
spread of a linear functional over Y*_eps is affine in eps for small eps: spread(eps) = s0 + eps / kappa. We measure
spread at eps = 1e-5, 3e-6, 1e-6, 3e-7, 1e-7 (above HiGHS noise) and report the fitted intercept s0 (the exact-set
spread) and slope 1/kappa, for the types / differences with the largest eps = 1e-9 spreads."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *
from g5r_reference import CompletedLP

G = efg(LD4()); ev = Eval(G); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]
D = [desc_seqs(G, p) for p in (0, 1)]; Mden = [G.A.toarray(), G.A.T.toarray()]
EPS = np.array([1e-5, 3e-6, 1e-6, 3e-7, 1e-7])
s = Sim(G, ev, trunk, 'S1'); s.resolver = Rec(G, ev, trunk)
for t in range(160): s.step()
cases = []
for seed in (0, 1):
    rng = np.random.default_rng(seed); tb = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
    cases.append((f'random seed {seed}', tb, CompletedLP(G, ev, trunk).solve(tb)))
cases += [(f'trajectory t={t}',) + tuple(s.resolver.log[t - 1]) for t in (1, 40, 160)]
out = {}
for name, tb, cont in cases:
    st = State(G, ev, trunk, tb, cont); p, sd = 1, 0
    e = EqLP(G, trunk, tb, sd, Mden); e.value(); v = e.v; nv = e.ns + e.nz
    # candidate functionals: individual reached types and within-infoset class-sum differences
    funcs = []
    by = {}
    for J in st.l[p]:
        if st.rho[p][J] > 0:
            c = lin_coef(G, p, st.r[p], D[p], J, st.rho[p][J]); funcs.append(('type', c))
            sg = G.iset[p][J]['parent']; by.setdefault(G.seq_iset[p][sg], {}).setdefault(sg, []).append(c)
    for I, cl in by.items():
        ks = sorted(cl); S_ = {k: sum(cl[k]) for k in ks}
        for k in ks[1:]: funcs.append(('diff', S_[k] - S_[ks[0]]))
    def spread(c, eps):
        e.tol = eps; x = np.zeros(nv); x[:e.ns] = c; return -e.optimize(-x).fun - e.optimize(x).fun
    e.tol = 1e-9 * (1 + abs(v)); base = [(kind, c, spread(c, e.tol)) for kind, c in funcs]
    res = {}
    for kind in ('type', 'diff'):
        top = sorted([b for b in base if b[0] == kind], key=lambda b: -b[2])[:5]
        fits = []
        for _, c, s9 in top:
            sp = np.array([spread(c, eps) for eps in EPS]); slope_, s0 = np.polyfit(EPS, sp, 1); fits.append((s9, s0, slope_))
        res[kind] = fits
        print(f'{name} seat {p} {kind:4s}: top-5 eps=1e-9 spreads -> fitted exact-set spread s0 (and 1/kappa): ' +
              ', '.join(f'{a:.2e} -> {b:.2e} ({c:.1e})' for a, b, c in fits), flush=True)
    out[name] = res
import json; json.dump({k: {kk: [list(map(float, f)) for f in vv] for kk, vv in v.items()} for k, v in out.items()}, open(Path(__file__).resolve().parent / 'g5eq2_sharpness.json', 'w'))
