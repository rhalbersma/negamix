# SPDX-License-Identifier: BSL-1.0
"""Direct differentiability test of V along reachable (tangent) directions at the random PBS seed 1 and seed 2:
for each seat-1 trunk information set with >= 2 actions, move probability h between its first two actions and compute
the exact second difference V(rho + h d) + V(rho - h d) - 2 V(rho) (V = seat-0 continuation LP value, i.e. seat 1's
best-response value minimized over seat 0's continuation). Piecewise-linear V: 0 at differentiable points, ~ -c h at a
kink."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parent / 'g5eq'))
from g5eq_diag import *

G = efg(LD4()); S, _, _ = design('LD4', G); trunk = [set(S[0]), set(S[1])]; Mden = [G.A.toarray(), G.A.T.toarray()]
def V(tb): e = EqLP(G, trunk, tb, 0, Mden); e.value(); return e.v
for seed in (1, 2):
    rng = np.random.default_rng(seed); tb = [{i: rng.dirichlet(np.ones(len(G.iset[p][i]['seqs']))) for i in trunk[p]} for p in (0, 1)]
    v0 = V(tb); kinks = []
    for I in sorted(trunk[1]):
        if len(G.iset[1][I]['seqs']) < 2: continue
        sd = []
        for h in (1e-3, 1e-4):
            d = np.zeros(len(G.iset[1][I]['seqs'])); d[0], d[1] = h, -h
            vp = V([tb[0], {**tb[1], I: tb[1][I] + d}]); vm = V([tb[0], {**tb[1], I: tb[1][I] - d}]); sd.append((vp + vm - 2 * v0) / h)
        kinks.append((I, sd))
    big = [k for k in kinks if abs(k[1][1]) > 1e-6]
    print(f'seed {seed}: {len(kinks)} seat-1 trunk infosets tested; second difference / h at h = 1e-3, 1e-4: '
          f'{len(big)} with |.| > 1e-6 (kink); examples ' + ', '.join(f'I{I}: {a:+.2e}, {b:+.2e}' for I, (a, b) in big[:4]), flush=True)
