# SPDX-License-Identifier: BSL-1.0
"""G5 diagnostic: certificate decomposition (ledger vs Gamma) for balanced-shallow; run from this directory."""
import sys; sys.path.insert(0, '.'); sys.argv = ['x']
import numpy as np, g5_selective_schedules as g5
from g1_depth_limited import DL, Resolve, Eval, eq_rho
from c5_warm import efg
for name, k in (('KP13', 8), ('KP13', 32), ('LP3', 8)):
    gm, T = g5.GAMES[name]; G = efg(gm); ev = Eval(G); S, U, half = g5.design(name, G)
    tr = [set(S[0]), set(S[1])]
    s = DL(G, ev, tr, eq_rho(G, np.random.default_rng(1), 0.), 'exact', 0., np.random.default_rng(7)); s.resolver = Resolve(G, ev, tr, k)
    for t in range(1, T + 1):
        s.step()
        if t in (T // 4, T // 2, T):
            W = s.Wsum; x = s.sum_xf / W; y = s.sum_y / W
            # alternation-free part: seat roots against the SAME complete profile (current iterates)
            print(f'{name} K{k} t{t}: ledger/W {s.ledger()/W:.2e}  Gamma/W {s.Gam/W:.2e}  NC {G.nashconv(x, y):.2e}', flush=True)
