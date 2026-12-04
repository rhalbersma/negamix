# SPDX-License-Identifier: BSL-1.0
"""G5 diagnostic: Gamma split by seat and an approximate alternation reference (seat 1 vs pre-update seat 0)."""
import sys; sys.path.insert(0, '.'); sys.argv = ['x']
import numpy as np, g5_selective_schedules as g5
import g1_depth_limited as g1
from g1_depth_limited import DL, Resolve, Eval, eq_rho, W
from c5_warm import efg
for name in ('KP13', 'LP3'):
    gm, T = g5.GAMES[name]; G = efg(gm); ev = Eval(G); S, U, half = g5.design(name, G)
    tr = [set(S[0]), set(S[1])]
    s = DL(G, ev, tr, eq_rho(G, np.random.default_rng(1), 0.), 'exact', 0., np.random.default_rng(7)); s.resolver = Resolve(G, ev, tr, 8)
    acc = np.zeros(3); orig = s.seat
    def seat(p, r_o, bp, t):
        root, d = orig(p, r_o, bp, t); acc[p] += W(t) * root; return root, d
    s.seat = seat
    for t in range(1, T + 1):
        b0 = s.beh(0)
        s.step()
        # alternation-free reference: seat 1 against seat 0's pre-update policy (same continuation)
        x_t = G.realization(0, {**b0, **{i: s.rho[0][i] for i in s.resolver.cont[0]}})
        r1ref, _, _, _ = ev.run(1, x_t, s.beh(1), s.trunk[1]); acc[2] += W(t) * r1ref
    Wt = s.Wsum
    print(f'{name}: Gamma/W {s.Gam/Wt:.3e} = seat0 {acc[0]/Wt:.3e} + seat1 {acc[1]/Wt:.3e}; '
          f'seat1 against pre-update seat 0 {acc[2]/Wt:.3e}; ledger/W {s.ledger()/Wt:.3e}', flush=True)
