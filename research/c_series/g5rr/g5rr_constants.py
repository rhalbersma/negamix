# SPDX-License-Identifier: BSL-1.0
"""Constants of the a-priori S1 bound (docs/g5r-consolidation.md, Theorem S1-W):
NC(x_bar, y_bar) <= 12 sqrt(5) * sum_p sum_{I in trunk_p} Delta_I sqrt(n_I) / sqrt(T), with Delta_I = max |cf action value|
bounded by u_max * (max counterfactual reach mass of I). Also checks the weight condition w_{t+1} d_t >= w_t."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from ld4_game import LD4
from c5_pred_prune import disc
from g5_selective_schedules import design

ok = all((t + 1) ** 5 * disc(t) >= t ** 5 for t in range(1, 10 ** 6))
print(f'w_(t+1) d_t >= w_t for t = 1..1e6: {ok}; d_0 = {disc(0)}')
for name, gm, T in (('KP13', Kuhn(13), 300), ('LP3', Leduc(), 200), ('LD4', LD4(), 160)):
    G = efg(gm); S, _, _ = design(name, G); umax = max(abs(u) for cp, s0, s1, u, pub in G.terms)
    # |cf action value| <= u_max * (chance x rival reach mass of I) <= u_max, so Delta_I = u_max
    tot = sum(umax * np.sqrt(len(G.iset[p][i]['seqs'])) for p in (0, 1) for i in S[p])
    C = 12 * np.sqrt(5) * tot
    print(f'{name}: u_max {umax}, trunk infosets {len(S[0])}/{len(S[1])}, sum Delta sqrt(n) {tot:.1f};'
          f' a-priori NC bound at T = {T}: {C / np.sqrt(T):.1f} (constant C = {C:.1f})')
