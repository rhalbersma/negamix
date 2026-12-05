# SPDX-License-Identifier: BSL-1.0
"""E0: PDCFR+ through the RL search path at full depth (cold, C++ retained kernel) vs the existing numba
full-tree PDCFR+, exploitability in native units (NashConv/2, tree payoff units). Solver reference, not RL."""
import json, sys
import numpy as np
sys.path.insert(0, '../../../training')
from cfr_optimizer import SCHEDULES, advance, state_from
from four_quadrant_cfr import exploit
from pvb_rl_search import PublicGame, Search
from test_pvb_rl import Uniform
rows = []
for name in ('pennies', 'rps', 'perturbed', 'kuhn', 'lp3'):
    g = PublicGame(name)
    for k in (1, 8, 32, 128, 512):
        s = Search(g, 0, None)
        res = s.run(Uniform(g), np.ones((2, g.T)), k, warm=False, kernel='native', check=True)
        last, avg = g.uniform(), g.uniform()
        for gi in res.sigma:
            last[gi], avg[gi] = res.sigma[gi], res.average[gi]
        st = state_from(g.uniform(), 0.)
        advance(st, g.tree, SCHEDULES['pdcfr+'], 0, k)
        ok = all(r['policy'] and r['regret'] and r['average'] for r in s.check_log)
        rows.append(dict(category='solver-reference', game=name, k=k, expl_last=exploit(last, g.tree),
                         expl_avg=exploit(avg, g.tree), expl_last_fulltree_numba=exploit(st[0], g.tree),
                         max_abs_diff_policy=float(np.abs(last - st[0]).max()), retained_parity=ok,
                         negative_regret_entries_final=int((s.state[1] < 0).sum())))
        print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open('e0_pdcfr.json', 'w'), indent=1)
