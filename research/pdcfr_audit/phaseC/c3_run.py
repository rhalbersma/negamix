# SPDX-License-Identifier: BSL-1.0
"""C3 benchmark: python3 c3_run.py GAME T OUT.json   (run from training/ with PYTHONPATH=$PWD)"""
import sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, c3_engine as E
from four_quadrant_cfr import materialized
VARIANTS = ['cfr+', 'dcfr+', 'pdcfr+', 'H', 'M', 'B', 'DB']
def run(gname, T):
    game = materialized(gname)
    cps = sorted(set(int(x) for x in np.unique(np.round(np.logspace(0, np.log10(T), 30)))))
    ref = {}; out = {}
    for v in VARIANTS:
        o = E.Optimizer(game, v); t0 = time.time(); curve = []; div = 0.; min_acct = np.inf
        for t in range(1, T + 1):
            o.step()
            if v in ('B', 'DB'):
                acct = o.acct + ((o.m[0] + o.m[1]) if v == 'DB' else 0.)
                min_acct = min(min_acct, acct)
                assert acct >= -1e-9 * (1 + abs(o.acct)), (v, t, acct)
            if t in cps:
                curve.append((t, o.work, o.nashconv()))
                if v == 'pdcfr+': ref[t] = o.p.copy()
                elif v in ('H', 'M', 'B', 'DB'): div = max(div, float(np.abs(o.p - ref[t]).max()))
        out[v] = dict(curve=curve, seconds=round(time.time() - t0, 1), stats=o.stats,
                      max_policy_divergence_vs_pdcfr=div if v in ('H', 'M', 'B', 'DB') else None,
                      min_normalised_account=(None if v not in ('B', 'DB') else float(min_acct)),
                      extra_memory_bytes=o.memory_extra(), final_NC=curve[-1][2], final_work=curve[-1][1])
        print(gname, v, f"NC={curve[-1][2]:.3e} work={curve[-1][1]} stats={o.stats} div={out[v]['max_policy_divergence_vs_pdcfr']}", flush=True)
    return out
if __name__ == '__main__':
    g, T = sys.argv[1], int(sys.argv[2])
    json.dump(run(g, T), open(sys.argv[3], 'w'), default=float)
