# SPDX-License-Identifier: BSL-1.0
"""Value calibration (pre-fit, fresh data, last 10 generations) and leaf/full-depth fractions per run."""
import json, sys
from pathlib import Path
print('| run | V-vs-search Huber | V-vs-return Huber | frac neural frontier | full-depth searches/gen |')
print('|---|---|---|---|---|')
for d in sorted(Path(sys.argv[1]).iterdir()):
    f = d / 'log.jsonl'
    if not f.exists():
        continue
    L = [json.loads(x) for x in f.open()][-10:]
    m = lambda k: sum(r.get(k, 0) for r in L) / len(L)
    print(f"| {d.name} | {m('calib_V_vs_search_huber'):.4f} | {m('calib_V_vs_return_huber'):.4f} | "
          f"{m('frac_frontier_neural'):.2f} | {m('search_full_depth'):.1f} |")
