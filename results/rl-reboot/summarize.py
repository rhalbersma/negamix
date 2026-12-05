# SPDX-License-Identifier: BSL-1.0
"""Summarize pvb_rl_loop runs: initial / min-over-evals (first crossing info) / final exploitabilities and work."""
import json, sys
from pathlib import Path
TH = (0.1, 0.01, 0.001)
rows = []
for d in sorted(Path(sys.argv[1]).iterdir()):
    f = d / 'log.jsonl'
    if not f.exists():
        continue
    L = [json.loads(x) for x in f.open()]
    ev = [r for r in L if 'expl_zero_ply' in r]
    last = L[-1]
    first = {}
    for t in TH:
        hit = [r['gen'] for r in ev if r['expl_zero_ply'] <= t]
        first[t] = hit[0] if hit else None
    tail = ev[-3:]
    rows.append((d.name, L[0]['category'], ev[0]['expl_zero_ply'], ev[-1]['expl_zero_ply'],
                 max(r['expl_zero_ply'] for r in tail), ev[-1]['expl_search_current'], ev[-1]['expl_search_average'],
                 first[0.1], first[0.01], last['games'], last.get('frac_frontier_neural', 0),
                 last.get('records_neural_dependent', 0), last.get('root_records', 0) + last.get('internal_records', 0),
                 last['wall']))
print('| run | cat | zp gen0 | zp final | zp max last3 evals | search cur | search avg | 1st gen<=0.1 | 1st gen<=0.01 | games | frontier-neural frac (last gen) | neural-dep recs / recs (last gen) | wall s |')
print('|' + '---|' * 13)
for r in rows:
    print(f'| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.4f} | {r[5]:.4f} | {r[6]:.4f} | {r[7]} | {r[8]} | {r[9]} | {r[10]:.2f} | {r[11]}/{r[12]} | {r[13]:.0f} |')
