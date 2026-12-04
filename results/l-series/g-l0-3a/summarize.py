"""Summarize the G-L0/3a F9 runs. SPDX-License-Identifier: BSL-1.0."""
import json, glob, os
here = os.path.dirname(os.path.abspath(__file__))
out = {}
for path in sorted(glob.glob(os.path.join(here, 'f9_*.jsonl'))):
    rows = [json.loads(l) for l in open(path)]
    name = rows[0]['sampler']
    out[name] = dict(repeats=len(rows), T=rows[0]['T'], horizon=rows[0]['horizon'],
                     subgames_per_repeat=rows[0]['subgames'],
                     single_mean=sum(r['single_exploitability'] for r in rows) / len(rows),
                     mixture_final=rows[-1]['mixture_exploitability'],
                     mixture_eps1e6_final=rows[-1]['mixture_eps1e6_exploitability'],
                     mixture_curve={r['repeat'] + 1: r['mixture_exploitability'] for r in rows if (r['repeat'] + 1) in (1, 2, 4, 8, 16, 32)},
                     post_final_draws=sum(r['post_final_draws'] for r in rows),
                     total_subgame_draws=sum(r['subgames'] for r in rows),
                     seconds=sum(r['seconds'] for r in rows))
json.dump(out, open(os.path.join(here, 'f9_summary.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
