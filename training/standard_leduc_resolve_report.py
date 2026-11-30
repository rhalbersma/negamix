"""Report and plot certified Leduc resolving. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', type=Path, required=True)
parser.add_argument('--bounds', type=Path, required=True)
args = parser.parse_args()
root = args.results
with gzip.open(root / 'sweep.json.gz', 'rt') as stream:
    d = json.load(stream)
bound = json.loads(args.bounds.read_text())
with gzip.open(root/'cutoff-bounds.json.gz','wt') as f:
    json.dump(bound,f,separators=(',',':'),allow_nan=False)
summary=dict(individual_replacements=len(d['exact_audit']['individual']),
             individual_accepted=sum(r['status']=='accepted' for r in d['exact_audit']['individual']),
             recursive_configurations=len(d['rows']),
             nash_worst_micro_bb=max(r['exploit_micro_bb'] for r in d['rows'] if r['checkpoint']=='nash'),
             max_global_br_rise_chips=max(y-x for r in d['rows'] for values in r['opponent_br_after_each_seat_chips']
                                         for x,y in zip(r['opponent_br_before_chips'],values)),
             results=[],bounds=[])
for b in d['baseline']:
    q=[r for r in d['rows'] if (r['checkpoint'],r['readout'])==(b['checkpoint'],b['readout'])]
    finite=[r for r in q if r['budget'] is not None]
    summary['results'].append(dict(**b,
        best_finite=min(finite,key=lambda r:r['exploit_micro_bb']),
        best_lp=min((r for r in q if r['budget'] is None),key=lambda r:r['exploit_micro_bb']),
        finite_accepted=sum(r['accepted'] for r in finite),
        finite_rejected=sum(r['rejected'] for r in finite),
        solver_failures=sum(r['solver_failures'] for r in q)))
for k in sorted({(x['checkpoint'],x['candidate']) for x in bound}):
    q=[x for x in bound if (x['checkpoint'],x['candidate'])==k]
    summary['bounds'].append(dict(checkpoint=k[0],candidate=k[1],cases=len(q),
        exact_accepted=sum(r['exact_safe'] for r in q),
        suffix_free_accepted=sum(r['prefix_safe'] for r in q),
        conservatively_rejected=sum(r['exact_safe'] and not r['prefix_safe'] for r in q),
        largest_slack_chips=max(r['max_slack_chips'] for r in q)))
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained',sharey=True)
colors={'cold':'#436b99','warm':'#008679','lp':'#bf692b'}
for ax,seed in zip(axes,(0,42,43)):
    name=f'seed-{seed}'
    runs=[r for r in d['rows'] if r['checkpoint']==name and r['readout']=='average']
    baseline=next(r for r in d['baseline'] if r['checkpoint']==name and r['readout']=='average')
    ax.axhline(1.,color='#aaaaaa',linestyle=':',lw=1,label='1 µBB/hand')
    ax.scatter([1000*baseline['blueprint_seconds']],[baseline['exploit_micro_bb']],
               marker='*',s=75,color='#252528',label='Zero lookahead')
    for init in ('cold','warm','lp'):
        pts=[r for r in runs if r['initialization']==init]
        ax.scatter([1000*r['complete_seconds'] for r in pts],[r['exploit_micro_bb'] for r in pts],
                   c=colors[init],s=22,alpha=.72,label={'cold':'CFR+ cold','warm':'CFR+ warm','lp':'Local LP'}[init])
    ax.set(title=f'Seed {seed}',xlabel='Complete policy construction (ms)',xscale='log',
           yscale='log',ylim=(.24,1.12))
    ax.grid(alpha=.22)
axes[0].set_ylabel('Exploitability (µBB/hand)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
fig.savefig(root/'safe-resolving.png',dpi=150)
