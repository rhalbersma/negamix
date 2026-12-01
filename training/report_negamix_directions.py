"""Summarize opportunity capture and timed directional ablations. BSL-1.0."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from run_negamix_nested import lines


def summarize(rows):
    selected=[r for r in rows if r['opportunity'] is not None and r['opportunity']>3e-13]
    total=sum(r['opportunity'] for r in selected)
    report=dict(cases=len(rows),opportunities=len(selected),
                baseline_accepted=sum(r['pr32_step']>0 for r in selected),
                binding_misses=sum(r['blocked'] and r['pr32_step']==0 for r in selected),
                ray_median_seconds=median(r['ray_seconds'] for r in selected),
                oracle_seconds=median(r['oracle_seconds'] for r in selected),variants=[])
    for i,first in enumerate(selected[0]['variants']):
        q=[r['variants'][i] for r in selected]
        report['variants'].append(dict(method=first['method'],width=first['width'],
            stabilized=first['stabilized'],captures=sum(r['gain']>3e-13 for r in q),
            median_fraction=median(r['fraction'] for r in q),pooled_fraction=sum(r['gain'] for r in q)/total,
            median_seconds=median(r['seconds'] for r in q),median_responses=median(r['responses'] for r in q),
            median_lp_calls=median(r['lp_calls'] for r in q),
            solver_statuses=dict(Counter(j for r in q for j in r['solver_statuses']))))
    return report


def plot(report,path):
    x=report['variants']
    labels=['Ray', 'Projected', 'LP 4', 'LP 8', 'LP 12', 'Bounded 4','Bounded 8','Bounded 12']
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    color=['#6c757d']+['#7794af']*4+['#297e71']*3
    ax[0].bar(labels,[report['baseline_accepted']]+[r['captures'] for r in x],color=color)
    ax[0].axhline(report['opportunities'],color='#555',ls=':',label='Unrestricted LP opportunities')
    ax[0].legend(frameon=False)
    ax[0].set_ylabel('Opportunities captured')
    ax[1].bar(labels,[report['ray_median_seconds']*1000]+[r['median_seconds']*1000 for r in x],color=color)
    ax[1].set_ylabel('Median elapsed time (ms)')
    ax[1].set_yscale('log')
    for axis in ax:
        axis.tick_params(axis='x',rotation=28)
    fig.savefig(path,dpi=150)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    data=summarize(lines(a.input))
    (a.output/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    plot(data,a.output/'capture-and-cost.png')
