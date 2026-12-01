"""Summarize root-sensitive pilot costs and results. BSL-1.0."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_negamix_nested import lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    rows=lines(a.raw)
    cases=sorted(set((r['game'],r['start']) for r in rows))
    fig,axs=plt.subplots(len(cases),2,figsize=(12,3.8*len(cases)),squeeze=False)
    summary=[]
    for axs_row,(game,start) in zip(axs,cases):
        sample=[r for r in rows if (r['game'],r['start'])==(game,start)]
        for method in sorted({r['method'] for r in sample} - {'direct'}):
            selected=[r for r in sample if r['method']==method]
            axs_row[0].plot([1e3*r['seconds'] for r in selected],
                            [max(r['root_loss'],1e-6) for r in selected],'o-',label=method)
            axs_row[1].plot([1e3*r['seconds'] for r in selected],
                            [max(r['continuation'],1e-6) for r in selected],'o-',label=method)
            target=next((r for r in selected if r['root_loss']<1.),None)
            summary.append(dict(game=game,start=start,method=method,
                                first_sub_micro=target,final=selected[-1]))
        for ax,kind in zip(axs_row,('Pinned root loss','Continuation uncertainty')):
            ax.set(xscale='log',yscale='log',xlabel='Charged application time (ms)',
                   ylabel='Micro-units',title=f'{game}, {start} · {kind}')
            ax.grid(alpha=.22)
    axs[0,0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.output/'root-sensitive-comparison.png',dpi=166)
    fig,ax=plt.subplots(1,2,figsize=(12,4.7))
    sample=[r for r in rows if r['game']=='leduc' and r['start']=='seed42' and r['effort']]
    for method in sorted({r['method'] for r in sample}):
        rr=[r for r in sample if r['method']==method]
        loss=[max(1e-6,r['root_loss']) for r in rr]
        if method=='root-dual-bundle':
            ax[0].plot([r['pinned_lps'] for r in rr],loss,'x--',label='bundle — pinned LP calls')
        else:
            ax[0].plot([max(1,r['critic_sweeps']) for r in rr],loss,'o-',label=method)
        ax[1].plot([r['memory_arrays']/1024 for r in rr],loss,'o-',label=method)
    for axis,x in zip(ax,('Count of reported solver work (see legend)',
                          'Retained array bytes (KiB)')):
        axis.set(xscale='log',yscale='log',xlabel=x,ylabel='Pinned loss (µBB/hand)')
        axis.grid(alpha=.22)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.output/'root-sensitive-work-memory.png',dpi=166)
    (a.output/'summary.json').write_text(json.dumps(dict(records=len(rows),cases=summary),
                                                       indent=2)+'\n')


if __name__=='__main__':
    main()
