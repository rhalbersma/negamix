"""Plots and compact summaries for the root structure milestones. BSL-1.0."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_negamix_nested import lines


GAMES=('pennies','rps','perturbed','kuhn','leduc')
COLORS={'cfr+':'tab:red','dcfr':'tab:blue','mmd':'tab:green'}


def geometry(rows, dest):
    fig, panels = plt.subplots(2, 3, figsize=(13, 8))
    alignment = {}
    counts = Counter()
    for name, ax in zip(GAMES, panels.flat):
        grid = [r for r in rows if r['game']==name and r['section']=='slice']
        xy=np.array([r['xy'] for r in grid])
        v=np.array([r['loss'] for r in grid])
        if xy.shape[1]==1:
            ax.plot(xy[:,0], v/1000., color='black')
        else:
            c=ax.tricontourf(*xy.T, v/1000., levels=20, cmap='viridis')
            fig.colorbar(c,ax=ax,label='Pinned loss (milli-units)')
        for method,color in COLORS.items():
            curve=[r for r in rows if r['section']=='trajectory' and r['game']==name
                   and r['method']==method and r['kind']=='current']
            xs=np.array([r['xy'] for r in curve])
            yy=[r['root_loss']/1000 for r in curve] if xs.shape[1]==1 else xs[:,1]
            ax.plot(xs[:,0],yy,'o-',markersize=3,color=color,label=method)
            aligned=[r for r in curve if r['alignment'] is not None]
            alignment[f'{name}/{method}']=dict(
                deltas=len(aligned), positive=sum(r['predicted']>1e-10 for r in aligned),
                improvement=sum(r['observed']>1e-10 for r in aligned),
                false_positive=sum(r['predicted']>1e-10 and r['observed']<-1e-10
                                   for r in aligned),
                max_projection_error=max(r['projection_error'] for r in curve))
        ax.set_title(name)
        ax.set_xlabel('Root probability coordinate 1')
        ax.set_ylabel('Pinned loss (milli-units)' if xy.shape[1]==1 else 'Root coordinate 2')
    panels.flat[-1].axis('off')
    panels.flat[0].legend()
    fig.tight_layout()
    fig.savefig(dest/'security-landscapes.png',dpi=165)

    fig, axes=plt.subplots(1,2,figsize=(12,4.2))
    names=('game_value','root_loss','continuation')
    for method in COLORS:
        curve=[r for r in rows if r['section']=='trajectory' and r['game']=='leduc'
               and r['method']==method and r['kind']=='average' and r['updates']]
        for j,k in enumerate(names):
            axes[0].plot([r['critic_sweeps'] for r in curve],
                         [max(1e-7,r[k]) for r in curve],
                         color=COLORS[method],linestyle=('-', '--', ':')[j],
                         label=f'{method} {k.replace("_"," ")}')
    case=[r for r in rows if r['section']=='pr41' and r['game']=='leduc'
          and r['stage']=='frozen-final' and r['optimizer']=='cfr+' and r['kind']=='current'
          and r['method'] in ('direct','adaptive')]
    for k in names:
        axes[1].plot([r['budget'] or .5 for r in case],[max(1e-7,r[k]) for r in case],
                     'o-',label=k.replace('_',' '))
    for ax, title, xlabel in zip(axes,('Matched critic sweeps','Archived Leduc PR #41'),
                                 ('Seat critic sweeps','Budgeted iterations')):
        ax.set(xscale='log',yscale='log',title=title,xlabel=xlabel,ylabel='µBB/hand')
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(dest/'convergence-components.png',dpi=165)
    counts.update(r['section'] for r in rows)
    return dict(records=dict(counts), alignment=alignment,
                example=[r for r in case if r['budget'] in (0,1024,16384)])


def dynamics(rows,dest):
    faces={r['game']:r for r in rows if r['section']=='face'}
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for name in ('perturbed','kuhn','leduc-reached-face','product-slow'):
        d=faces[name]
        for ax,scope in zip(axes[0],('','stable_')):
            ax.plot([x['t']+1 for x in d['powers']],
                    [max(x['global_norm' if not scope else 'stable_norm'],1e-9)
                     for x in d['powers']],'-',label=name)
            ax.plot([x['t']+1 for x in d['powers']],
                    [max(x['projected_norm' if not scope else 'stable_projected'],1e-9)
                     for x in d['powers']],'--',color=ax.lines[-1].get_color())
    for name in ('kuhn','leduc-reached-face','product-slow','product-coupled'):
        q=[r for r in rows if r['section']=='perturbation' and r['game']==name
           and r['direction']=='tail-only' and r['amplitude']==.03]
        axes[1,0].plot([r['t']+1 for r in q],[max(r['pinned_micro'],1e-6) for r in q],
                       'o-',label=name)
    for r in [r for r in rows if r['section']=='quotient-schur']:
        axes[1,1].plot([x['budget'] for x in r['trials']],
                       [max(x['schur_error'],1e-12) for x in r['trials']],
                       'o-',label=f'coupling ratio {r["ratio"]}')
    for ax,label in zip(axes.flat,('All modes, global vs root dashed',
                                  'Stable invariant subspace',
                                  'Pinned loss from tail-only perturbation (µ-units)',
                                  'Schur operator error vs GMRES budget')):
        ax.set(xscale='log',yscale='log',title=label)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dest/'root-observability.png',dpi=165)
    return dict(records=len(rows),faces=faces,
                controls=[r for r in rows if r['section'] in (
                    'joint','quotient-schur','independent-tail','fixed-magnet-qre','analytic')])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=('geometry','dynamics'),required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[r for path in sorted(args.raw.glob('*.jsonl.gz')) for r in lines(path)]
    report=geometry if args.experiment=='geometry' else dynamics
    summary=report(rows,args.output)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
