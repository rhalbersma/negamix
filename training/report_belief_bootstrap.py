"""Log-log convergence and independent checkpoint replay. BSL-1.0."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_train import load, metrics, model


def files(roots, extension):
    return [p for root in roots for p in sorted(root.rglob('*'+extension)) if p.is_file()]


def key(row):
    return tuple(row.get(k) for k in ('phase','game','variant','width','method','seed',
                                      'weighted','auxiliary','static_context','init_bias',
                                      'projection','tied_regret','mmd_params'))


def gauge(x):
    return max(1e-12,float(x))


def load_rows(roots):
    results=[]
    for f in files(roots,'.jsonl'):
        for line in f.read_text().splitlines():
            try:
                r=json.loads(line)
            except json.JSONDecodeError:
                continue  # a concurrent run may be publishing a final line
            if 'elapsed' in r and 'phase' in r:
                results.append(r)
    return results


def series(rows,out):
    curves=defaultdict(list)
    for r in rows:
        k=key(r)
        # JSON arrays (the explicit MMD parameter control) do not hash.
        k=(*k[:-1],tuple(k[-1]) if k[-1] is not None else None)
        curves[k].append(r)
    dims=(('iteration','Strategic iterations'),('traversals','Exact traversal passes'),
          ('optimizer_steps','Neural optimizer steps'),('elapsed','Training seconds'))
    fig,axes=plt.subplots(5,4,figsize=(17,16))
    colors={'cfr+':'tab:red','dcfr':'tab:blue','mmd':'tab:green'}
    for idx,game in enumerate(GAMES_ORDER):
        q=[c for c in curves.values() if c[0]['game']==game and
           not c[0].get('projection') and not c[0].get('static_context') and
           not c[0].get('init_bias') and not c[0].get('tied_regret')]
        for c in q:
            row=c[0]
            ref=row['phase']=='tabular'
            if not ref and (row['phase']!='selfplay' or row['variant']!='D'):
                continue
            c=[r for r in c if r['stage'] in ('selfplay','tabular') and r['iteration']>0]
            if not c:
                continue
            color=colors[row['method']]
            for ax,(field,label) in zip(axes[idx],dims):
                domain=[r[field] for r in c]
                if not any(x>0 for x in domain):
                    continue
                ax.plot(domain,[gauge(r['average_exploit']) for r in c],
                        ':' if ref else '-',color=color,alpha=.72 if row['seed']==0 else .44,
                        label=row['method']+(' tabular' if ref else ' average'))
                if not ref:
                    ax.plot(domain,[gauge(r['exploit']) for r in c],'--',color=color,alpha=.35)
                ax.set_xlabel(label)
        for ax,_ in zip(axes[idx],dims):
            ax.axhline(1e-6,color='black',linestyle=':',linewidth=.6)
            ax.set(xscale='log',yscale='log',ylabel=game+' exploitability')
            ax.grid(alpha=.22)
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,0].legend(dict(zip(labels,handles)).values(),dict(zip(labels,handles)).keys(),
                     fontsize=6)
    fig.tight_layout()
    fig.savefig(out/'selfplay-convergence.png',dpi=155)

    fig,axes=plt.subplots(1,2,figsize=(13,4.7))
    for variant,color in zip('ABCD',('tab:red','tab:blue','tab:orange','tab:green')):
        for c in curves.values():
            r=c[0]
            if r['game']!='leduc' or r['variant']!=variant or r['width']!=64 or r['seed']!=0:
                continue
            if r.get('weighted') or not r.get('auxiliary') or r.get('static_context') or r.get('tied_regret'):
                continue
            if r['phase']=='supervised':
                use=[r for r in c if r['stage'] in ('adam','lbfgs')]
                axes[0].plot([r['optimizer_steps'] for r in use],
                             [gauge(r['exploit']) for r in use],color=color,label=variant)
                factor=next((x for x in c if x['stage']=='factorization'),None)
                if factor:
                    axes[0].scatter(factor['optimizer_steps'],gauge(factor['exploit']),
                                    marker='x',color=color)
            if r['phase']=='selfplay' and r['method']=='cfr+':
                use=[r for r in c if r['stage']=='selfplay' and r['iteration']<=384]
                axes[1].plot([r['iteration'] for r in use],[gauge(r['exploit']) for r in use],
                             color=color,label=variant)
    for ax,title,x in zip(axes,('Leduc supervised, × denotes constructive fit',
                                'Leduc self-play, identical CFR+ budget'),
                          ('Gradient optimizer steps','Strategic iterations')):
        ax.set(xscale='log',yscale='log',title=title,xlabel=x,ylabel='Exploitability (BB/hand)')
        ax.axhline(1e-6,color='black',linestyle=':')
        ax.legend(title='Belief variant')
        ax.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(out/'belief-ablations.png',dpi=165)

    compact=[]
    for k,c in curves.items():
        end=c[-1].copy()
        # Use a gradient-only row when distinguishing representation from fit.
        grad=next((r for r in c if r['stage']=='trained-export'),None)
        if grad:
            end['gradient_final']=grad['exploit']
            end['gradient_best']=grad['best']
            end['gradient_passed']=grad['status']=='passed'
        end['checkpoints']=len(c)
        hits=[r for r in c if min(r['exploit'],r.get('average_exploit',np.inf))<=1e-6]
        end['first_meeting_gate']=dict(stage=hits[0]['stage'],iteration=hits[0]['iteration']
                                       ) if hits else None
        for limit in (1e-2,1e-3,1e-4,1e-5,1e-6):
            reached=[r for r in c if min(r['exploit'],r.get('average_exploit',np.inf))<=limit]
            end[f'first_at_{limit:g}']=reached[0]['iteration'] if reached else None
        logged=[r for r in c if r['stage']=='selfplay' and r['iteration']>=16]
        if len(logged)>1:
            end['late_slope']=float(np.log(gauge(logged[-1]['average_exploit'])/
                                           gauge(logged[0]['average_exploit']))/
                                    np.log(logged[-1]['iteration']/logged[0]['iteration']))
            end['median_projection_tv']=median(r['projection_tv'] for r in logged)
        compact.append(end)
    return compact


def verify(roots):
    games={}
    result=[]
    for path in files(roots,'.pt.gz'):
        checkpoint=load(path)
        cfg,state=checkpoint['cfg'],checkpoint['stats']
        name=cfg['game']
        if name not in games:
            games[name]=Benchmark(name)
        g=games[name]
        memory=cfg['phase']=='selfplay'
        net=model(g,cfg,memory)
        net.load_state_dict(checkpoint['net'],strict=True)
        measured=metrics(g,net)[0]
        if not memory and 'final' in state:
            assert abs(measured['exploit']-state['final'])<2e-10
        result.append(dict(file=path.name,**cfg,recorded=state['iteration'],
                           optimizer_present=checkpoint['optimizer'] is not None,
                           current=measured['exploit'],
                           average=metrics(g,net,True)[0]['exploit'] if memory else None,
                           belief_tv=measured.get('belief_tv'),best=state['best']))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(exist_ok=True,parents=True)
    rows=load_rows(a.inputs)
    summary=series(rows,a.output)
    verified=verify(a.inputs) if a.verify else []
    (a.output/'summary.json').write_text(json.dumps(
        dict(records=len(rows),runs=summary,verified=verified),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
