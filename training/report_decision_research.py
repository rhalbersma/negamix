"""Publish measured operator, residual and allocation results. BSL-1.0."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_negamix_nested import lines


def operators(rows,path):
    memory=[r for r in rows if r.get('section')=='memory']
    rows=[r for r in rows if 'raw' in r]
    stats=defaultdict(Counter)
    paired=defaultdict(list)
    for r in rows:
        k=(r['game'],r['seed'],r['kind'])
        paired[k].append(r)
        s=stats[r['method']]
        s['records']+=1
        s['raw_higher']+=r['raw']['root_loss']>r['initial_loss']+1e-8
        s['deployed_lower']+=r['deployed']['root_loss']<r['initial_loss']-1e-8
        s['deployed_higher']+=r['deployed']['root_loss']>r['initial_loss']+1e-8
        s['prevented_raw_blunder']+=r['raw_blunder'] and not r['deployed_blunder']
    matched=defaultdict(Counter)
    for group in paired.values():
        reference=[r for r in group if r['method']=='cfr+']
        for r in group:
            if not r.get('strict'):
                continue
            earlier=[p for p in reference if p['seconds']<=r['seconds']]
            if not earlier or r['seconds']>max(p['seconds'] for p in reference):
                matched[r['method']]['censored']+=1
                continue
            y=max(earlier,key=lambda p:p['seconds'])['deployed']['root_loss']
            diff=r['deployed']['root_loss']-y
            matched[r['method']]['wins' if diff < -1e-8 else 'losses' if diff>1e-8 else 'ties']+=1
    fig,ax=plt.subplots(1,2,figsize=(12,4.6))
    for panel,k in zip(ax,(('rare-1',42,'rare-severe'),('leduc',0,'current'))):
        subset=paired[k]
        for tag in ('witness','witness-bundle','cfv','local','cfr+','pr41','lp-bundle'):
            q=[r for r in subset if r['method']==tag]
            if q:
                line,=panel.plot([1e3*r['seconds'] for r in q],
                         [max(1e-12,r['deployed']['root_loss']) for r in q],
                         'o-',label=tag,markersize=3)
                if tag in ('witness-bundle','cfv'):
                    panel.plot([1e3*r['seconds'] for r in q],
                               [max(1e-12,r['raw']['root_loss']) for r in q],
                               '--',color=line.get_color(),alpha=.5)
        panel.axhline(subset[0]['initial_loss'],color='black',linestyle=':',label='blueprint')
        panel.set(xscale='log',yscale='log',title=k[0],xlabel='Charged application time (ms)',
                  ylabel='Pinned loss (payoff units)')
        panel.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path/'continuation-proposals.png',dpi=166)
    targets=[]
    for key, group in paired.items():
        initial=group[0]['initial_loss']
        for method in sorted({r['method'] for r in group}):
            run=[r for r in group if r['method']==method]
            target=next((r for r in run if r['target']),None)
            targets.append(dict(case=key,method=method,initial=initial,
                                time_to_target=target['seconds'] if target else None,
                                right_censored=target is None,last_time=run[-1]['seconds'],
                                final=run[-1]['deployed']['root_loss']))
    return dict(records=len(rows),starts=len(paired),counts=stats,matched_cfr=matched,
                memory=memory,time_to_target=targets,
                example=[r for r in paired['rare-1',42,'rare-severe'] if r['effort'] in (0,1)])


def residual(rows,path):
    trans=[r for r in rows if r.get('section')=='transient']
    rows=[r for r in rows if 'method' in r]
    counts=defaultdict(Counter)
    for r in rows:
        s=counts[r['method']]
        s['records']+=1
        s['raw_improves']+=r['root_loss']<r['starting_loss']-1e-8
        s['raw_worsens']+=r['root_loss']>r['starting_loss']+1e-8
        s['accepted']+=r['accepted']
        s['residual_down_root_worse']+=r.get('residual_after',1.)<r.get('residual_before',0.) and (
            r['root_loss']>r['starting_loss']+1e-8)
    fig,ax=plt.subplots(1,3,figsize=(15,4.5))
    for method in counts:
        q=[r for r in rows if r['game']=='leduc' and r['start']=='root-support-defect'
           and r['method']==method]
        if q:
            ax[0].plot([r['seconds']*1e3 for r in q],[max(r['root_loss'],1e-10) for r in q],
                       'o-',label=method)
            ax[1].plot([r['critic_sweeps'] for r in q],[max(r['root_loss'],1e-10) for r in q],
                       'o-',label=method)
    for game in sorted({r['game'] for r in trans}):
        rr=[r for r in trans if r['game']==game]
        line,=ax[2].plot([r['t']+1 for r in rr],[r['amplification'] for r in rr],
                        'o-',label=game)
        ax[2].plot([r['t']+1 for r in rr],[max(1e-8,r['root_amplification']) for r in rr],
                   '--',color=line.get_color())
    for i,axis in enumerate(ax):
        axis.set(xscale='log',yscale='log',xlabel=('Charged ms','Seat critic sweeps',
                   'Update power + 1')[i],ylabel='Pinned loss' if i<2 else 'Induced norm')
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path/'residual-response.png',dpi=165)
    return dict(records=len(rows),counts=counts,transient=trans,
                leduc=[r for r in rows if r['game']=='leduc' and r['start']=='root-support-defect'])


def economics(rows,path):
    targets=[r for r in rows if r['section']=='target']
    held=[r for r in targets if r.get('held_out')]
    sections={
        'all':held,'seed43':[r for r in held if r['seed']==43],
        'leduc':[r for r in held if r['game']=='leduc'],
        'larger':[r for r in held if r['game'] in ('leduc-r4','leduc-r5')],
        'rare':[r for r in held if r['game']=='rare-2']}
    stats={}
    for name,q in sections.items():
        actual=np.array([r['measured_targets'] for r in q])
        forecast=np.array([r['forecast_targets'] for r in q])
        constant=np.array([r['constant_targets'] for r in q])
        unguarded=np.array([r['unguarded_targets'] for r in q])
        abar={}
        for tag,pred in (('guarded',forecast),('ridge',unguarded),('constant',constant)):
            abar[tag]=dict(raw_gain_mae=float(np.mean(abs(actual[:,0]-pred[:,0]))),
                           verified_gain_mae=float(np.mean(abs(actual[:,1]-pred[:,1]))),
                           log_seconds_mae=float(np.mean(abs(actual[:,2]-pred[:,2]))),
                           target_brier=float(np.mean((actual[:,3]-np.clip(pred[:,3],0,1))**2)),
                           blunder_brier=float(np.mean((actual[:,4]-np.clip(pred[:,4],0,1))**2)),
                           correction_mae=float(np.mean(abs(actual[:,5:]-pred[:,5:]))))
        stats[name]=dict(rows=len(q),**abar)
    alloc=[r for r in rows if r['section']=='allocation']
    matched={}
    for r in alloc:
        k=(r['game'],r['seed'],r['kind'],r['budget'],r['price'])
        matched.setdefault(k,{})[r['method']]=r
    result=Counter()
    for pair in matched.values():
        e,u=pair['economic'],pair['uniform']
        result['wins' if e['loss']<u['loss']-1e-8 else 'losses'
               if e['loss']>u['loss']+1e-8 else 'ties']+=1
        result['economic_nonzero_gain']+=e['loss']<e['initial']-1e-8
        result['economic_returned_incumbent']+=e['returned_incumbent']
        result['economic_over_time_from_setup']+=e['seconds']>e['budget']
    live=defaultdict(dict)
    for r in rows:
        if r['section']=='live':
            live[(r['game'],r['seed'],r['kind'])][r['method']]=r
    actual_live=Counter()
    for pair in live.values():
        e,u=pair['economic'],pair['uniform']
        actual_live['wins' if e['loss']<u['loss']-1e-8 else 'losses'
                    if e['loss']>u['loss']+1e-8 else 'ties']+=1
        for tag,r in pair.items():
            actual_live[tag+'_misses']+=r['missed_deadline']
            actual_live[tag+'_accepted']+=r['accepted']
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    ax[0].scatter([r['seconds']*1e3 for r in held],[r['pred_seconds']*1e3 for r in held],
                  s=14,alpha=.5)
    ax[0].set(xscale='log',yscale='log',xlabel='Recorded operation ms',ylabel='Forecast operation ms')
    ax[1].scatter([r['raw_gain'] for r in held],[r['pred_raw'] for r in held],s=14,alpha=.5)
    ax[1].set(xlabel='Recorded signed raw gain',ylabel='Forecast signed raw gain')
    fig.tight_layout()
    fig.savefig(path/'held-out-targets.png',dpi=165)
    return dict(records=len(rows),explored=len(targets),held_out=len(held),stats=stats,
                relative=result,live_results=actual_live,certified=sum(r['certified'] for r in targets),
                controls=[r for r in rows if r['section'] in ('interaction','negamax')])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=('operators','residual','economics'),required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary=globals()[args.experiment](lines(args.raw),args.output)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
