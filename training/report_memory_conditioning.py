"""Numerical conditioning plots and reproducible summary tables. BSL-1.0."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def write(path,rows):
    rows=list(rows)
    if not rows:
        return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def condition_table(rows):
    for r in rows:
        if r['kind']=='conditioning':
            yield dict(game=r['game'],seed=r['seed'],gate=r['gate'],clock=r['anchor_clock'],
                exploit=r['anchor_exploit'],background_to_update=r['background_to_update'],
                advantage_min=r['conditional']['minimum'],advantage_max=r['conditional']['max'],
                cf_increment_min=r['counterfactual']['minimum'],cf_increment_max=r['counterfactual']['max'],
                active_increment_q10=r['active_counterfactual']['q10'],
                rho_min=r['rho']['minimum'],rho_max=r['rho']['max'],
                regret_mass_min=r['positive_mass']['minimum'],regret_mass_max=r['positive_mass']['max'],
                average_mass_min=r['average_mass']['minimum'],average_mass_max=r['average_mass']['max'],
                accumulator_sat=r['saturation'][0],dense1_sat=r['saturation'][1],
                dense2_sat=r['saturation'][2],fit_design_rank=r['head_design_rank'],
                design_condition=r['head_design_condition'])


def endpoints(rows,which,groups):
    runs=defaultdict(list)
    for r in rows:
        if r['kind']==which:
            key=tuple(r[k] for k in groups)
            runs[key].append(r)
    for key,s in runs.items():
        yield dict(zip(groups,key)),s


def stationary(rows,directory):
    g=('game','seed','gate','optimizer','regret','average','loss','aux')
    summaries=[]
    for keys,seq in endpoints(rows,'stationary',g):
        last=seq[-1]
        grad=last.get('grad_cos_to_regret',{})
        summaries.append(dict(**keys,step=last['step'],seconds=last['seconds'],
             current=last['current'],average_exploit=last['average_exploit'],
             target_avg=last['average_target'],next_predictive=last['next_predictive'],next_tv=last['next_predictive_tv'],
             rm_tv=last['rm_tv'],low_mass_tv=last['small_mass_rm_tv'],average_tv=last['average_tv'],
             regret_rmse=last['regret_rmse'],avg_rmse=last['avg_rmse'],
             regret_ratio=last['regret_relative_step'],avg_ratio=last['average_relative_step'],
             support_added=last['spurious'],support_removed=last['missing'],
             cos_policy=grad.get('policy'),cos_average=grad.get('average'),
             cos_value=grad.get('value'),cos_cfv=grad.get('cfv'),cos_belief=grad.get('belief')))
    write(directory/'stationary-endpoints.csv',summaries)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    styles=['raw','global','row-max','mass','reach','root']
    for keys,seq in endpoints(rows,'stationary',g):
        if keys['game']!='leduc' or keys['gate']!=1e-6 or keys['optimizer']!='adam' or keys['loss']!='plain':
            continue
        i=styles.index(keys['regret'])
        for axis,(field,abscissa) in zip(ax.flat,[('rm_tv','step'),('average_tv','step'),
                                                ('next_predictive','seconds'),('average_exploit','seconds')]):
            sample=[r for r in seq if r[abscissa]>0]
            axis.plot([r[abscissa] for r in sample],[max(1e-13,r[field]) for r in sample],
                      '.',linestyle='-',label=keys['regret'] if keys['seed']==0 else None,
                      color=f'C{i}',alpha=1 if keys['seed']==0 else .45)
            axis.set(xlabel='Adam steps' if abscissa=='step' else 'Charged Adam seconds',
                     ylabel=field.replace('_',' '),xscale='log',yscale='log')
            axis.grid(alpha=.22)
    ax[0,0].legend(fontsize=8,loc='lower left')
    fig.suptitle('Leduc late frozen targets · plain Adam · two seeds')
    fig.savefig(directory/'stationary-fit.png',dpi=150)
    plt.close(fig)


def recurrence(rows,directory):
    groups=('game','seed','gate','regret','average','K','moments','loss','steps','adaptive')
    results=[]
    for key,s in endpoints(rows,'recurrent',groups):
        if len(s)<2:
            continue
        x=s[-1]
        results.append(dict(**key,batches=x['iteration'],updates=x['adam_updates'],passes=x['tree_passes'],
             current=x['current'],average_exploit=x['average_exploit'],reference=x['reference_avg'],
             observer=x['exact_average_of_projected_trajectory'],median_rm_tv=float(np.median([r['rm_tv'] for r in s])),
             median_regret_ratio=float(np.median([r['regret_relative_step'] for r in s])),
             median_average_ratio=float(np.median([r['average_relative_step'] for r in s])),
             accepted_inner=sum(r['criterion_met'] for r in s),
             adam_seconds=x['adam_seconds'],
             training_seconds=x['adam_seconds']+x['other_training_seconds'],
             state_bytes=x['raw_state_bytes'],peak_rss_bytes=x['peak_rss_bytes']))
    write(directory/'recurrent-batches.csv',results)
    carry=[]
    for k,s in endpoints(rows,'residual-adam',('game','seed','gate','regret','average','whiten')):
        x=s[-1]
        carry.append(dict(**k,batches=x['iteration'],seconds=x['seconds'],current=x['current'],
                          avg=x['average_exploit'],reference=x['reference_avg'],regret_ratio=x['regret_relative_step'],
                          avg_ratio=x['average_relative_step'],next_predictive=x['next_predictive'],
                          span_floor=x['span_relative_floor'].get('regret')))
    write(directory/'residual-adam.csv',carry)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for axis,(gate,seed) in zip(ax.flat,[(g,s) for g in (1e-3,1e-6) for s in (0,42)]):
        for key,seq in endpoints(rows,'recurrent',groups):
            if (key['game'],key['seed'],key['gate'],key['regret'],key['moments'],key['adaptive'])!=(
                    'leduc',seed,gate,'root','keep',False) or len(seq)<2:
                continue
            axis.plot([r['tree_passes'] for r in seq],[max(1e-13,r['average_exploit']) for r in seq],
                      label=f'Adam K={key["K"]}',linewidth=1.2)
            axis.plot([r['tree_passes'] for r in seq],[max(1e-13,r['reference_avg']) for r in seq],
                      ':',color=axis.lines[-1].get_color())
        axis.set(xscale='log',yscale='log',xlabel='Strategic tree passes',
                 ylabel='Decoded average exploitability (BB/hand)',title=f'Seed {seed} · {gate:g} anchor')
        axis.grid(alpha=.22)
        axis.legend(fontsize=7)
    fig.savefig(directory/'strategic-batching.png',dpi=150)
    plt.close(fig)
    write(directory/'state-reconstruction.csv',[
          {k:r.get(k) for k in ('game','seed','gate','state','updates','current','average_exploit',
                                'current_target','average_target','regret_relative_step','average_relative_step')}
          for r in rows if r['kind']=='resume-reconstruction'])


def ratio_diagnostics(rows,out):
    from scipy.stats import spearmanr

    fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    results=[]
    for axis,gate in zip(ax,(1e-3,1e-6)):
        for mode,point in [('recurrent','.'),('residual-adam','x')]:
            selected=[r for r in rows if r['game']=='leduc' and r['kind']==mode and r['gate']==gate]
            x=np.array([r['regret_relative_step'] for r in selected])
            y=np.array([r['next_predictive_tv'] for r in selected])
            if len(x)>1:
                v=spearmanr(x,y).statistic
                results.append(dict(gate=gate,method=mode,samples=len(x),
                                    rank_correlation=float(v) if np.isfinite(v) else None))
                axis.scatter(np.maximum(x,1e-12),np.maximum(y,1e-12),marker=point,
                             s=10,alpha=.25,label=mode)
        axis.set(xscale='log',yscale='log',xlabel='Regret projection error / update',
                 ylabel='Next predictive policy mean row TV',title=f'Leduc anchor {gate:g}')
        axis.axvline(.25,linewidth=.7,linestyle=':',color='black')
        axis.legend(fontsize=8)
        axis.grid(alpha=.22)
    fig.savefig(out/'residual-relative-error.png',dpi=150)
    plt.close(fig)
    write(out/'residual-correlations.csv',results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for p in sorted(args.input.glob('*.jsonl.gz')):
        with gzip.open(p,'rt') as f:
            rows.extend(map(json.loads,f))
    write(args.output/'checkpoint-conditioning.csv',condition_table(rows))
    stationary(rows,args.output)
    recurrence(rows,args.output)
    ratio_diagnostics(rows,args.output)


if __name__=='__main__':
    main()
