"""Matched offline cost, search slices, and adversarial budget figures. BSL-1.0."""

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


GATES=(1e-2,1e-3,1e-4,1e-5,1e-6)


def read(path):
    with gzip.open(path,'rt') as f:
        return list(map(json.loads,f))


def write(path,rows):
    rows=list(rows)
    if not rows:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def key(row):
    return tuple(row[k] for k in ('regime','game','seed','method','B_train'))


def measurements(runs,out):
    summary=[]
    matched=[]
    for group,rows in runs:
        first=rows[0]
        common=dict(zip(('regime','game','seed','method','B_train'),key(first)))
        good=[r for r in rows if r['search_gain']>1e-9]
        for threshold in GATES:
            for field in ('E_after','current'):
                cross=next((r for r in rows if r[field]<=threshold),None)
                bad=[i for i,r in enumerate(rows) if r[field]>threshold]
                start=bad[-1]+1 if bad else 0
                end=rows[start] if start+3<=len(rows) else None
                summary.append(dict(**common,run=group,readout=field,target=threshold,
                     first_seconds=cross['seconds'] if cross else None,
                     sustained_seconds=end['seconds'] if end else None,
                     sustained_generation=end['generation'] if end else None,
                     sustained_tree_passes=end['work']['full_passes'] if end else None,
                     final_exploit=rows[-1][field],final_seconds=rows[-1]['seconds'],
                     positive_teacher_count=len(good),
                     median_retention=float(np.median([r['retention'] for r in good])) if good else None,
                     max_raw_teacher=max(r['raw_teacher'] for r in rows)))
        for cap in (.1,.2,.25,.5,1.,2.,4.,8.):
            valid=[r for r in rows if r['seconds']<=cap]
            if not valid or rows[-1]['seconds']<cap:
                continue
            r=valid[-1]
            matched.append(dict(**common,run=group,cap_seconds=cap,seconds=r['seconds'],
                 E_after=r['E_after'],current=r['current'],generation=r['generation'],
                 strategy_rounds=r['work']['strategic_rounds'],teacher_rounds=r['work']['teacher_rounds'],
                 tree_passes=r['work']['full_passes'],critic_calls=r['work']['critics'],
                 analytic_solves=r['work']['projections'],training_BR_calls=r['work']['calls_br'],
                 fitting_seconds=r['work']['fitting'],verification_seconds=r['work']['guard'],
                 evaluation_seconds=r['work']['evaluation_seconds'],rss=r['peak_rss_bytes']))
    write(out/'time-to-target.csv',summary)
    write(out/'matched-training-cost.csv',matched)


def trajectory(runs,out):
    fig,ax=plt.subplots(2,2,figsize=(11,7.6),layout='constrained')
    styles={'A':'#343b79','D':'#147a6c','B':'#c35f0c','B-raw':'#b63751',
            'C-exact':'#813c99','C-neural':'#ad609f','E':'#646464'}
    for idx,seed in enumerate((0,42)):
        for group,rows in runs:
            f=rows[0]
            m=f['method']
            b=f['B_train']
            if f['game']!='leduc' or f['regime']!='residual' or f['seed']!=seed:
                continue
            if group=='extended':
                if m not in ('A','D'):
                    continue
                axis=ax[1,idx]
            else:
                axis=ax[0,idx]
            sampled=rows[::max(1,len(rows)//300)]
            axis.plot([r['seconds'] for r in sampled],[max(1e-13,r['E_after'])*1e6 for r in sampled],
                      color=styles[m],alpha=1. if m=='A' else .45+min(b,16)/32,
                      label=f'{m} {b}' if b in (0,8,16) else None)
        for i in (0,1):
            axis=ax[i,idx]
            axis.axhline(1.,color='black',linestyle=':',linewidth=.7)
            axis.set(xscale='log',yscale='log',xlabel='Charged training time (s)',
                     ylabel='Exported average exploitability (µBB/hand)',
                     title=f'Seed {seed} · '+('long control' if i else 'budget sweep'))
            axis.legend(fontsize=7,ncol=2)
            axis.grid(alpha=.22)
    fig.savefig(out/'training-cost.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for axis,seed in zip(ax,(0,42)):
        for group,rows in runs:
            f=rows[0]
            if group!='runs' or f['game']!='leduc' or f['regime']!='residual' or f['seed']!=seed:
                continue
            if (f['method'],f['B_train']) not in (('A',0),('D',16),('B',16),('E',8),('B-raw',8)):
                continue
            sampled=rows[::max(1,len(rows)//160)]
            m=f['method']
            g=[r['generation'] for r in sampled]
            name=f'{m} {f["B_train"]}'
            axis.plot(g,[r['search_gain']*1e6 for r in sampled],color=styles[m],label=name)
            axis.plot(g,[r['retained_gain']*1e6 for r in sampled],color=styles[m],linestyle=':',alpha=.7)
        axis.set(xlabel='Generation',ylabel='Gain (µBB/hand)',title=f'Seed {seed}',yscale='symlog')
        axis.grid(alpha=.22)
        axis.legend(fontsize=7)
    fig.savefig(out/'teacher-and-retained-gain.png',dpi=150)
    plt.close(fig)


def eval_chart(data,out):
    data=[r for r in data if r['game']=='leduc' and r['regime']=='residual']
    final=[r for r in data if '-t2.pt' in r['training']]
    series=defaultdict(list)
    for r in final:
        series[r['seed'],r['method'],r['B_train']].append(r)
    grid=sorted({r['B_eval'] for r in final})
    fig,ax=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    for j,s in enumerate((0,42)):
        arms=sorted({(m,b) for seed,m,b in series if seed==s})
        volume=[]
        for m,b in arms:
            seq=sorted(series[s,m,b],key=lambda q:q['B_eval'])
            v=[q['deployed']['exploit']*1e6 for q in seq]
            volume.append(v)
            ax[0,j].plot(grid,v,label=f'{m}:{b}',
                         linewidth=1.4 if (m,b) in (('A',0),('D',16)) else .7)
        ax[0,j].set(xscale='symlog',yscale='log',xlabel='Evaluation rounds',
                    ylabel='Deployed exploitability (µBB/hand)',title=f'Seed {s}')
        plot=ax[1,j].imshow(np.log10(np.maximum(volume,1e-6)),aspect='auto',cmap='viridis')
        ax[1,j].set_xticks(range(len(grid)),grid,rotation=35)
        ax[1,j].set_yticks(range(len(arms)),[f'{m}:{b}' for m,b in arms],fontsize=6)
        ax[1,j].set(xlabel='Independent evaluation rounds',ylabel='Training arm and budget')
        fig.colorbar(plot,ax=ax[1,j],label='log10 exploitability in µBB')
    fig.savefig(out/'evaluation-budget-matrix.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for axis,s in zip(ax,(0,42)):
        selected=defaultdict(list)
        for r in data:
            if r['seed']==s and r['method']=='D' and r['B_train']==16:
                selected[r['train_seconds']].append(r)
        ts=sorted(selected)
        if len(ts)>=2:
            arr=[]
            for t in ts:
                arr.append([max(r['deployed']['exploit']*1e6,1e-6) for r in
                            sorted(selected[t],key=lambda q:q['B_eval'])])
            if len({len(a) for a in arr})==1:
                contour=axis.contourf(np.log2(np.asarray(grid)+1),ts,np.log10(arr),levels=12)
                fig.colorbar(contour,ax=axis,label='log10 exploitability (µBB)')
        axis.set(xlabel='log2(1 + independent evaluation rounds)',ylabel='Training seconds',
                 title=f'D, B_train=16 · seed {s}')
    fig.savefig(out/'iso-exploitability.png',dpi=150)
    plt.close(fig)
    write(out/'evaluation-deterioration.csv',[
          dict(seed=s,method=m,B_train=b,maximum=max(r['raw_deterioration'] for r in series[s,m,b]),
               p95=float(np.quantile([r['raw_deterioration'] for r in series[s,m,b]],.95)))
          for s,m,b in series])


def adversary(data,out):
    d=[x for x in data if x['kind']=='surface' and x['opponent_model']=='adaptive']
    groups=defaultdict(list)
    for r in d:
        groups[r['seed'],r['training'],r['seat'],r['B_N']].append(r)
    equal=[]
    for (s,m,seat,n),rows in sorted(groups.items()):
        valid=[x for x in rows if x['offense']['seconds']<=x['defense']['seconds']]
        if valid:
            r=valid[-1]
            equal.append(dict(seed=s,training=m,seat=seat,B_N=n,B_I=r['B_I'],
                              payoff=r['nash_value'],gap=r['response_gap'],
                              defense_seconds=r['defense']['seconds'],offense_seconds=r['offense']['seconds']))
    write(out/'equal-computation.csv',equal)
    fig,ax=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for axis,(seed,seat) in zip(ax.flat,[(s,t) for s in (0,42) for t in (0,1)]):
        a=[r for r in d if r['seed']==seed and r['seat']==seat and r['training']=='D-16']
        n=sorted({r['B_N'] for r in a})
        i=sorted({r['B_I'] for r in a})
        z=np.full((len(i),len(n)),np.nan)
        for r in a:
            z[i.index(r['B_I']),n.index(r['B_N'])]=r['nash_value']
        tile=axis.imshow(z,origin='lower',aspect='auto',cmap='coolwarm')
        axis.set_xticks(range(len(n)),n)
        axis.set_yticks(range(len(i)),i)
        axis.set(title=f'Seed {seed} · Ivey seat {seat}',xlabel='Nash refinement rounds',ylabel='Ivey refinement rounds')
        fig.colorbar(tile,ax=axis,label='Nash seat payoff (BB/hand)')
    fig.savefig(out/'ivey-surfaces.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for axis,seed in zip(axes,(0,42)):
        for m in sorted(set(r['training'] for r in equal)):
            for s in (0,1):
                a=[r for r in equal if r['training']==m and r['seed']==seed and r['seat']==s]
                axis.plot([r['defense_seconds'] for r in a],[r['payoff'] for r in a],'.-',
                         label=f'{m}, Ivey seat {s}')
        axis.set(xscale='log',xlabel='Matched wall time ceiling (s)',ylabel='Nash seat payoff (BB/hand)',
                 title=f'Seed {seed}')
        axis.legend(fontsize=6)
    fig.savefig(out/'equal-computation.png',dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    data=[(tag,read(f)) for tag in ('runs','extended') for f in
          sorted((args.input/tag).glob('*.jsonl.gz'))]
    measurements(data,args.output)
    trajectory(data,args.output)
    ev=[r for f in sorted((args.input/'eval').glob('*.jsonl.gz')) for r in read(f)]
    if ev:
        eval_chart(ev,args.output)
    iv=args.input/'ivey'/'adversarial.jsonl.gz'
    if iv.exists():
        adversary(read(iv),args.output)


if __name__=='__main__':
    main()
