"""Tables, time-matched comparisons, and adversarial payoff plots. BSL-1.0."""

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


GATE=1e-6


def read(folder):
    for path in sorted(folder.glob('*.jsonl.gz')):
        with gzip.open(path,'rt') as stream:
            for line in stream:
                yield json.loads(line)


def csv_write(path, rows):
    rows=list(rows)
    if not rows:
        return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run_table(data):
    fixtures={}
    series=defaultdict(list)
    for r in data:
        if r['game']!='leduc':
            continue
        key=(r['seed'],r['case'])
        if r['kind']=='fixture':
            fixtures[key]=r
        if r['kind']=='search':
            series[(*key,r['method'])].append(r)

    for (seed,case,method),rows in series.items():
        fit=fixtures[seed,case]
        base=fit['quality']['exploit']
        uniform=series[(seed,case,'uniform-pdcfr+')]
        target=next((x for x in rows if x['deployed']['exploit']<=GATE),None)
        reference=next((x for x in uniform if x['deployed']['exploit']<=GATE),None)
        alternatives=[]
        for other in ('uniform-cfr+','uniform-pdcfr+','prior-16-pdcfr+'):
            passing=next((x for x in series.get((seed,case,other),[])
                          if x['deployed']['exploit']<=GATE),None)
            if passing:
                alternatives.append((passing['work']['seconds'],other))
        strongest=min(alternatives) if alternatives else (None,None)
        last=rows[-1]
        chosen=target or last
        baseline_at_match=[x for x in uniform if x['work']['seconds']<=chosen['work']['seconds']]
        later=[x for x in rows if reference and x['work']['seconds']<=reference['work']['seconds']]
        known=set(fit['labels'].get('selected',[]))
        touch=next((x['budget'] for x in rows if known.intersection(x['trace'].get('rows',[]))),None)
        risks=[x['raw']['exploit']-base for x in rows if x['budget']]
        yield dict(seed=seed,case=case,family=fit['family'],method=method,initial=base,
                   changed=fit['labels'].get('changed'),gate_budget=target['budget'] if target else None,
                   seconds=chosen['work']['seconds'],end=last['deployed']['exploit'],
                   br=chosen['work']['br'],lp=chosen['work']['lp'],tree_passes=chosen['work']['tree_passes'],
                   verification=chosen['work']['verify'],construction=chosen['work']['propose'],
                   discovery=chosen['work']['discover'],first_defect_touch=touch,
                   max_raw_deterioration=max(risks,default=0.),
                   p95_raw_deterioration=float(np.quantile(risks,.95)) if risks else 0.,
                   speedup=(reference['work']['seconds']/target['work']['seconds']
                            if target and reference else None),
                   uniform_exploit_at_cost=(baseline_at_match[-1]['deployed']['exploit']
                                            if baseline_at_match else base),
                   actual_exploit_at_uniform_gate_cost=later[-1]['deployed']['exploit'] if later else None,
                   fastest_uniform=strongest[1],
                   speedup_vs_fastest_uniform=strongest[0]/target['work']['seconds']
                       if target and strongest[0] is not None else None,
                   before_profile_risk=fit['quality']['seats'][0]['witness_width'])


def operation_table(data):
    grouped=defaultdict(list)
    for r in data:
        if r['game']=='leduc' and r['kind']=='search':
            grouped[r['seed'],r['case'],r['method']].append(r)
    for (seed,case,method),rows in grouped.items():
        tail=rows[-1]['deployed']['exploit']
        for before,after in zip(rows,rows[1:]):
            p=before['deployed']['exploit']
            q=after['deployed']['exploit']
            yield dict(seed=seed,case=case,method=method,budget=after['budget'],
                       available_risk=after['trace'].get('decision_risk'),
                       selected_rows=' '.join(map(str,after['trace'].get('rows',[]))),
                       risk_label=p,raw_gain=p-after['raw']['exploit'],deployed_gain=p-q,
                       observed_later_gain=q-tail,elapsed_increment=after['work']['seconds']-before['work']['seconds'],
                       certification_seconds=after['work']['verify']-before['work']['verify'],
                       exploration=after['trace'].get('operation')=='seeded exploration')


def figure(data, output):
    colors={'uniform-cfr+':'#333b79','uniform-pdcfr+':'#178579','blind-coordinate':'#b96217',
            'blind-lp':'#8c4aac','location-oracle':'#888888','learned-cfv':'#be3040'}
    groups=['local-0','descendant-0','distributed-0','natural-0']
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    d=defaultdict(list)
    for r in data:
        if (r['game']=='leduc' and r['case'] in groups and r['kind']=='search' and
                r['method'] in colors):
            d[r['case'],r['seed'],r['method']].append(r)
    for ax,case in zip(axes.flat,groups):
        for clazz,color in colors.items():
            for seed in (0,42):
                points=d.get((case,seed,clazz),[])
                if points:
                    ax.plot([a['work']['seconds']*1e3 for a in points],
                            [max(1e-15,a['deployed']['exploit'])*1e6 for a in points],
                            label=clazz if seed==0 else None,color=color,alpha=1. if seed==0 else .44)
        ax.axhline(1.,color='black',linestyle=':',linewidth=.7)
        ax.set(xscale='log',yscale='log',title=case,xlabel='Charged application time (ms)',
               ylabel='Deployed exploitability (µBB/hand)')
        ax.grid(alpha=.22,which='both')
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/'repair-scaling.png',dpi=150)
    plt.close(fig)


def payoff(rows,output):
    selected=[r for r in rows if r['kind']=='adversarial' and r['offense']=='adapted' and
              r['case']=='natural-0' and r['defense'] in ('none','blind-lp')]
    if not selected:
        return
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    last=None
    for ax,(seed,seat) in zip(axes.flat,[(s,t) for s in (0,42) for t in (0,1)]):
        group=[r for r in selected if r['seed']==seed and r['seat']==seat]
        a=sorted({r['nash_budget'] for r in group})
        b=sorted({r['ivey_budget'] for r in group})
        table=np.full((len(b),len(a)),np.nan)
        for r in group:
            table[b.index(r['ivey_budget']),a.index(r['nash_budget'])]=r['gap']*1e6
        last=ax.imshow(table,origin='lower',aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(a)),a)
        ax.set_yticks(range(len(b)),b)
        ax.set(title=f'Seed {seed} · Ivey seat {seat}',xlabel='Nash-player repair budget',
               ylabel='Ivey refinement budget')
        if last is not None:
            fig.colorbar(last,ax=ax,label='Gap to exact BR (µBB/hand)')
    fig.savefig(output/'ivey-response-gap.png',dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('ivey',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    data=list(read(args.raw))
    iv=list(read(args.ivey))
    csv_write(args.output/'matched-compute.csv',run_table(data))
    csv_write(args.output/'operation-outcomes.csv',operation_table(data))
    csv_write(args.output/'ivey-payoffs.csv',(
        {k:r.get(k) for k in ('seed','case','seat','defense','nash_budget','offense','ivey_budget',
                               'ivey_value','nnue_value','exact_response','gap','search_seconds','search_tree_passes')}
        for r in iv if r['kind']=='adversarial'))
    figure(data,args.output)
    payoff(iv,args.output)


if __name__=='__main__':
    main()
