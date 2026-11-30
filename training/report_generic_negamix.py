"""Summarize measured lift-off and produce two research plots. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from generic_leduc_games import GAMES_ORDER


MATERIAL = 1e-5


def read_lines(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(x) for x in stream]


def gain(row):
    return row['baseline_micro']-row['deployed_micro']


def measured_win(row, amortized=False):
    if gain(row)<=MATERIAL:
        return False
    cost_key='online_seconds' if amortized else 'one_shot_seconds'
    suffix='_amortized_training' if amortized else '_training'
    for method in ('neural','tabular'):
        match=row[method+suffix]
        if (match is None or match['censored']
                or match['additional_seconds']<=row[cost_key]
                or match['matched_micro']<=row['deployed_micro']+MATERIAL):
            return False
    return True


def short(row):
    result={name:row[name] for name in ('game','optimizer','seed','stage','kind','depth','budget',
                                        'method','warm','baseline_micro','deployed_micro','lp_micro',
                                        'fraction_of_oracle','online_seconds','one_shot_seconds',
                                        'neural_training','tabular_training','certification_seconds',
                                        'expanded_strategic_histories','prefix_seat_traversals')}
    result['gain_micro']=gain(row)
    result['measured_one_shot_win']=measured_win(row)
    result['measured_amortized_win']=measured_win(row,True)
    result['gain_micro_per_ms']=gain(row)/max(row['one_shot_seconds']*1000.,1e-12)
    work=row['expanded_strategic_histories']*row['prefix_seat_traversals']
    result['gain_per_strategic_backup']=gain(row)/work if work else None
    match=row['neural_training']
    if match is not None and not match['censored']:
        result['incremental_compute_ratio']=match['additional_seconds']/row['one_shot_seconds']
        marginal=row['online_seconds']-row['neural_seconds']
        result['repeated_use_break_even_hands']=max(0.,match['additional_seconds']-row['setup_seconds'])/marginal
    return result


def compare(rows,pilots,line):
    summary=dict(game=[],best_final=[],fixed_configs=[],compression=[],line={},nash={})
    exact=[r for r in rows if r['stage'].startswith('nash')]
    summary['nash']=dict(configurations=len(exact),
                         unsafe_raw=sum(r['candidate_micro']>MATERIAL for r in exact),
                         raw_max=max(r['candidate_micro'] for r in exact),
                         certified_max=max(r['deployed_micro'] for r in exact))
    summary['max_seat_br_raise']=[max(b-a for r in rows for a,b in
                                        [(r['br_before'][seat],r['br_after'][seat])])
                                 for seat in (0,1)]
    for game in GAMES_ORDER:
        q=[r for r in rows if r['game']==game and r['neural_seconds']>0.]
        wins=[r for r in q if measured_win(r)]
        late=[r for r in q if r['stage']=='frozen-final' and r['kind']=='average']
        summary['game'].append(dict(game=game,configurations=len(q),
                                    improved=sum(gain(r)>MATERIAL for r in q),measured_wins=len(wins),
                                    measured_amortized_wins=sum(measured_win(r,True) for r in q),
                                    final_average_configurations=len(late),
                                    final_average_wins=sum(measured_win(r) for r in late),
                                    final_average_amortized_wins=sum(measured_win(r,True) for r in late),
                                    final_average_improved=sum(gain(r)>MATERIAL for r in late),
                                    censored_matches=sum(r['neural_training']['censored'] for r in q)))
        for key in ('cfr+','dcfr'):
            for seed in (0,42,43):
                pool=[r for r in late if (r['optimizer'],r['seed'])==(key,seed)]
                summary['best_final'].append(short(min(pool,key=lambda r:r['deployed_micro'])))
        keys={tuple(r[k] for k in ('stage','kind','optimizer','depth','budget','warm','method')) for r in q}
        for key in sorted(keys):
            fitted=[r for r in q if tuple(r[k] for k in ('stage','kind','optimizer','depth',
                                                         'budget','warm','method'))==key]
            if len(fitted)!=3:
                continue
            if (not all(measured_win(r) for r in fitted)
                    and not (game=='leduc' and key[0]=='frozen-final' and key[1]=='average'
                             and key[-1]=='coordinated' and key[4] in (4,16))):
                continue
            summary['fixed_configs'].append(dict(game=game,config=key,
                                                  all_three_wins=all(measured_win(r) for r in fitted),
                                                  rows=[short(r) for r in fitted]))
    for floor in (1e-4,1e-3,1e-2):
        check=[b for row in pilots for b in row['bound_checks'] if b['floor']==floor]
        summary['compression'].append(dict(floor=floor,cases=len(check),
                                         accepted=sum(r['accepted'] for r in check),
                                         false_rejects=sum(r['independently_safe'] and not r['accepted'] for r in check),
                                         false_accepts=sum(not r['independently_safe'] and r['accepted'] for r in check),
                                         average_error=sum(r['error'] for r in check)/len(check),
                                         max_error=max(r['error'] for r in check)))
    if line:
        active=[r for r in line if r['values'][0]['support_calls']>3 or r['values'][1]['support_calls']>3]
        summary['line']=dict(cases=len(line),nontrivial=len(active),
                             calls_before=sum(r['values'][0]['support_calls'] for r in active),
                             calls_after=sum(r['values'][1]['support_calls'] for r in active),
                             median_seconds_before=median(r['values'][0]['seconds'] for r in active),
                             median_seconds_after=median(r['values'][1]['seconds'] for r in active))
    return summary


def plots(rows, output):
    import matplotlib.pyplot as plt

    names=('Matching Pennies','RPS','Perturbed RPS','Kuhn','Standard Leduc')
    fig,axes=plt.subplots(2,3,figsize=(11,6.6),layout='constrained')
    styles={1:('#366995','o'),2:('#217a6a','s'),3:('#9e7421','o'),
            4:('#925c29','^'),8:('#834978','^')}
    for ax,game,label in zip(axes.flat,GAMES_ORDER,names):
        q=[r for r in rows if r['game']==game and r['stage']=='frozen-final'
           and r['kind']=='average' and r['neural_seconds']>0.]
        for m,marker in (('symmetric','o'),('coordinated','x')):
            z=[r for r in q if r['method']==m]
            ax.scatter([r['one_shot_seconds']*1000 for r in z],
                       [max(1e-8,r['deployed_micro']) for r in z],s=15,marker=marker,
                       color='#366995' if m=='symmetric' else '#925c29',alpha=.5,label=m.title())
        if q:
            ax.axhline(median(r['baseline_micro'] for r in q),ls=':',lw=1,
                       color='#333333',label='Median zero lookahead')
        ax.set(xscale='log',yscale='log',title=label,xlabel='Complete one-shot cost (ms)',
               ylabel='Exploitability (µBB/hand)' if game in ('kuhn','leduc') else 'Exploitability (µ units)')
        ax.grid(alpha=.22)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc='center',frameon=False)
    fig.savefig(output/'frozen-average-compute.png',dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,name in zip(axes,('kuhn','leduc')):
        for d,(color,marker) in styles.items():
            b={}
            for r in rows:
                if (r['game']==name and r['stage']=='frozen-final' and r['kind']=='average'
                        and r['method']=='symmetric' and r['warm'] and r['depth']==d):
                    b.setdefault(r['budget'],[]).append(r)
            if b:
                x=sorted(b)
                y=[median(r['deployed_micro'] for r in b[k]) for k in x]
                ax.plot(x,y,color=color,marker=marker,label=f'Depth {d}')
        ax.set(xscale='log',yscale='log',title=name.title(),xlabel='Local CFR iterations',
               ylabel='Median exploitability (µBB/hand)')
        ax.grid(alpha=.22)
        ax.legend(frameon=False)
    fig.savefig(output/'iterations-and-depth.png',dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,required=True)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--line-probe',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[r for game in GAMES_ORDER for r in read_lines(args.primary/f'{game}-search.jsonl.gz')]
    pilots=[r for file in sorted(args.pilot.glob('*search.jsonl.gz')) for r in read_lines(file)]
    line=read_lines(args.line_probe)
    summary=compare(rows,pilots,line)
    summary['primary_configurations']=len(rows)
    summary['pilot_configurations']=len(pilots)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plots(rows,args.output)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('best_final','fixed_configs')},indent=2))


if __name__=='__main__':
    main()
