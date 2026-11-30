"""Summarize nested safety, paired experiments and work. BSL-1.0."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from generic_leduc_games import GAMES_ORDER
from run_negamix_nested import lines


MATERIAL=1e-6


def med(values):
    values=list(values)
    return median(values) if values else None


def train_win(row):
    if row['baseline_micro']-row['certified_micro']<=MATERIAL:
        return False
    for name in ('neural_training','tabular_training'):
        t=row.get(name)
        if (t is None or t['censored'] or t['additional_seconds']<=row['complete_seconds']
                or t['matched_micro']<=row['certified_micro']+MATERIAL):
            return False
    return True


def outcome(row):
    return row['certified_micro']


def named(rows, method):
    return [r for r in rows if r['method']==method]


def fingerprint(r):
    return tuple(r[k] for k in ('game','optimizer','seed','stage','kind','step'))


def final_point(row):
    return row['phase']==dict(persistent=3,**{'persistent-reset':3},deepening=4).get(row['method'],1)


def paired(a,b):
    b_rows={fingerprint(r):r for r in b}
    return [(x,b_rows[fingerprint(x)]) for x in a if fingerprint(x) in b_rows]


def composition(rows, cache):
    results=[]
    exact=[r for r in rows if r['stage'].startswith('nash')]
    checked=[r for r in rows if 'br_after' in r]
    for g in GAMES_ORDER:
        q=[r for r in rows if r['game']==g
           and r['stage'] in ('early','intermediate','late','frozen-final')]
        nested=named(q,'nested-balanced')
        root=named(q,'root-local')
        reference=named(q,'pr30-root')
        final=[r for r in nested if r['stage']=='frozen-final' and r['kind']=='average']
        shared=paired(nested,reference)
        against_ours=paired(nested,root)
        results.append(dict(
            game=g,cases=len(nested),improved=sum(r['baseline_micro']-outcome(r)>MATERIAL for r in nested),
            extra_vs_own_root=sum(outcome(a)+MATERIAL<outcome(b) for a,b in against_ours),
            better_than_pr30=sum(outcome(a)+MATERIAL<outcome(b) for a,b in shared),
            matched_pr30=len(shared),
            pr30_dominance=sum(outcome(a)+MATERIAL<outcome(b) and
                               a['complete_seconds']<=b['complete_seconds'] for a,b in shared),
            training_wins=sum(train_win(r) for r in nested),
            final_training_wins=sum(train_win(r) for r in final),
            final_improved=sum(r['baseline_micro']-outcome(r)>MATERIAL for r in final),
            final_baseline_median=med(r['baseline_micro'] for r in final),
            final_value_median=med(outcome(r) for r in final),
            final_ms=med(1000*r['complete_seconds'] for r in final),
            final_pr30_ms=med(1000*b['complete_seconds'] for a,b in shared if a in final),
            final_bytes=med(r['persistent_bytes'] for r in final)))
    maps=[]
    for g in ('kuhn','leduc'):
        q=[r for r in cache if r['game']==g]
        maps.append(dict(game=g,probes=len(q),
                         reuse_us=med(r['reuse_and_contract_seconds']*1e6 for r in q),
                         rebuild_us=med(r['rebuild_and_contract_seconds']*1e6 for r in q),
                         coefficient_median=med(r['coef_nnz'] for r in q)))
    return dict(results=results,nash_cases=len(exact),nash_worst=max(map(outcome,exact)),
                assessed_configurations=len(checked),overall_rows=len(rows),
                worst_seat_raise=[max(r['br_after'][s]-r['br_before'][s] for r in checked)
                                  for s in (0,1)],
                largest_ledger=max(sum(r['rounding_budget']) for r in checked),cache=maps)


def refinements(rows,scouts,trajectory):
    final=[r for r in rows if r['stage']=='frozen-final' and r['kind']=='average' and final_point(r)]
    examples=[]
    for g in GAMES_ORDER:
        q=[r for r in final if r['game']==g]
        persist=named(q,'persistent')
        reset=named(q,'persistent-reset')
        independent=[r for r in named(q,'independent-restart') if r['budget']==16]
        deeper=named(q,'deepening')
        direct=named(q,'direct-full')
        scout_a=named(q,'scout-balanced')
        selective=named(q,'selective')
        a=paired(persist,reset)
        b=paired(persist,independent)
        d=paired(deeper,direct)
        e=paired(selective,scout_a)
        examples.append(dict(game=g,
            persistence_pairs=len(a),persist_better=sum(outcome(x)+MATERIAL<outcome(y) for x,y in a),
            reset_better=sum(outcome(y)+MATERIAL<outcome(x) for x,y in a),
            persist_vs_independent_better=sum(outcome(x)+MATERIAL<outcome(y) for x,y in b),
            independent_better=sum(outcome(y)+MATERIAL<outcome(x) for x,y in b),
            persist_final_ms=med(r['complete_seconds']*1000 for r in persist),
            reset_final_ms=med(r['complete_seconds']*1000 for r in reset),
            independent_final_ms=med(r['complete_seconds']*1000 for r in independent),
            deeper_better=sum(outcome(x)+MATERIAL<outcome(y) for x,y in d),
            deeper_dominates=sum(outcome(x)+MATERIAL<=outcome(y) and
                                x['complete_seconds']<y['complete_seconds'] for x,y in d),
            deeper_ms=med(r['complete_seconds']*1000 for r in deeper),
            direct_full_ms=med(r['complete_seconds']*1000 for r in direct),
            selective_quality_better=sum(outcome(x)+MATERIAL<outcome(y) for x,y in e),
            selective_quality_worse=sum(outcome(y)+MATERIAL<outcome(x) for x,y in e),
            selective_faster=sum(x['complete_seconds']<y['complete_seconds'] for x,y in e),
            selective_dominates=sum(outcome(x)<=outcome(y)+MATERIAL and
                                    x['complete_seconds']<y['complete_seconds'] for x,y in e),
            selective_passes_saved=sum(y['prefix_passes']-x['prefix_passes'] for x,y in e),
            selective_researches=sum(r['researches'] for r in selective),
            selected_ms=med(1000*r['complete_seconds'] for r in selective),
            scout_balanced_ms=med(1000*r['complete_seconds'] for r in scout_a)))
    probes=[]
    for floor in (1e-5,1e-4,1e-3):
        q=[(r,k) for r in scouts for k in r['scouts'] if k['threshold']==floor]
        probes.append(dict(floor=floor,cases=len(q),accept=sum(k['decision']=='accept' for r,k in q),
                           reject=sum(k['decision']=='reject' for r,k in q),
                           unknown=sum(k['decision']=='unknown' for r,k in q),
                           false_accept=sum(not r['safe'] and k['decision']=='accept' for r,k in q),
                           false_reject=sum(r['safe'] and k['decision']=='reject' for r,k in q),
                           median_us=med(k['seconds']*1e6 for r,k in q),
                           exact_endpoint_us=med(r['exact_seconds']*1e6 for r,k in q)))
    hands=[]
    for game in ('kuhn','leduc'):
        for reuse in (False,True):
            q=[r for r in trajectory if (r['game'],r['reuse'])==(game,reuse)]
            decisions=[d for r in q for d in r['decisions']]
            hits=sum(d['cache_hits'] for d in decisions)
            misses=sum(d['cache_misses'] for d in decisions)
            hands.append(dict(game=game,reuse=reuse,hands=len(q),decisions=len(decisions),
                              median_decision_ms=med(d['seconds']*1000 for d in decisions),
                              median_hand_ms=med(r['seconds']*1000 for r in q),
                              hit_rate=hits/(hits+misses),invalidations=sum(d['invalidations'] for d in decisions)))
    available=[r for r in scouts if r['lp']['value'] is not None
               and sum(r['caps'])-r['lp']['value']>3e-13]
    cone=[r for r in scouts if 'any_reach_cone' in r]
    return dict(rows=len(rows),games=examples,scout=probes,hands=hands,
                lp_feasible_improvement=len(available),
                lp_improvement_and_ray_moved=sum(r['accepted_step']>0 for r in available),
                cone_tests=len(cone),cone_passes=sum(r['any_reach_cone'] for r in cone),
                persistent_resumed_sites=sum(r['resumed'] for r in named(rows,'persistent')),
                persistent_reset_sites=sum(r['optimizer_resets'] for r in named(rows,'persistent')),
                max_br_raise=[max(r['br_after'][i]-r['br_before'][i] for r in rows) for i in (0,1)])


def plots(rows,folder,suite):
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    styles=({'nested-balanced':('#176b64','o'),'pr30-root':('#313c70','x'),
             'root-local':('#936438','^')} if suite=='composition' else
            {'deepening':('#176b64','o'),'direct-full':('#313c70','x'),
             'persistent':('#936438','^'),'persistent-reset':('#8b4857','s'),
             'selective':('#426b8a','d')})
    for ax,game in zip(axes,('kuhn','leduc')):
        q=[r for r in rows if r['game']==game and r['stage']=='frozen-final'
           and r['kind']=='average' and final_point(r)]
        for label,(color,marker) in styles.items():
            r=named(q,label)
            ax.scatter([x['complete_seconds']*1000 for x in r],
                       [max(1e-9,outcome(x)) for x in r],
                       color=color,marker=marker,label=label.replace('-',' '),s=30,alpha=.72)
        ax.axhline(med(x['baseline_micro'] for x in q),color='#777',ls=':',label='Median zero lookahead')
        ax.set(title=game.title(), yscale='log',xscale='log',xlabel='Complete policy time (ms)',
               ylabel='Exploitability (µBB/hand)')
        ax.grid(alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.savefig(folder/f'{suite}-quality-compute.png',dpi=151)
    plt.close(fig)


def anytime_plot(rows, folder):
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    styles={'persistent':('#176b64','o'),'persistent-reset':('#8b4857','s'),
            'independent-restart':('#313c70','x'),'deepening':('#926103','^')}
    for graph,game in zip(axes,('kuhn','leduc')):
        group=[r for r in rows if r['game']==game and r['stage']=='frozen-final'
               and r['kind']=='average']
        for name,(color,marker) in styles.items():
            selected=named(group,name)
            stage='budget' if name=='independent-restart' else 'phase'
            stages=sorted({r[stage] for r in selected})
            segments=[[r for r in selected if r[stage]==n] for n in stages]
            graph.plot([med(1000*r['complete_seconds'] for r in x) for x in segments],
                       [max(1e-9,med(outcome(r) for r in x)) for x in segments],
                       color=color,marker=marker,label=name.replace('-',' '))
        graph.axhline(med(r['baseline_micro'] for r in group),ls=':',color='#777',
                      label='Zero lookahead')
        graph.set(xscale='log',yscale='log',title=game.title(),
                  xlabel='Cumulative complete policy time (ms)',ylabel='Median exploitability (µBB/hand)')
        graph.grid(alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.savefig(folder/'refinement-anytime.png',dpi=151)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite',choices=('composition','refinement'),required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--scouts',type=Path)
    parser.add_argument('--trajectory',type=Path)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    rows=[r for p in sorted(a.runs.glob('*-summary.jsonl.gz')) for r in lines(p)]
    out=(composition(rows,lines(a.cache)) if a.suite=='composition' else
         refinements(rows,lines(a.scouts),lines(a.trajectory)))
    (a.output/f'{a.suite}-report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    plots(rows,a.output,a.suite)
    if a.suite=='refinement':
        anytime_plot(rows,a.output)


if __name__=='__main__':
    main()
