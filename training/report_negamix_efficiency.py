"""Report complete-policy, online and reconstruction measurements. BSL-1.0."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from generic_leduc_games import GAMES_ORDER
from run_negamix_nested import lines


MODES=('unchanged','directions','blocks','combined')


def win(row):
    if row['exploit_micro']>=row['baseline_micro']-1e-6:
        return False
    for name in ('neural_train','tabular_train'):
        v=row.get(name)
        if (v is None or v['censored'] or v['additional_seconds']<=row['complete_seconds']
                or v['matched_micro']<=row['exploit_micro']+1e-6):
            return False
    return True


def summary(policies,hands,blocks,topology):
    result=dict(rows=len(policies),nash_cases=sum(r['stage'].startswith('nash') for r in policies),
                largest_nash=max(r['exploit_micro'] for r in policies if r['stage'].startswith('nash')),
                largest_br_increase=[max(r['br_after'][s]-r['br_before'][s] for r in policies)
                                     for s in (0,1)],maps=[],pipeline=[],online=[],topology=topology)
    for game in ('kuhn','leduc'):
        for storage in ('csr','compact'):
            q=[r for r in blocks if (r['game'],r['storage'],r['changes'])==(game,storage,1)]
            result['maps'].append(dict(game=game,storage=storage,cases=len(q),
                coefficient_error=max(r['coefficient_max_error'] for r in q),
                cold_full_us=median(r['baseline_cold_seconds']*1e6 for r in q),
                cold_blocks_us=median(r['blocked_cold_seconds']*1e6 for r in q),
                full_rebuild_us=median(r['direct_rebuild_seconds']*1e6 for r in q),
                incremental_us=median(r['blocked_update_seconds']*1e6 for r in q),
                reweight_us=median(r['reweight_seconds']*1e6 for r in q),
                visited_ratio=sum(r['history_visits'] for r in q)/sum(r['full_history_visits'] for r in q),
                storage_ratio=median(r['cache_array_bytes']/r['original_matrix_bytes'] for r in q)))
    result['max_coefficient_error']=max(r['coefficient_max_error'] for r in blocks)
    for game in GAMES_ORDER:
        q=[r for r in policies if r['game']==game and r['stage']=='frozen-final' and r['kind']=='average']
        all_frozen=[r for r in policies if r['game']==game and 'neural_train' in r]
        for mode in MODES:
            first=[r for r in q if r['method']==mode and r['phase']==1]
            second=[r for r in q if r['method']==mode and r['phase']==2]
            m=[r for r in all_frozen if r['method']==mode]
            result['pipeline'].append(dict(game=game,method=mode,cases=len(first),
                baseline=median(r['baseline_micro'] for r in first),
                first_exploit=median(r['exploit_micro'] for r in first),
                second_exploit=median(r['exploit_micro'] for r in second),
                first_ms=median(r['complete_seconds']*1000 for r in first),
                warm_ms=median(r['update_seconds']*1000 for r in second),
                first_assembly_histories=median(r['assembled_histories'] for r in first),
                warm_assembly_histories=median(r['assembled_histories'] for r in second),
                first_map_ms=median(r['map_setup_seconds']*1000 for r in first),
                warm_map_ms=median(r['map_setup_seconds']*1000 for r in second),
                first_direction_ms=median(r['directional_seconds']*1000 for r in first),
                memory_bytes=median(r['memory_bytes'] for r in second),
                warm_hits=sum(r['cache_hits'] for r in second),
                warm_misses=sum(r['cache_misses'] for r in second),
                sampled_training_wins=sum(win(r) for r in m),
                censored_neural=sum(bool(r['neural_train'] and r['neural_train']['censored']) for r in m)))
    for game in ('kuhn','leduc'):
        for mode in MODES:
            q=[r for r in hands if r['game']==game and r['method']==mode]
            d=[a for r in q for a in r['decisions']]
            result['online'].append(dict(game=game,method=mode,hands=len(q),decisions=len(d),
                decision_ms=median(r['seconds']*1000 for r in d),
                hand_ms=median(r['seconds']*1000 for r in q),
                memory_bytes=median(r['persistent_bytes'] for r in q),
                hits=sum(r['cache_hits'] for r in d),misses=sum(r['cache_misses'] for r in d)))
    return result


def plot(result,output):
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    styles={'unchanged':'#6d777c','directions':'#38648a','blocks':'#497657','combined':'#a35c34'}
    for mode in MODES:
        r=next(q for q in result['pipeline'] if (q['game'],q['method'])==('leduc',mode))
        ax[0].scatter(r['first_ms'],r['first_exploit'],s=42,color=styles[mode],label=mode)
    ax[0].set(xscale='log',xlabel='Complete policy time (ms)',ylabel='Median exploitability (µBB/hand)',
              title='Frozen Leduc averages')
    ax[0].legend(frameon=False)
    m=[r for r in result['maps'] if r['game']=='leduc']
    labels=['Full rebuild','CSR blocks','Compact blocks']
    ax[1].bar(labels,[m[1]['full_rebuild_us'],m[0]['incremental_us'],m[1]['incremental_us']],
              color=['#6d777c','#38648a','#497657'])
    ax[1].set(ylabel='Median update time (µs)',title='One Leduc suffix row changed')
    fig.savefig(output/'quality-and-rebuild-cost.png',dpi=151)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--blocks',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    policies=[r for p in sorted(a.runs.glob('*-policy.jsonl.gz')) for r in lines(p)]
    hands=[r for p in sorted(a.runs.glob('*-hands.jsonl.gz')) for r in lines(p)]
    topology={g:json.loads((a.runs/f'{g}-topology.json').read_text()) for g in GAMES_ORDER}
    report=summary(policies,hands,lines(a.blocks),topology)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    plot(report,a.output)
