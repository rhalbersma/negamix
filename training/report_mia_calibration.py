# SPDX-License-Identifier: BSL-1.0
"""Summarize calibration endpoints without joining independent branches."""

import argparse
import json
from pathlib import Path
import statistics


root=Path(__file__).parent


def rows(path):
    with path.open() as stream:
        return [r for r in map(json.loads,stream) if 'contexts' in r]


def run(seed,arm):
    names=('batch-pair','batch-sustained') if arm=='base' else ('occupancy',)
    segments=[rows(root/f'mia-a-{name}-{seed}.jsonl') for name in names]
    return segments,[row for segment in segments for row in segment[1:]]


def score(row,context):
    return row['contexts'][context]['exploitability_mbb_per_hand']


def best_both(points):
    return min(points,key=lambda row:max(score(row,k) for k in row['contexts']))


def describe(seed,arm):
    segments,points=run(seed,arm)
    last=points[-1]
    expected=14336 if arm=='base' else 11264
    assert last['step']==expected and last['checkpoint']
    window=points[-32:]
    assert all(b['step']-a['step']==128 for a,b in zip(window,window[1:]))
    best=best_both(points)
    replay=root/f'mia-best-{arm}-{seed}.jsonl'
    if 'checkpoint' not in best:
        archived=rows(replay)[-1]
        assert archived['step']==best['step']
        assert all(abs(score(archived,k)-score(best,k))<1e-12 for k in best['contexts'])
        best=dict(best,checkpoint=archived['checkpoint'])
    result=dict(window_fits=len(window),complete_window=len(window)==32,endpoint_step=last['step'],
                checkpoint=last['checkpoint'],best_shared_checkpoint=best['checkpoint'],
                best_shared_step=best['step'],contexts={},
                adam_steps=sum(seg[-1]['step']-seg[0]['step'] for seg in segments),
                sampled_examples=sum(seg[-1]['batch_examples'] for seg in segments),
                total_elapsed_s=sum(seg[-1]['elapsed_s'] for seg in segments))
    for k in last['contexts']:
        sequence=[score(r,k) for r in window]
        losses=[r['contexts'][k]['policy_kl'] for r in window]
        best_by_context=min(points,key=lambda row:score(row,k))
        result['contexts'][k]=dict(
            best_shared_checkpoint_score=score(best,k),
            best_context_score=score(best_by_context,k),best_context_step=best_by_context['step'],
            endpoint=sequence[-1],median=statistics.median(sequence),maximum=max(sequence),
            peak_to_peak=max(sequence)-min(sequence),
            first_half_median=statistics.median(sequence[:len(sequence)//2]),
            last_half_median=statistics.median(sequence[len(sequence)//2:]),
            policy_kl_initial=segments[0][0]['contexts'][k]['policy_kl'],
            policy_kl_endpoint=losses[-1],
            policy_kl_exploit_pearson=statistics.correlation(losses,sequence))
    return result


def replay_plan():
    cases=[]
    for seed in (0,42):
        for arm in ('base','occupancy'):
            segments,points=run(seed,arm)
            best=best_both(points)
            if best.get('checkpoint'):
                continue
            parent=max((r for r in points if r['step']<best['step'] and r.get('checkpoint')),
                       key=lambda row:row['step'],default=None)
            if parent is None:
                # The first saved checkpoint is the entry checkpoint of this fork.
                src='extended' if arm=='base' else 'batch-pair'
                parent=rows(root/f'mia-a-{src}-{seed}.jsonl')[-1]
            assert 0<best['step']-parent['step']<512
            cases.append(dict(seed=seed,arm=arm,recipe=best['arm'],step=best['step'],
                              parent=parent['checkpoint']))
    return cases


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces',type=Path,default=root)
    parser.add_argument('--replays',action='store_true')
    args=parser.parse_args()
    root=args.traces
    result=replay_plan() if args.replays else {
        str(seed):{arm:describe(seed,arm) for arm in ('base','occupancy')} for seed in (0,42)}
    print(json.dumps(result,indent=2,allow_nan=False))
