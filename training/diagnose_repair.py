"""Offline risk, coupling and active-face attribution. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from belief_bootstrap_game import Benchmark
from generic_neural_tree import best_responses, evaluate, forward
from nnue_recovery_ivey import response_policy
from run_residual_repair import write


def analyze(game,p,restore,rows):
    base=game.exploit(p)
    fixed=best_responses(p,game.tree)
    s0,s1=game.game.seats==0,game.game.seats==1
    views=[]
    for seat,mask in enumerate((s0,s1)):
        reply=response_policy(p,game.tree,1-seat)
        q,_=evaluate(reply,forward(reply,game.tree),game.tree,seat)
        n=game.game.counts
        ids=np.flatnonzero(mask)
        slack=[(q[i,:n[i]].max()-q[i,:n[i]]).tolist() for i in ids]
        views.append(dict(seat=seat,rows=ids.tolist(),witness_action_slack=slack,
                          witness_nearly_active=[[a for a,d in enumerate(x) if d<=3e-7] for x in slack]))
    own=forward(p,game.tree)
    index=game.tree[2]
    h=index>=0
    mass=np.bincount(index[h],weights=(own.prod(1)*game.tree[3])[h],minlength=len(p))
    pair=None
    if len(rows)>=2:
        tested=rows[:2]
        decrements=[]
        for selection in ([tested[0]],[tested[1]],tested):
            offer=p.copy()
            offer[selection]=restore[selection]
            decrements.append(base-game.exploit(offer))
        pair=dict(rows=tested,isolated=decrements[:2],joint=decrements[2],
                  interaction=decrements[2]-sum(decrements[:2]))
    return dict(exploit=base,views=views,exact_br=fixed.tolist(),on_policy_mass=mass.tolist(),
                paired_diagnostic=pair)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    g=Benchmark('leduc')
    for seed in (0,42):
        with np.load(args.raw/f'leduc-{seed}-policies.npz') as data, gzip.open(
                args.raw/f'leduc-{seed}.jsonl.gz','rt') as original, gzip.open(
                args.output/f'diagnostics-{seed}.jsonl.gz','wt') as dest:
            for line in original:
                r=json.loads(line)
                if r['kind']!='fixture':
                    continue
                case=r['case']
                result=analyze(g,data[f'{case}/damaged'],data[f'{case}/original'],
                               r['labels'].get('selected',[]))
                write(dest,dict(seed=seed,case=case,**result))


if __name__=='__main__':
    main()
