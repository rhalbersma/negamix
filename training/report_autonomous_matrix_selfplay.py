# SPDX-License-Identifier: BSL-1.0
"""Read-only checkpoint audit and convergence plots for sampled self-play."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from autonomous_matrix_selfplay import GAMES, PolicyNNUE, probabilities
from generic_leduc_games import load_game
from generic_neural_tree import best_responses

LABELS = {'pennies':'Matching Pennies','rps':'RPS','perturbed':'RPS*'}


def audit(root):
    results = []
    for path in sorted(root.glob('*.json')):
        record = json.loads(path.read_text())
        name = record['game']
        checkpoint = root/record['checkpoint']
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==record['sha256']
        if record['form']=='nnue':
            data = torch.load(checkpoint,map_location='cpu',weights_only=True)
            actor = PolicyNNUE(np.zeros((2,len(GAMES[name]))),0)
            actor.net.load_state_dict(data['average'])
            deployed = probabilities(actor.logits())
        else:
            with np.load(checkpoint,allow_pickle=False) as data:
                deployed = probabilities(data['average'])
        np.testing.assert_allclose(deployed,record['deployed_policy'],atol=2e-15,rtol=0.)
        br = best_responses(deployed,load_game(name).data)
        independent = float(sum(br)/2)
        assert abs(independent-record['window']['deployed']['endpoint'])<2e-14
        results.append(dict(game=name,seed=record['seed'],form=record['form'],
                            method=record['method'],seat_best_responses=br.tolist(),
                            exploitability=independent,checkpoint=checkpoint.name,
                            sha256=record['sha256']))
    return results


def plot(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,(game,label) in zip(axes,LABELS.items()):
        for seed,color in ((0,'#1f66a5'),(42,'#ba5319')):
            for form in ('tabular','nnue'):
                row = json.loads((root/f'{game}-{form}-optimistic-{seed}.json').read_text())
                trace = row['trace']
                x = [r['games'] for r in trace]
                if form=='tabular':
                    ax.loglog(x,[r['current']*1000 for r in trace],ls=':',alpha=.55,color=color)
                    ax.loglog(x,[r['deployed']*1000 for r in trace],color=color,label=f'Seed {seed} average')
                else:
                    ax.loglog(x,[r['deployed']*1000 for r in trace],ls='none',marker='o',
                              ms=2,color=color,markevery=4)
        ax.axhline(1.,color='#777777',ls='--',linewidth=.75)
        ax.set_title(label)
        ax.set_xlabel('Sampled games')
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Exploitability (milli-native)')
    axes[0].legend(frameon=False,fontsize=8)
    fig.text(.5,.015,'Solid: tabular average   •   Markers: NNUE average   •   Dotted: sampled current policy',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(output,dpi=140)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--plot',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.results),indent=2))
    if args.plot:
        plot(args.results,args.plot)
