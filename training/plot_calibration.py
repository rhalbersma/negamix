# SPDX-License-Identifier: BSL-1.0
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

report, mia = map(Path, sys.argv[1:])
games = {'pennies':'MP','rps':'RPS','perturbed':'RPS*','kuhn':'KP3','kuhn13':'KP13',
         'lp3':'LP3','lp13':'LP13','ld6':'LD6','mia':'Mia'}
curves = defaultdict(dict)
for row in csv.DictReader((report/'convergence.csv').open()):
    if row['game'] in ('pennies', 'rps', 'perturbed') and row['model'] == '64/16':
        continue
    key = row['game'], row['phase'], int(row['seed'])
    step = int(row['adam_steps'] or int(row['fit'])*128)
    scores = curves[key]
    scores[step] = max(scores.get(step, 0), float(row['exploitability_milli']))
for line in mia.read_text().splitlines():
    row = json.loads(line)
    curves['mia','A',row['seed']][row['adam_steps']] = row['contexts']['own']['exploitability_mbb_per_hand']
fig, axes = plt.subplots(3,3,figsize=(11.5,8), layout='constrained')
palette = dict(zip('ABCDE', ('#236bb0','#dd7625','#15976c','#995dab','#ad3b4e')))
for (game,label), ax in zip(games.items(),axes.flat):
    for (name,phase,seed), scores in sorted(curves.items()):
        if name != game:
            continue
        x,y = zip(*[(x,max(y,1e-12)) for x,y in sorted(scores.items())])
        ax.plot(x,y, '-' if seed == 0 else '--',color=palette[phase], label=phase if seed == 0 else None)
    ax.axhline(1,ls=':',color='black',alpha=.5)
    ax.set_yscale('log')
    ax.set_title(label)
    ax.grid(axis='y',alpha=.17)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best',fontsize=8,ncol=3,frameon=False)
fig.supxlabel('Cumulative playing Adam steps • solid seed 0, dashed seed 42')
fig.supylabel('Exploitability (mBB/hand or milli-native)')
fig.suptitle('Calibration trajectories • maximum recorded deployment score per fit')
fig.savefig(report/'convergence.png',dpi=180)
