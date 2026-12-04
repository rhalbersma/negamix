# SPDX-License-Identifier: BSL-1.0
"""Plot LD4 matched-work allocation curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(summary, output):
    tags = summary['ld4']['tags']
    caps = list(tags['mass/width']['caps'])
    x = [float(cap) for cap in caps]
    rules = [('width','Width only'),('influence-width','Upper'),('lower','Lower'),
             ('sum','Sum'),('union','Union'),('decision','Decision aware'),('hybrid','Hybrid')]
    sources = [('mass','Evaluator-free'),('offline-0.1','Offline 10%'),
               ('offline-0.5','Offline 50%'),('movement-scan','Movement scan')]
    fig,axes = plt.subplots(3,4,figsize=(14,8),sharex=True)
    for j,(source,label) in enumerate(sources):
        axes[0,j].set_title(label)
        for rule,description in rules:
            samples = [tags[source+'/'+rule]['caps'][cap] for cap in caps]
            for i,series in enumerate(([1000*s['useful'] for s in samples],
                                       [s['admits']+s['rejects'] for s in samples],
                                       [s['width'] for s in samples])):
                axes[i,j].plot(x,series,marker='.',label=description)
        for axis in axes[:,j]:
            axis.set_xscale('log',base=2)
            axis.set_xticks(x,labels=[f'{p:g}×' for p in x])
            axis.grid(alpha=.22)
        axes[2,j].set_xlabel('Work cap / exact BR work')
    axes[0,0].set_ylabel('Useful improvement\n(milli-native half-NashConv)')
    axes[1,0].set_ylabel('Decisive certificates')
    axes[2,0].set_ylabel('Mean interval width\n(native seat-BR units)')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=7,loc='lower center',frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(output,dpi=130)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    plot(json.loads(args.summary.read_text()),args.output)
