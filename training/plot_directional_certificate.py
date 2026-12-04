# SPDX-License-Identifier: BSL-1.0
"""Plot work-capped LD4 certificate and admission curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(summary, output):
    data = summary['ld4']
    fractions = sorted(map(float,data['mass/absolute']))
    formats = {'absolute': ('Absolute, row order','#555555','--'),
               'signed': ('Signed, row order','#888888',':'),
               'width': ('Width','#00659b','-'),
               'influence-width': ('Influence × width','#ae3700','-'),
               'influence-width-cost': ('Influence × width / cost','#af0486','-.')}
    contexts = [('mass','Evaluator-free mass'),('offline-0.1','Offline, 10% uncertainty'),
                ('movement-scan','Movement, scan charged')]
    fig,axes = plt.subplots(2,3,figsize=(11,6),sharex=True)
    for j,(key,label) in enumerate(contexts):
        axes[0,j].set_title(label)
        for tag,(name,color,style) in formats.items():
            samples = [data[key+'/'+tag][str(int(x)) if x.is_integer() else str(x)] for x in fractions]
            for i,(metric,scale) in enumerate([('width',1),('useful',1000)]):
                axes[i,j].plot(fractions,[scale*s[metric] for s in samples],
                               label=name,color=color,ls=style,marker='.')
        for axis in axes[:,j]:
            axis.set_xscale('log',base=2)
            axis.set_xticks(fractions,labels=[f'{x:g}×' for x in fractions])
            axis.grid(alpha=.22)
        axes[1,j].set_xlabel('Verification work / exact BR work')
    axes[0,0].set_ylabel('Mean interval width\n(native seat-BR units)')
    axes[1,0].set_ylabel('Useful improvement admitted\n(milli-native half-NashConv)')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='lower center',frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
    fig.savefig(output,dpi=150)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    plot(json.loads(args.summary.read_text()),args.output)
