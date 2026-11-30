"""Log-scale benchmark and disruption figures. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'negamix-local-mmd'})
import matplotlib.pyplot as plt


def load(path):
    with gzip.open(path,'rt') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args = parser.parse_args()
    root = args.results
    baseline = load(root.parent/'sequence-mmd-milestone'/'curves.csv.gz')
    cold = load(root/'leduc'/'curves.csv.gz')
    reset = load(root/'kuhn-recovery'/'curves.csv.gz')
    fig,(left,right) = plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained')
    for method, rows, field, label in (
            ('cfr+',baseline,'average_bb','CFR+ average'),
            ('conditional-spectral',baseline,'exploit_bb','Global MMD current'),
            ('moving-spectral',baseline,'exploit_bb','Sequence MMD current'),
            ('probe1',cold,'exploitability','One-probe MMD current'),
            ('rms',cold,'exploitability','RMS MMD current')):
        trace = [r for r in rows if r['method']==method and r['seed']=='0' and
                 r.get('config','tuned')=='tuned']
        left.semilogy([float(r['seconds']) for r in trace],
                      [float(r[field]) for r in trace],label=label)
    for control,label in [('statistics','Reset statistic'),('magnet','Reset magnet'),
                          ('complete','Reset local state'),('approximate','Approximate continuation')]:
        trace = [r for r in reset if r['method']=='probe1' and r['intervention']==control
                 and r['seed']=='0' and int(r['step'])>=2199]
        right.semilogy([int(r['step'])-2200 for r in trace],
                       [max(float(r['exploitability']),1e-16) for r in trace],label=label)
    left.set(title='Standard Leduc from uniform',xlabel='Elapsed seconds',ylabel='Exploitability (BB/hand)')
    right.set(title='One-probe Kuhn recovery from uniform',xlabel='Updates since disruption',
              ylabel='Current exploitability (ante/hand)')
    for ax in (left,right):
        ax.axhline(1e-6,color='.4',linestyle=':',label='Micro-BB gate')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.15)
    output = root/'comparison.svg'
    fig.savefig(output,metadata={'Date':None})
    output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines())+'\n')


if __name__=='__main__':
    main()
