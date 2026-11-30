"""Plot exact Leduc acceleration on a log scale. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-strategic-acceleration'
import matplotlib.pyplot as plt


def plot(axis, source, methods):
    with gzip.open(source/'curves.csv.gz', 'rt') as stream:
        rows = list(csv.DictReader(stream))
    for method, label in methods.items():
        trace = [r for r in rows if r['seed']=='0' and r['method']==method]
        score = 'cfr_average_bb' if method=='cfr+' else 'exploit_bb'
        axis.loglog([float(r['seconds']) for r in trace],
                    [max(1e-16,float(r[score])) for r in trace], label=label)
    axis.axhline(1e-6, color='.4', linestyle=':', label='Micro-BB gate')
    axis.set(xlabel='Elapsed seconds', ylabel='Exploitability (BB/hand)')
    axis.grid(axis='y', alpha=.2)
    axis.legend(fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(15,4.3), layout='constrained')
    plot(axes[0], args.results/'a-leduc-long', {
        'cfr+': 'CFR+ realization average', 'published': 'Published MMD',
        'tuned': 'Tuned MMD', 'tuned-aa4-weighted': 'Weighted tuned AA(4)',
        'published-aa16-weighted': 'Weighted published AA(16)'})
    axes[0].set_title('Leduc from uniform · Anderson')
    plot(axes[1], args.results/'b-leduc', {
        'dense': 'Dense oracle from uniform', 'online-whitening': 'Online from uniform',
        'warm-tuned': 'Tuned MMD near Nash', 'warm-dense': 'Dense oracle near Nash',
        'warm-block': 'Public-history block near Nash'})
    axes[1].set_title('Leduc · preconditioning')
    report = json.loads((args.results/'b-leduc'/'summary.json').read_text())['oracle']
    labels = ['Unpreconditioned','Dense','Public-history block','Information set','Diagonal (complex modes)']
    ratios = [report['unpreconditioned_condition']]
    ratios += [report['variants'][k]['condition'] for k in ('dense','block','infoset','diagonal')]
    axes[2].barh(labels[::-1],ratios[::-1],color='#377eb8')
    axes[2].set(xscale='log',xlabel='Frequency ratio',title='Leduc active-face conditioning')
    axes[2].grid(axis='x',alpha=.2)
    fig.savefig(args.output,metadata={'Date':None})
    if args.output.suffix=='.svg':
        args.output.write_text('\n'.join(r.rstrip() for r in args.output.read_text().splitlines())+'\n')


if __name__ == '__main__':
    main()
