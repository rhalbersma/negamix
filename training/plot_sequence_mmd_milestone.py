"""Plot exact sequence-form Leduc comparisons. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-sequence-mmd'
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('curves',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with gzip.open(args.curves,'rt') as f:
        runs = list(csv.DictReader(f))
    fig, (nash,qre) = plt.subplots(1,2,figsize=(10.2,4.1),layout='constrained')
    methods = [('cfr+','CFR+ realization average','average_bb'),
               ('conditional-spectral','Conditional-Q face minimax','exploit_bb'),
               ('moving-published','Sequence moving, published','exploit_bb'),
               ('moving-spectral','Sequence moving, face minimax','exploit_bb'),
               ('optimistic','Sequence optimistic','exploit_bb')]
    for method,label,field in methods:
        values = [r for r in runs if r['method']==method and r['seed']=='0']
        nash.semilogy([float(r['seconds']) for r in values],
                      [float(r[field]) for r in values],label=label)
    nash.axhline(1e-6,color='.4',linestyle=':',label='Micro-BB gate')
    reference = [r for r in runs if r['method']=='fixed-paper' and r['seed']=='0']
    qre.semilogy([float(r['seconds']) for r in reference],
                 [float(r['exploit_bb']) for r in reference],label='Ordinary exploitability')
    qre.semilogy([float(r['seconds']) for r in reference],
                 [max(float(r['qre_gap_chips'])/4,1e-16) for r in reference],
                 label='Half regularized gap (floor shown)')
    nash.set(title='Nash-target methods',ylabel='Exploitability (BB/hand)')
    qre.set(title='Fixed-penalty sequence MMD',ylabel='BB/hand')
    for ax in (nash,qre):
        ax.set(xlabel='Elapsed seconds')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(args.output,metadata={'Date':None})
    if args.output.suffix=='.svg':
        args.output.write_text('\n'.join(r.rstrip() for r in args.output.read_text().splitlines())+'\n')


if __name__ == '__main__':
    main()
