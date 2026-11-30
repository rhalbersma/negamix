"""Plot neural Kuhn projection and standard Leduc transfer. BSL-1.0."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='negamix-transfer'
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    kuhn=args.results/'kuhn-projection'
    for label,name in [('Published Adam','published'),('Tuned Adam','double'),
                       ('Forward KL L-BFGS','lbfgs'),('Logit L-BFGS','lbfgs-logit-42'),
                       ('Joint residual correction','joint-correct-42')]:
        with gzip.open(kuhn/f'{name}.csv.gz','rt') as f:
            rows=list(csv.DictReader(f))
        axes[0].loglog([int(r['step'])+1 for r in rows],
                       [max(1e-16,float(r['projected'])) for r in rows],label=label)
    leduc=args.results/'standard-leduc-spectral'
    with (leduc/'curves.csv').open() as f:
        trials=list(csv.DictReader(f))
    for method in ('published','kuhn-raw','kuhn-scaled','face-minimax'):
        rows=[r for r in trials if r['method']==method and r['seed']=='0' and int(r['step'])]
        axes[1].loglog([int(r['step']) for r in rows],[float(r['exploit_bb']) for r in rows],label=method)
    with (leduc/'cfr.csv').open() as f:
        cfr=[r for r in csv.DictReader(f) if int(r['step'])]
    axes[1].loglog([int(r['step']) for r in cfr],[float(r['average_bb']) for r in cfr],label='CFR+ average')
    for ax,label in zip(axes,('Neural Kuhn from uniform','Standard tabular Leduc from uniform')):
        ax.axhline(1e-6,color='.4',linestyle=':',label='Micro-BB gate')
        ax.set(title=label,xlabel='Strategic update',ylabel='Seat-averaged exploitability')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(args.output,metadata={'Date':None})
    if args.output.suffix=='.svg':
        args.output.write_text('\n'.join(x.rstrip() for x in args.output.read_text().splitlines())+'\n')


if __name__=='__main__':
    main()
