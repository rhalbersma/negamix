"""Plot Leduc deployment results and compare fixed iteration schedules under wall ceilings. BSL-1.0."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    opt = parser.parse_args()
    groups = {}
    with (opt.directory/'deployment.jsonl').open() as source:
        for line in source:
            x = json.loads(line)
            if 'backend' in x:
                groups.setdefault(x['backend'], []).append(x)
    with (opt.directory/'matched-wall.csv').open('w', newline='') as dest:
        writer = csv.writer(dest, lineterminator='\n')
        writer.writerow(['ceiling_s', 'backend', 'simulations', 'median_s', 'slowest_seed_s',
                         'exact_mixture_mbb', 'mean_seed_mbb'])
        for cap in (.25, 1.25, 4.5, 9., 20.):
            for name, rows in groups.items():
                feasible = [row for row in rows if max(s['seconds'] for s in row['seeds']) <= cap]
                if not feasible:
                    writer.writerow([cap, name, '', '', '', '', ''])
                    continue
                row = max(feasible, key=lambda x: x['simulations'])
                writer.writerow([cap, name, row['simulations'], row['seconds'],
                                 max(s['seconds'] for s in row['seeds']),
                                 row['exact_seed_mixture_mbb'], row['mean_seed_mbb']])

    names = dict(python_cvpn='Procedural Python · CVPN', cpp_cvpn='C++ frontier · CVPN',
                 numba_cvpn='Materialized Numba · CVPN', cpp_nnue='C++ frontier · native NNUE',
                 torch_nnue='C++ frontier · PyTorch NNUE')
    fig, axis = plt.subplots(figsize=(8, 4.7), layout='constrained')
    for backend, rows in groups.items():
        axis.loglog([x['seconds'] for x in rows], [x['exact_seed_mixture_mbb'] for x in rows],
                    marker='o', label=names[backend])
    axis.set(xlabel='Complete two-seat policy construction (seconds)',
             ylabel='Exact seed-mixture exploitability (mBB/hand)', title='Leduc SoG–PDCFR+ search throughput')
    axis.grid(alpha=.22, which='both')
    axis.legend(fontsize=8)
    fig.savefig(opt.directory/'wall-exploitability.png', dpi=180)


if __name__ == '__main__':
    main()
