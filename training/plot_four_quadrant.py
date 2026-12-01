"""Plot exact teacher progress and supervised readouts. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt


def data(path):
    return json.loads(path.read_text())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fig, (q1, q3) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for method, color in [('cfr+', 'tab:blue'), ('pdcfr+', 'tab:orange')]:
        run = data(args.root / 'q1' / method / 'run.json')
        points = {row['iteration']: row['average'] for row in [*run['trace'], *run['milestones']]}
        points.pop(0)
        x = sorted(points)
        q1.loglog(x, [1000*points[i] for i in x], color=color, label=method)
        for stage, marker in [('stationary', 'o'), ('sequential', 'x')]:
            for seed in (0, 42):
                run = data(args.root / 'q3' / stage / method / str(seed) / 'run.json')
                rows = run['targets']
                q3.loglog([1000*row['teacher_exploit'] for row in rows],
                          [1000*row['student_exploit'] for row in rows],
                          linestyle='none', marker=marker, color=color, alpha=1 if seed == 0 else .5,
                          label=f'{method} {stage}' if seed == 0 else None)
    q1.set(xlabel='Exact strategic rounds', ylabel='Deployed exploitability (mBB/hand)', title='Q1 exact tabular')
    q3.plot([.0008, 120], [.0008, 120], '--', color='.5', linewidth=.8)
    q3.set(xlabel='Teacher exploitability (mBB/hand)', ylabel='Student exploitability (mBB/hand)',
           title='Q3 policy-only')
    for axis in (q1, q3):
        axis.legend(fontsize=8, loc='upper left' if axis is q3 else None)
        axis.grid(alpha=.2)
    fig.savefig(args.output, dpi=160)


if __name__ == '__main__':
    main()
