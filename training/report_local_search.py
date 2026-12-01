"""Figure and table for search-enhanced self-play in Leduc.

SPDX-License-Identifier: BSL-1.0.

usage: python report_local_search.py --input results/local-search-rl/raw --output results/local-search-rl
"""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GLOBAL_FLOOR = (1.4e-3, 1.6e-3)     # PR #57, W64 buffer-mode distillation, Leduc


def load(path):
    rows = []
    try:
        with gzip.open(path, 'rt') as s:
            rows = [json.loads(l) for l in s if l.strip()]
    except EOFError:
        pass
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = {p.name[:-len('.jsonl.gz')]: load(p) for p in sorted(args.input.glob('leduc-*.jsonl.gz'))}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colours = plt.get_cmap('tab10')
    table = []
    for k, (tag, rows) in enumerate(sorted(runs.items())):
        if not rows:
            continue
        ep = [r['episode'] for r in rows]
        bp = [r['blueprint'] for r in rows]
        sr = [r['searched'] for r in rows]
        work = [max(r['work'], 1) for r in rows]
        col = colours(k % 10)
        axes[0].loglog([max(e, .7) for e in ep], bp, '--', color=col, lw=1)
        axes[0].loglog([max(e, .7) for e in ep], sr, '-', color=col, lw=1.4, label=tag)
        axes[1].loglog(work, sr, '-', color=col, lw=1.4, label=tag)
        axes[1].loglog(work, bp, '--', color=col, lw=1)
        axes[2].semilogx([max(e, .7) for e in ep], [r['value_error']['pbs_mae'] for r in rows], color=col, label=tag)
        last = rows[-1]
        table.append(dict(run=tag, episodes=last['episode'], blueprint=last['blueprint'], searched=last['searched'],
                          best_searched=min(sr), best_blueprint=min(bp), value_pbs_mae=last['value_error']['pbs_mae'],
                          searches=last['searches'], work=last['work'], adam=last['adam'],
                          seconds=last['search_seconds'] + last['train_seconds'],
                          config={x: last.get('config', rows[0].get('config', {})).get(x)
                                  for x in ('depth', 'iterations', 'leaf', 'seed')}))
    for ax in axes[:2]:
        ax.axhspan(*GLOBAL_FLOOR, color='crimson', alpha=.25, label='global distillation floor (#57)')
        ax.axhline(3.0e-2, color='0.3', ls=':', lw=1, label='exact leaf values, safe agent, T=64')
        ax.set_ylabel('exploitability (BB/hand)')
    axes[0].set_xlabel('self-play episodes')
    axes[1].set_xlabel('search work (history visits)')
    axes[2].set_xlabel('self-play episodes')
    axes[2].set_ylabel('value network PBS-value MAE (pot units)')
    axes[0].set_title('searched agent (solid) and unsearched blueprint (dashed)')
    axes[1].set_title('at matched search work')
    axes[2].set_title('held-out round-2 value error')
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output/'curves.png', dpi=130)
    (args.output/'summary.json').write_text(json.dumps(table, indent=1))
    for t in table:
        print('%-30s ep %5d bp %.2e searched %.2e (best %.2e) val %.1e work %.1e %4.0fs' % (
            t['run'], t['episodes'], t['blueprint'], t['searched'], t['best_searched'], t['value_pbs_mae'], t['work'],
            t['seconds']))


if __name__ == '__main__':
    main()
