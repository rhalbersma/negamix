# SPDX-License-Identifier: BSL-1.0
"""Export full Phase A–E traces and paired per-game exploitability curves."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt

GAMES = dict(pennies='MP', rps='RPS', perturbed='RPS*', kuhn='KP3', kuhn13='KP13',
             leduc='Leduc', ld6='LD6')
ARMS = {
    'policy': 'Policy only',
    'equal': 'Equal BPV',
    'sog-inspired': 'Low policy BPV',
    'policy10': 'High policy BPV',
    'sog-pv': 'SoG PV, exact ranges',
    'sog-pv-unsupervised': 'SoG PV, learned ranges',
}
PHASES = 'ABCDE'


def records(root):
    return [json.loads(p.read_text()) for p in sorted(root.glob('*/*/*/*/*.json'))]


def write_trace(rows, path):
    with path.open('wb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row, sort_keys=True, allow_nan=False)+'\n').encode())


def write_scores(rows, path):
    columns = ('game', 'formulation', 'arm', 'seed', 'phase', 'phase_fit', 'rounds', 'adam_steps',
               'proposal_adam_steps', 'uses_exact_ranges', 'exact_current', 'exact_average',
               'teacher_conditioned', 'autonomous_own', 'autonomous_learned', 'deployed',
               'typed_rmse_fit_context', 'cfv_rmse_fit_context', 'rank', 'effective_rank',
               'training_passes', 'fit_seconds', 'eval_seconds')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, metrics, output):
    colors = dict(zip(ARMS, plt.get_cmap('tab10').colors))
    for formulation in ('negamix', 'sog'):
        for metric in metrics:
            figure, axes = plt.subplots(2, 4, figsize=(13, 6), layout='constrained')
            handles = {}
            for (game, label), axis in zip(GAMES.items(), axes.flat):
                for arm, arm_label in ARMS.items():
                    for seed, linestyle in ((0, '-'), (42, '--')):
                        xs = sorted((r for r in rows if r['game'] == game and r['formulation'] == formulation
                                     and r['arm'] == arm and r['seed'] == seed), key=lambda r: r['adam_steps'])
                        if not xs:
                            continue
                        label_text = arm_label if seed == 0 else None
                        handle, = axis.plot([r['adam_steps'] for r in xs],
                                            [max(r[metric]*1000, 1e-12) for r in xs],
                                            linestyle, lw=1.3, marker='.', color=colors[arm], label=label_text)
                        handles.setdefault(arm_label, handle)
                axis.set_yscale('log')
                axis.set_title(label)
                axis.axhline(1., color='.55', lw=.7)
                axis.grid(alpha=.22)
                axis.set_xlabel('Playing-network Adam steps')
                axis.set_ylabel('mBB/hand' if game == 'leduc' else 'milli-native units')
                end = max((r['adam_steps'] for r in rows if r['game'] == game), default=640)
                if end == 640:
                    axis.set_xticks([128, 256, 384, 512, 640], labels=list(PHASES))
                    axis.set_xlabel('Phase endpoint (128 Adam steps each)')
            legend = axes.flat[-1]
            legend.axis('off')
            legend.legend(handles.values(), handles.keys(), loc='upper left', frameon=False,
                          title='Seed 0 solid, seed 42 dashed')
            figure.suptitle(f"{formulation} · {metric.replace('_', ' ')} exploitability")
            figure.savefig(output/f'{formulation}-{metric}.png', dpi=140)
            plt.close(figure)



def plot_ablation(rows, output):
    figure, axes = plt.subplots(2, 4, figsize=(13, 6), layout='constrained')
    styles = {'negamix': 'Row mean + conditional', 'sum-only': 'Public sum + conditional',
              'cfv-only': 'Row mean + CFV', 'sog': 'Public sum + CFV'}
    handles = {}
    for (game, label), axis in zip(GAMES.items(), axes.flat):
        for color, (form, description) in zip(plt.get_cmap('tab10').colors, styles.items()):
            for seed, linestyle in ((0, '-'), (42, '--')):
                game_rows = sorted((r for r in rows if r['game'] == game and r['formulation'] == form
                                    and r['seed'] == seed), key=lambda r: r['adam_steps'])
                if game_rows:
                    handle, = axis.plot([r['adam_steps'] for r in game_rows],
                                        [max(r['autonomous_own']*1000, 1e-12) for r in game_rows],
                                        linestyle, color=color, marker='.')
                    handles.setdefault(description, handle)
        axis.set_title(label)
        axis.set_yscale('log')
        axis.set_xlabel('Adam steps')
        axis.set_ylabel('mBB/hand' if game == 'leduc' else 'milli-native units')
        axis.grid(alpha=.22)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles.values(), handles.keys(), loc='upper left', frameon=False,
                         title='Seed 0 solid, seed 42 dashed')
    figure.suptitle('Phase A loss formulation · exact own-strategy Bayesian deployment')
    figure.savefig(output/'phase-a-formulation-ablation.png', dpi=140)
    plt.close(figure)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ablation', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = records(args.matrix)
    write_trace(rows, args.output/'matrix.jsonl.gz')
    write_scores(rows, args.output/'scores.csv')
    plot(rows, ('teacher_conditioned', 'autonomous_own', 'autonomous_learned'), args.output)
    if args.ablation:
        control = records(args.ablation)
        write_trace(control, args.output/'phase-a-formulation-ablation.jsonl.gz')
        write_scores(control, args.output/'phase-a-formulation-ablation.csv')
        plot_ablation(control, args.output)


if __name__ == '__main__':
    main()
