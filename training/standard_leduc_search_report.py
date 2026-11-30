"""Summarize the frozen Leduc search sweep. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def load(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def winner(rows):
    return min(rows, key=lambda row: row['exploit_micro_bb'])


def selection(row):
    fields = ('checkpoint', 'readout', 'depth', 'leaves', 'initialization', 'iterations',
              'exploit_micro_bb', 'inference_seconds', 'local_node_visits')
    return {key: row[key] for key in fields if key in row}


def summarize(data, training, early):
    runs = {run['seed']: run for run in training['runs']}
    early_records = early['runs'][0]['records']
    assert early['runs'][0]['seed'] == 42
    final = {'seed-0', 'seed-42', 'seed-43'}
    controls = {(row['checkpoint'], row['readout']): row for row in data['controls']}
    all_rows = data['rows']
    assert len(all_rows) == len(controls) * 2 * 3 * 2 * len(data['budgets'])
    for (checkpoint, readout), row in controls.items():
        if checkpoint == 'nash':
            assert row['exploit_micro_bb'] < 1e-6
            continue
        seed = int(checkpoint.split('-')[1]) if checkpoint in final else 42
        records = early_records if row['step'] < 100 and seed == 42 else runs[seed]['records']
        original = next(rec for rec in records if rec['step'] == row['step'])
        if (row['step'], readout) != (1, 'current'):
            assert abs(original[f'{readout}_micro_bb'] - row['exploit_micro_bb']) < 1e-5
        row['training_decoder_micro_bb'] = original[f'{readout}_micro_bb']


    results = []
    for key, baseline in controls.items():
        rows = [r for r in all_rows if (r['checkpoint'], r['readout']) == key]
        base = baseline['exploit_micro_bb']
        by_depth = [selection(winner([r for r in rows if r['depth'] == depth]))
                    for depth in (1, 2)]
        result = dict(**baseline, best_by_depth=by_depth,
                      improved=sum(r['exploit_micro_bb'] < base - 1e-6 for r in rows),
                      worsened=sum(r['exploit_micro_bb'] > base + 1e-6 for r in rows),
                      below_one=sum(r['exploit_micro_bb'] < 1. for r in rows))
        if key[0].startswith('step-') and key[1] == 'average':
            best = winner(rows)
            records = early_records if baseline['step'] < 100 else runs[42]['records']
            before = next((rec for rec in records if rec['step'] == baseline['step']), None)
            improved = best['exploit_micro_bb'] < base
            after = next((rec for rec in records if rec['step'] >= baseline['step']
                          and rec['average_micro_bb'] <= best['exploit_micro_bb']), None)
            result['training_equivalence'] = dict(
                target_micro_bb=best['exploit_micro_bb'],
                additional_updates=(after['step'] - baseline['step'] if after else None)
                if improved else 0,
                additional_training_seconds=(after['training_seconds'] - before['training_seconds']
                                             if before and after else None) if improved else 0.,
                search_inference_seconds=best['inference_seconds'])
        results.append(result)

    samples = []
    for depth in (1, 2):
        for leaf in ('exact', 'neural-16', 'neural-128'):
            for init in ('cold', 'warm'):
                for budget in data['budgets']:
                    rows = [r for r in all_rows if r['depth'] == depth and r['leaves'] == leaf
                            and r['initialization'] == init and r['iterations'] == budget
                            and r['checkpoint'] in final and r['readout'] == 'average']
                    samples.append(dict(depth=depth, leaves=leaf, initialization=init,
                                        iterations=budget,
                                        median_inference_seconds=median(r['inference_seconds'] for r in rows),
                                        median_exploit_micro_bb=median(r['exploit_micro_bb'] for r in rows),
                                        node_visits=rows[0]['local_node_visits'], cfv_dots=rows[0]['cfv_dots']))
    return dict(policies=results, successful_average_aggregate=samples,
                nash_grafts=data["nash_exact_warm_one_iteration_grafts"])


def plot(data, output):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    colors = {'exact': '#245296', 'neural-128': '#078573', 'neural-16': '#ba4a35'}
    examples = [('step-1', 'average', 'Early neural average · 1 update'),
                ('step-10000', 'average', 'Intermediate neural average · 10,000 updates'),
                ('seed-42', 'average', 'Frozen neural average · 47,600 updates'),
                ('nash', 'exact', 'Exact Nash control')]
    for ax, (checkpoint, readout, label) in zip(panels.flat, examples):
        rows = [r for r in data['rows'] if r['checkpoint'] == checkpoint and r['readout'] == readout]
        base = next(r['exploit_micro_bb'] for r in data['controls']
                    if r['checkpoint'] == checkpoint and r['readout'] == readout)
        if base > 1e-7:
            ax.axhline(base, color='#353846', linestyle=':', label='Zero lookahead')
        else:
            ax.text(.02, .10, 'Zero-lookahead Nash ≈ 0 (log scale)', transform=ax.transAxes,
                    fontsize=8)
        ax.axhline(1., color='#9b9ba0', linestyle=':', label='1 µBB/hand')
        for leaf_name, color in colors.items():
            for depth, style in ((1, '-'), (2, '--')):
                selected = [r for r in rows if r['initialization'] == 'warm'
                            and r['leaves'] == leaf_name and r['depth'] == depth]
                ax.plot([r['iterations'] for r in selected],
                        [max(1e-8, r['exploit_micro_bb']) for r in selected],
                        style, color=color, marker='o', markersize=3,
                        label=f'{leaf_name}, depth {depth}')
        ax.set(xscale='log', yscale='log', title=label, xlabel='Local CFR+ iterations',
               ylabel='Exact exploitability (µBB/hand)')
        ax.set_xticks(data['budgets'], [str(n) for n in data['budgets']])
        ax.grid(alpha=.22, which='major')
    fig.legend(*panels.flat[0].get_legend_handles_labels(), loc='outside lower center', ncols=4,
               frameon=False, fontsize=8)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--early-training', type=Path, required=True)
    args = parser.parse_args()
    data = load(args.results / 'sweep.json.gz')
    summary = summarize(data, load(args.training), load(args.early_training))
    (args.results / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plot(data, args.results / 'warm-search.png')
