# SPDX-License-Identifier: BSL-1.0
"""Export geometric neural fits and per-game policy/value frontier candidates."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

GAMES = dict(pennies='MP', rps='RPS', perturbed='RPS*', kuhn='KP3', kuhn13='KP13',
             lp3='LP3', lp13='LP13', ld6='LD6')


def write_trace(rows, path):
    with path.open('wb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row, sort_keys=True, allow_nan=False)+'\n').encode())



def figures(rows, output):
    for identifier, field, ylabel in (
        ('own-convergence', 'autonomous_own', 'Own-range exploitability'),
        ('learned-convergence', 'autonomous_learned', 'Learned-range exploitability'),
        ('conditional-convergence', 'typed_rmse_fit_context', 'Conditional value RMSE'),
        ('cfv-convergence', 'cfv_rmse_fit_context', 'Absolute CFV RMSE'),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout='constrained')
        for (game, title), axis in zip(GAMES.items(), axes.flat):
            curves = defaultdict(list)
            for row in rows:
                if row['game'] != game:
                    continue
                key = row['formulation'], row['arm'], tuple(row['width']), row['seed']
                curves[key].append(row)
            for (method, arm, width, seed), curve in sorted(curves.items()):
                curve.sort(key=lambda r:r['adam_steps'])
                symbol = '-' if seed == 0 else '--'
                label = f'{method} {arm} {width[0]}/{width[1]}'
                axis.loglog([r['adam_steps'] for r in curve],
                            [max(r[field], 1e-16) for r in curve], symbol, marker='.', label=label)
            axis.set_title(title)
            axis.set_xlabel('Playing-network Adam steps')
            axis.set_ylabel(ylabel + (' (native units)' if 'convergence' in identifier and 'RMSE' not in ylabel else ''))
            axis.grid(alpha=.22)
            if curves:
                handles, labels = axis.get_legend_handles_labels()
                unique = dict(zip(labels, handles))
                axis.legend(unique.values(), unique.keys(), fontsize=6)
        fig.savefig(output/f'{identifier}.png', dpi=140)
        plt.close(fig)


def frontier(rows, fields):
    def dominates(a, b):
        return all(a[k] <= b[k] for k in fields) and any(a[k] < b[k] for k in fields)

    return [r for r in rows if not any(dominates(s,r) for s in rows)]




def paired(rows):
    groups = defaultdict(list)
    for r in rows:
        key = r['formulation'], r['arm'], tuple(r['width']), r['phase_fit']
        groups[key].append(r)
    losses = ('autonomous_own', 'autonomous_learned', 'typed_rmse_fit_context',
              'cfv_rmse_fit_context', 'belief_tv_max_teacher')
    for (form, arm, width, fit), group in groups.items():
        if {r['seed'] for r in group} != {0, 42}:
            continue
        result = dict(formulation=form, arm=arm, width=width, fit=fit, parameters=group[0]['parameters'],
                      weights_bpv=group[0]['weights_bpv'],
                      frontier_cpu_ns=group[0]['frontier_cpu_ns'],
                      timing_source=group[0]['timing_source'])
        result.update({k: max(r[k] for r in group) for k in losses})
        yield result

def plot_frontiers(rows, fronts, output):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout='constrained')
    for (game, title), axis in zip(GAMES.items(), axes.flat):
        candidates = [r for r in rows if r['game']==game and r['phase']=='A']
        for width in sorted({tuple(r['width']) for r in candidates}):
            group = [r for r in candidates if tuple(r['width']) == width]
            axis.scatter([r['frontier_cpu_ns']/1000 for r in group],
                         [max(1e-16, r['autonomous_own']*1000) for r in group],
                         alpha=.55, s=12, label=f'{width[0]}/{width[1]}')
        best = sorted(fronts[game]['direct'], key=lambda r:r['frontier_cpu_ns'])
        axis.plot([r['frontier_cpu_ns']/1000 for r in best],
                  [max(1e-16, r['autonomous_own']*1000) for r in best], color='black', lw=.8)
        axis.set_yscale('log')
        axis.set_title(title)
        axis.set_xlabel('Single-state CPU forward (µs)')
        axis.set_ylabel('mBB/hand' if game in ('lp3','lp13') else 'milli-native exploitability')
        axis.grid(alpha=.22)
        if candidates:
            axis.legend(fontsize=7)
    fig.savefig(output/'phase-a-cpu-pareto.png', dpi=140)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bench', type=Path, help='JSONL from dedicated CPU checkpoint timing')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(p.read_bytes()) for p in sorted(args.input.glob('*/*/*/*/[ABCDE]/*.json'))]
    supplied = [json.loads(line) for line in args.bench.read_text().splitlines()] if args.bench else []
    by_width = defaultdict(list)
    for row in rows:
        by_width[(row['game'], tuple(row['width']))].append(row)
    for key, group in by_width.items():
        dedicated = [r['cpu_single_state_thread_ns'] for r in supplied
                     if (r['game'], tuple(r['width'])) == key]
        inline = [r['cpu_single_state_thread_ns'] for r in group if 'cpu_single_state_thread_ns' in r]
        times = dedicated or inline or [r['cpu_single_state_ns'] for r in group]
        source = 'dedicated thread CPU' if dedicated else 'inline thread CPU' if inline else 'inline wall time'
        for row in group:
            row.update(frontier_cpu_ns=median(times), timing_source=source)
    write_trace(rows, args.output/'trace.jsonl.gz')
    gates = {p.relative_to(args.input).parent.as_posix(): json.loads(p.read_bytes())
             for p in sorted(args.input.glob('*/*/*/*/gate.json'))}
    (args.output/'gates.json').write_text(json.dumps(gates, sort_keys=True, indent=2)+'\n')
    fields = ('autonomous_own','frontier_cpu_ns')
    pv = (*fields, 'typed_rmse_fit_context', 'cfv_rmse_fit_context', 'parameters')
    bpv = ('autonomous_learned', *pv[1:], 'belief_tv_max_teacher')
    fronts = {}
    for game in GAMES:
        game_rows = [r for r in rows if r['game']==game and r['phase']=='A']
        if not game_rows:
            continue
        both = list(paired(game_rows))
        fronts[game] = dict(
            direct=frontier(game_rows, fields),
            paired_direct=frontier(both, fields),
            search_explicit_range=frontier([r for r in both if all(r['weights_bpv'][1:])], pv),
            search_learned_range=frontier([r for r in both if all(r['weights_bpv'])], bpv),
        )
    (args.output/'frontiers.json').write_text(json.dumps(fronts, sort_keys=True, indent=2)+'\n')
    figures(rows, args.output)
    plot_frontiers(rows, fronts, args.output)


if __name__ == '__main__':
    main()
