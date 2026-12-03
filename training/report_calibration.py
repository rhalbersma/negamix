# SPDX-License-Identifier: BSL-1.0
"""Report certified model costs and export the recorded learning curves."""
import argparse
import csv
from pathlib import Path

from calibration_state import GAMES, SEEDS, STAGES, load, verified, write


def pareto(points, axes):
    return [point for point in points if not any(
        all(other[key] <= point[key] for key in axes)
        and any(other[key] < point[key] for key in axes)
        for other in points
    )]


def report(storage, output):
    matrix = load(storage / 'matrix.json')['games']
    results = {}
    curves = []
    for game in GAMES:
        game_result = {}
        for stage in STAGES[2:-1]:
            record = matrix[game][stage]
            seeds = record.get('seeds', {})
            costs, scores, sizes = [], [], []
            for seed in SEEDS:
                data = seeds.get(str(seed), {})
                if not data:
                    continue
                path = verified(storage, data['window_artifact'])
                window = load(path)
                trace = sorted(path.parent.glob('fit-*.json'))
                for row in [load(p) for p in trace] if trace else window:
                    for context in data['context']:
                        curves.append((game, stage, seed, row['fit'], row.get('adam_steps'),
                                       context, row[context]))
                work = data.get('work', {})
                costs.append(work.get('cpu_single_state_thread_ns') or window[-1].get('cpu_single_state_thread_ns'))
                sizes.append(work.get('weight_bytes') or window[-1].get('weight_bytes'))
                scores.append(max(data['gate'].get('worst', {}).values(), default=None))
            point = dict(phase=stage, configuration=record.get('identity', {}).get('config'),
                         worst_window_milli=max(scores), cpu_forward_ns=max(costs), weight_bytes=max(sizes)) if (
                record['status'] == 'Certified' and len(costs) == 2
                and all(x is not None and x > 0 for x in costs + sizes)
                and all(x is not None for x in scores)
            ) else None
            game_result[stage] = dict(status=record['status'],
                                      pytorch_candidates=pareto([point], ('worst_window_milli',
                                                                         'cpu_forward_ns','weight_bytes')) if point else [])
        game_result['S0'] = dict(status=matrix[game]['S0']['status'], reason=matrix[game]['S0']['reason'],
                                 native_candidates=[])
        results[game] = game_result
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'pareto.json', dict(games=results, backend='PyTorch FP64 single-state CPU',
                                     scope='Selected dashboard lineage only, separated by game and phase'))
    with (output / 'convergence.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('game', 'phase', 'seed', 'fit', 'adam_steps', 'context', 'exploitability_milli'))
        writer.writerows(curves)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('storage', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.storage, args.output)
