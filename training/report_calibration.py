# SPDX-License-Identifier: BSL-1.0
"""Report certified model costs and export the recorded learning curves."""
import argparse
import csv
from pathlib import Path

from calibration_state import CONTEXTS, GAMES, SEEDS, STAGES, load, verified, write


def pareto(points, axes):
    return [point for point in points if not any(
        all(other[key] <= point[key] for key in axes)
        and any(other[key] < point[key] for key in axes)
        for other in points
    )]


def read_rung(storage, record, units_per_milli, game, stage, curves):
    config = record.get('identity', {}).get('config', {})
    model = '/'.join(map(str, config.get('width', [])))
    seeds = record.get('seeds', {})
    costs, scores, sizes = [], [], []
    evaluated_contexts = set()
    for seed in SEEDS:
        data = seeds.get(str(seed))
        if not data:
            continue
        path = verified(storage, data['window_artifact'])
        window = load(path)
        contexts = data.get('context', [key for key in CONTEXTS if key in window[-1]])
        evaluated_contexts.update(contexts)
        trace = sorted(path.parent.glob('fit-*.json'))
        rows = [load(p) for p in trace] if trace else window
        for row in rows:
            for context in contexts:
                curves.append((game, stage, seed, row['fit'], row.get('adam_steps'), context,
                               row[context] / units_per_milli, model, config.get('formulation'), config.get('arm')))
        work = data.get('work', {})
        costs.append(work.get('cpu_single_state_thread_ns') or window[-1].get('cpu_single_state_thread_ns'))
        sizes.append(work.get('weight_bytes') or window[-1].get('weight_bytes'))
        scores.append(max(data['gate'].get('worst', {}).values(), default=None))
    if (record['status'] == 'Certified' and len(costs) == 2
            and all(x is not None and x > 0 for x in costs + sizes)
            and all(x is not None for x in scores)):
        return dict(configuration=config, contexts=sorted(evaluated_contexts),
                    worst_window_milli=max(scores) / units_per_milli,
                    cpu_forward_ns=max(costs), weight_bytes=max(sizes))
    return None


def native_point(storage, record, units_per_milli):
    if record['status'] != 'Certified':
        return None
    data = load(verified(storage, record['artifact']))
    from calibration_state import WINDOW
    rows = [row for group in data['trials'].values() for row in group[-WINDOW:]]
    return dict(optimizer=data['optimizer'], engine_revision=data['engine_revision'],
                move_budget_ns=data['move_budget_ns'], max_move_ns=max(row['move_ns'] for row in rows),
                peak_bytes=max(row['peak_bytes'] for row in rows),
                persistent_bytes=max(row['persistent_bytes'] for row in rows),
                worst_window_milli=max(row['exact_deployed'] for row in rows) / units_per_milli)


def report(storage, output, additional=()):
    matrices = [(path, load(path / 'matrix.json')['games']) for path in (storage, *additional)]
    results = {}
    curves = []
    for game in GAMES:
        game_result = {}
        primary = matrices[0][1][game]
        for stage in STAGES[2:-1]:
            points = []
            for root, matrix in matrices:
                entry = matrix[game]
                # Compare measurements with identical certified game and teacher references.
                if (entry['G1'] != primary['G1'] or entry['G0'] != primary['G0']
                        or entry['G1']['status'] != 'Certified'):
                    continue
                point = read_rung(root, entry[stage], entry['G1']['threshold'], game, stage, curves)
                if point:
                    points.append(point)
            axes = ('worst_window_milli', 'cpu_forward_ns', 'weight_bytes')
            contexts = sorted({tuple(point['contexts']) for point in points})
            frontier = [point for context in contexts
                        for point in pareto([p for p in points if tuple(p['contexts']) == context], axes)]
            game_result[stage] = dict(status=primary[stage]['status'], pytorch_candidates=points,
                                      pytorch_frontier=frontier)
        native = []
        for root, matrix in matrices:
            entry = matrix[game]
            if entry['G0'] == primary['G0'] and entry['G1'] == primary['G1']:
                point = native_point(root, entry['S0'], primary['G1'].get('threshold'))
                if point:
                    native.append(point)
        game_result['S0'] = dict(status=primary['S0']['status'], reason=primary['S0']['reason'],
                                 native_candidates=native,
                                 native_frontier=pareto(native, ('worst_window_milli','max_move_ns',
                                                                'peak_bytes','persistent_bytes')))
        results[game] = game_result
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'pareto.json', dict(games=results, backend='PyTorch FP64 single-state CPU',
                                     scope='Independent certified lineages, separated by game and phase'))
    with (output / 'convergence.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('game', 'phase', 'seed', 'fit', 'adam_steps', 'context', 'exploitability_milli',
                         'model', 'formulation', 'head_weights'))
        writer.writerows(curves)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('storage', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--compare', type=Path, action='append', default=[])
    args = parser.parse_args()
    report(args.storage, args.output, args.compare)
