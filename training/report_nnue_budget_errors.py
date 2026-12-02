# SPDX-License-Identifier: BSL-1.0
"""Aggregate the immutable shadow traces for the C4 handoff."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def key(row):
    return row['checkpoint'], row['schedule']


def summarize(rows):
    results = {}
    for game in sorted({r['game'] for r in rows}):
        relevant = [r for r in rows if r['game'] == game]
        targets = {key(r): r for r in relevant if r['kind'] == 'targets'}
        iterations = [r for r in relevant if r['kind'] == 'iteration']
        contributions = [r for r in relevant if r['kind'] == 'attribution']

        def stack(name):
            return np.array([r[name] for r in targets.values()])

        final = {key(r): r for r in iterations}
        errors = np.array([np.asarray(r['estimated_budget_over_window_weight']) -
                           r['exact_budget_over_window_weight'] for r in iterations])
        last_errors = np.array([np.asarray(r['estimated_budget_over_window_weight']) -
                                r['exact_budget_over_window_weight'] for r in final.values()])
        weights = stack('movement_bin_weight')
        by_bin = (weights[:, :, None]*stack('movement_bin_absolute_error')).sum(axis=0)
        by_bin /= np.maximum(weights.sum(axis=0)[:, None], np.finfo(float).tiny)
        rarity = stack('rarity_weighted_errors').sum(axis=0)
        rarity_share = rarity[:, 1, :]/np.maximum(stack('weighted_row_absolute_error').sum(axis=0), np.finfo(float).tiny)
        types = defaultdict(lambda: np.zeros(2))
        for r in contributions:
            for obs, private, error in zip(r['observation'], r['private_type'], r['weighted_absolute_error'], strict=True):
                types[obs, private] += error
        denominator = sum(types.values())
        leaders = sorted(types, key=lambda row: -types[row].sum())[:5]
        results[game] = dict(
            windows=len(targets), updates=len(iterations),
            weighted_signed=stack('weighted_signed_error').mean(axis=0).tolist(),
            weighted_absolute=stack('weighted_absolute_error').mean(axis=0).tolist(),
            final_budget_bias=last_errors.mean(axis=0).tolist(),
            peak_budget_error=np.max(np.abs(errors), axis=0).tolist(),
            strict_decision_counts=stack('preferred_strict_flips').sum(axis=0).tolist(),
            material_decision_counts=stack('preferred_material_flips').sum(axis=0).tolist(),
            peak_normalized_flip_margins=stack('preferred_max_window_normalized_flip_margins').max(axis=0).tolist(),
            mean_weighted_material_margins=stack('preferred_weighted_material_margins').mean(axis=0).tolist(),
            movement_bin_counts=stack('movement_bin_counts').sum(axis=0).tolist(),
            movement_bin_absolute_error=by_bin.tolist(),
            rarity_labels=next(iter(targets.values()))['rarity_names'],
            rarity_absolute_share=rarity_share.tolist(),
            largest_information_rows=[
                dict(observation=o, private_type=t,
                     weighted_absolute_share=(types[o,t]/np.maximum(denominator, np.finfo(float).tiny)).tolist())
                for o, t in leaders])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('override', type=Path)
    parser.add_argument('no_override', type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(override=summarize(read(args.override)),
                          no_override=summarize(read(args.no_override))), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
