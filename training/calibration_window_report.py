# SPDX-License-Identifier: BSL-1.0
"""Summarize evaluated contexts while keeping observed scores and certification separate."""
import argparse
from pathlib import Path
from statistics import median

from calibration_state import load, verified, write


def describe(rows, contexts, multiplier):
    series = {key: [row[key]*multiplier for row in rows] for key in contexts}
    scores = {key: dict(endpoint=values[-1], maximum=max(values), median=median(values))
              for key, values in series.items()}
    worst = max(scores, key=lambda key: scores[key]['maximum'])
    frame = [max(values) for values in zip(*series.values(), strict=True)]
    return dict(contexts=scores, observations=len(rows), worst_context=worst,
                endpoint=max(row['endpoint'] for row in scores.values()),
                window_max=max(frame), window_median=median(frame))


def summarize(result, storage, multiplier=1000):
    data = {}
    for seed, evidence in result['seeds'].items():
        rows = load(verified(storage, evidence['window_artifact']))
        contexts = tuple(evidence.get('context', evidence['gate']['worst']))
        row = rows[-1]
        data[seed] = dict(**describe(rows, contexts, multiplier),
                          passed=evidence['gate']['passed'],
                          first_fit=rows[0]['fit'], last_fit=row['fit'],
                          **{k: row[k] for k in ('adam_steps','fit_seconds','training_seconds',
                                                 'training_passes','rounds','seconds') if k in row})
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('storage', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--game', choices=('lp3','lp13','ld6'))
    parser.add_argument('--phase', choices=tuple('ABCDE'), default='A')
    args = parser.parse_args()
    evidence = load(args.result)
    if args.game:
        evidence = evidence['games'][args.game][args.phase]
    write(args.output, summarize(evidence, args.storage))
