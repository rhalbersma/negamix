"""Q3-Q4 parity of fresh persistent-Adam runs from identical initial states. BSL-1.0.

Compares two run directories (materialized Q3 and procedural Q4) that started from the same seeded Gaussian
weights and uniform-free first profiles:

* training state, which must be bitwise identical: the four strategic arrays, both networks' weights and
  every Adam moment and step counter in the final boundary checkpoint, and the per-fit training-side trace
  fields (row TV of the networks to the exact proposal and average, Adam steps, rounds);
* evaluator outputs, reported separately: per-fit exact exploitability values of the current, deployed,
  proposal and average policies. The two topologies use different best-response implementations; the
  wide-chance KP13 evaluator discrepancy (below 2e-16, PR #62) belongs here, not to the trajectory.
"""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np
import torch

TRAINING = ('rounds', 'adam_steps', 'current_mean_tv', 'current_max_tv', 'average_mean_tv', 'average_max_tv')
EVALUATOR = ('current', 'deployed', 'exact_proposal', 'exact_average')


def load(path):
    with gzip.open(path, 'rb') as s:
        return torch.load(s, weights_only=False)


def tensors(obj, prefix=''):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, np.ndarray):
        yield prefix, torch.from_numpy(obj)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from tensors(obj[k], f'{prefix}/{k}')
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from tensors(v, f'{prefix}/{i}')
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, torch.tensor(obj)


def compare(a_dir, b_dir):
    a, b = load(a_dir/'checkpoint.pt.gz'), load(b_dir/'checkpoint.pt.gz')
    fields = dict(state=(a['state'], b['state']), current=(a['current'], b['current']),
                  deployed=(a['deployed'], b['deployed']), optimizers=(a.get('optimizers'), b.get('optimizers')))
    report = {}
    for name, (x, y) in fields.items():
        xs, ys = dict(tensors(x)), dict(tensors(y))
        same_keys = xs.keys() == ys.keys()
        identical = same_keys and all(torch.equal(xs[k], ys[k]) for k in xs)
        worst = max((float((xs[k].double() - ys[k].double()).abs().max()) for k in xs if k in ys and
                     xs[k].shape == ys[k].shape), default=0.)
        report[name] = dict(tensors=len(xs), bitwise=identical, max_abs_difference=worst)
    ta = [json.loads(l) for l in (a_dir/'trace.jsonl').read_text().splitlines() if l.strip()]
    tb = [json.loads(l) for l in (b_dir/'trace.jsonl').read_text().splitlines() if l.strip()]
    n = min(len(ta), len(tb))
    report['trace_rows'] = [len(ta), len(tb)]
    report['training_trace_bitwise'] = all(ta[i][f] == tb[i][f] for i in range(n) for f in TRAINING)
    report['evaluator_max_abs_difference'] = {f: max(abs(ta[i][f] - tb[i][f]) for i in range(n)) for f in EVALUATOR}
    report['evaluator_rows_differing'] = sum(any(ta[i][f] != tb[i][f] for f in EVALUATOR) for i in range(n))
    report['progress_rounds'] = [a['progress']['rounds'], b['progress']['rounds']]
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('q3', type=Path)
    parser.add_argument('q4', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for d in sorted(p for p in args.q3.iterdir() if p.is_dir()):
        other = args.q4/d.name
        if (other/'checkpoint.pt.gz').exists():
            results[d.name] = r = compare(d, other)
            print('%-13s state %s nets %s/%s adam %s training-trace %s | evaluator rows differing %d max %.1e' % (
                d.name, r['state']['bitwise'], r['current']['bitwise'], r['deployed']['bitwise'],
                r['optimizers']['bitwise'], r['training_trace_bitwise'], r['evaluator_rows_differing'],
                max(r['evaluator_max_abs_difference'].values())), flush=True)
    args.output.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
