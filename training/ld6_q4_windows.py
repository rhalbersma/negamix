"""Bounded Q3/Q4 topology-parity windows for LD6. SPDX-License-Identifier: BSL-1.0.

A window starts both backends from the same state, either the seeded random
initialization or a Q3 boundary checkpoint restored into the procedural backend
(``ClosedLoop.restore(..., switch_topology=True)``). It then advances both for a
fixed number of fits and compares, at every operation, SHA-256 digests of:

* each seat update (``{round}/{seat}.strategy``): root value, pooled action
  CFVs (opponent and chance reach), own-reach-weighted policy (the own
  realization masses), and the current, regret, average and innovation arrays
  after the update;
* each fit's policy targets (``{net}.target``: exact target and encoded scores);
* each Adam step's loss residual and gradients (``{net}.gradient``), and the
  Adam moments, step counters and weights after the step (``{net}.adam``).

After each fit it compares all ``metrics()`` evaluator outputs (current, deployed,
proposal, realization average) and TV fields exactly, and at the end the full
strategic state, both networks and both persistent Adam objects per network.
Q4 is a parity study here, not a convergence run.
"""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from closed_loop_cfr import ClosedLoop, Experiment
from closed_loop_graph import write_public_chart
from quadrant_persistent_parity import tensors


FIELDS = ('rounds', 'adam_steps', 'current', 'deployed', 'exact_proposal', 'exact_average',
          'current_mean_tv', 'current_max_tv', 'average_mean_tv', 'average_max_tv')


def digest(value):
    if torch.is_tensor(value):
        value = value.detach().numpy()
    array = np.ascontiguousarray(value)
    return sha256(repr((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def snapshot(run):
    return dict(state=run.state, current=run.current_net.state_dict(),
                deployed=run.average_net.state_dict(),
                optimizers={label: {k: o.state_dict() for k, o in pair.items()}
                            for label, pair in run.optimizers.items()})


def window(cfg, chart, fits, warm=None):
    records, mismatches = [], []
    counts = {}
    position = 0

    def record(label, *arrays):
        records.append((label, tuple(map(digest, arrays))))

    def compare(label, *arrays):
        nonlocal position
        kind = label.split('.')[-1]
        if position >= len(records):
            mismatches.append(dict(event=position, label=label, reason='extra event'))
            return
        want, hashes = records[position]
        actual = tuple(map(digest, arrays))
        if want != label or hashes != actual:
            mismatches.append(dict(event=position, expected=want, label=label,
                                   arrays=[i for i, (x, y) in enumerate(zip(hashes, actual)) if x != y]))
        counts[kind] = counts.get(kind, 0) + 1
        position += 1

    left = ClosedLoop(cfg, observe=record)
    write_public_chart(left.game, chart)
    right = ClosedLoop(replace(cfg, topology='procedural'), chart, observe=compare)
    if warm is not None:
        left.restore(warm)
        right.restore(warm, switch_topology=True)
    start = dict(rounds=left.rounds, fit=left.rounds // cfg.batch, adam_steps=left.adam_steps)
    rows, seconds = [], [0., 0.]
    for _ in range(fits):
        position = 0
        records.clear()
        clock = perf_counter()
        left.update()
        a = left.metrics()
        seconds[0] += perf_counter() - clock
        clock = perf_counter()
        right.update()
        b = right.metrics()
        seconds[1] += perf_counter() - clock
        if position != len(records):
            mismatches.append(dict(rounds=left.rounds, reason='event count', q3=len(records), q4=position))
        differing = [f for f in FIELDS if a[f] != b[f]]
        rows.append(dict({f: a[f] for f in FIELDS}, differing=differing,
                         max_difference=max((abs(a[f] - b[f]) for f in FIELDS), default=0.)))
        if mismatches or differing:
            break
    final = {}
    for name, (x, y) in {k: (snapshot(left)[k], snapshot(right)[k])
                         for k in ('state', 'current', 'deployed', 'optimizers')}.items():
        xs, ys = dict(tensors(x)), dict(tensors(y))
        final[name] = dict(tensors=len(xs), bitwise=xs.keys() == ys.keys() and all(
            torch.equal(xs[k], ys[k]) for k in xs))
    return dict(seed=cfg.seed, warm=None if warm is None else str(warm), start=start, fits=len(rows),
                end_rounds=left.rounds, compared_events=counts, mismatches=mismatches[:20],
                evaluator_rows_differing=sum(bool(r['differing']) for r in rows), final=final,
                bitwise=not mismatches and not any(r['differing'] for r in rows)
                and all(v['bitwise'] for v in final.values()),
                q3_seconds=seconds[0], q4_seconds=seconds[1], rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--fits', type=int, default=16)
    parser.add_argument('--warm', type=Path, help='Q3 boundary checkpoint; omit to start from initialization')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Experiment('ld6', args.seed, 'sparse', 128, adam='persistent')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = window(cfg, args.output.with_suffix('.chart.npz'), args.fits, args.warm)
    args.output.with_suffix('.chart.npz').unlink()
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main()
