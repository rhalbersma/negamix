"""Resumable endurance continuation of a gated closed-loop run. BSL-1.0.

Same measurements as `quadrant_endurance.py` (Codex, PR #62): per-fit exact exploitability of the current
and deployed networks, row TV to the exact proposal and realisation average, rolling 32-fit maximum and 95th
percentile, accumulator and hidden-layer saturation, non-finite counts and RSS. Differences, required to
survive container restarts:

* the run continues from its own `checkpoint.pt.gz`, rewritten every `--snapshot-every` fits (with Adam
  moments under the persistent recipe), and the trace is truncated to the checkpoint on resume, so a
  restarted continuation is bitwise identical to an uninterrupted one;
* every milestone (10k, 31.6k, 100k, 316k, 1M rounds) is archived as `round-<rounds>.pt.gz`;
* the strategic correction magnitude is recorded per fit: the TV between the exact proposal and the
  network-supplied behaviour that started the batch.

The gate is checked by the caller from the source trace before the first continuation.
"""

from argparse import ArgumentParser
from collections import deque
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from closed_loop_cfr import ClosedLoop, Experiment, distance
from quadrant_endurance import MILESTONES, health
from quadrant_matrix import WINDOW


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='gated run directory (checkpoint.pt.gz, trace.jsonl)')
    parser.add_argument('output', type=Path)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--topology', default='materialized')
    parser.add_argument('--chart', type=Path)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--adam', default='persistent')
    parser.add_argument('--cap', type=int, choices=MILESTONES, required=True)
    parser.add_argument('--snapshot-every', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Experiment(args.game, args.seed, 'sparse', args.steps, topology=args.topology, adam=args.adam)
    run = ClosedLoop(cfg, args.chart)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, trace = out/'checkpoint.pt.gz', out/'trace.jsonl'
    if not checkpoint.exists():
        shutil.copy(args.source/'checkpoint.pt.gz', checkpoint)
        trace.write_text('')
    run.restore(checkpoint)
    rows = [json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r['rounds'] <= run.rounds]
    trace.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    source = [json.loads(l) for l in (args.source/'trace.jsonl').read_text().splitlines() if l.strip()]
    recent = deque([dict(current=r['current'], deployed=r['deployed']) for r in (source + rows)[-WINDOW:]],
                   maxlen=WINDOW)
    threshold = 1e-3 if args.game == 'leduc' else 1e-6
    milestones = [t for t in MILESTONES if run.rounds < t <= args.cap]
    fits = 0
    with trace.open('a', buffering=1) as stream:
        while milestones:
            behaviour = run.read(run.current_net)
            run.update()
            correction_mean, correction_max = distance(run.state[0], behaviour)
            health_data = health(run)
            row = run.metrics()
            failed = any(health_data.get(k, {}).get('non_finite', 0) for k in ('current', 'deployed')) \
                or health_data['strategic_non_finite']
            recent.append(dict(current=row['current'], deployed=row['deployed']))
            row.update(health=health_data, correction_mean_tv=correction_mean, correction_max_tv=correction_max,
                       exceeded_accuracy_gate=row['deployed'] >= threshold,
                       rolling={f: dict(max=max(x[f] for x in recent),
                                        p95=float(np.percentile([x[f] for x in recent], 95)))
                                for f in ('current', 'deployed')})
            print(json.dumps(row), file=stream)
            fits += 1
            reached = run.rounds >= milestones[0]
            if failed or reached or fits % args.snapshot_every == 0:
                run.save(checkpoint, row)
            if reached:
                shutil.copy(checkpoint, out/f'round-{milestones[0]}.pt.gz')
                milestones.pop(0)
            if failed:
                shutil.copy(checkpoint, out/f'non-finite-{run.rounds}.pt.gz')
                raise FloatingPointError(f'non-finite state at {run.rounds}, trajectory preserved')


if __name__ == '__main__':
    main()
