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
  network-supplied behaviour that started the batch;
* optimizer diagnostics per fit and network (attached only while fitting, so the strategic recurrence and
  the trajectory are unchanged): gradient norms (first, last, max), Adam update norms per phase, first- and
  second-moment norms at the end of each phase, parameter displacement, and in policy space the intended
  correction (TV from the pre-fit policy to its target), the achieved displacement and the residual.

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
from generic_neural_tree import policy
from quadrant_endurance import MILESTONES, health
from quadrant_matrix import WINDOW


class Collector:
    """Optimizer statistics from ClosedLoop's observe hooks (read-only)."""

    def __init__(self, steps):
        self.steps, self.joint = steps, steps // 2
        self.data = {}

    def __call__(self, key, *values):
        label, _, event = key.rpartition('.')
        if event == 'target':
            self.data[label] = dict(grad=[], update=[0., 0.], update_max=0., moments={}, prev=None, k=0)
        elif event == 'gradient':
            g = float(torch.sqrt(sum((x.double()**2).sum() for x in values[1:] if x is not None)))
            self.data[label]['grad'].append(g)
        elif event == 'adam':
            d = self.data[label]
            params = [p.detach() for p in values[-len(self.params):]]
            flat = torch.cat([p.reshape(-1) for p in params]).double()
            if d['prev'] is not None:
                step = float((flat - d['prev']).norm())
                d['update'][0 if d['k'] < self.joint else 1] += step
                d['update_max'] = max(d['update_max'], step)
            d['prev'] = flat
            d['k'] += 1
            if d['k'] in (self.joint, self.steps):
                moments = values[:-len(self.params)]
                m = [x for i, x in enumerate(moments) if i % 3 == 1]
                v = [x for i, x in enumerate(moments) if i % 3 == 2]
                phase = 'full' if d['k'] == self.joint else 'sparse'
                d['moments'][phase] = dict(m=float(torch.sqrt(sum((x.double()**2).sum() for x in m))),
                                           sqrt_v=float(torch.sqrt(sum(x.double().sum() for x in v))))

    def summary(self, label):
        d = self.data[label]
        return dict(grad_first=d['grad'][0], grad_last=d['grad'][-1], grad_max=max(d['grad']),
                    update_full=d['update'][0], update_sparse=d['update'][1], update_max=d['update_max'],
                    moments=d['moments'])


def instrument(run, collector):
    """Attach the collector only while fitting (no strategy callback during the exact recurrence)."""
    original = run.fit

    def fit(net, target, label):
        collector.params = list(net.parameters())
        run.observe = collector
        try:
            original(net, target, label)
        finally:
            run.observe = None
    run.fit = fit


def snapshot(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()]).double().clone()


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
    collector = Collector(args.steps)
    instrument(run, collector)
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
            before = dict(current=(snapshot(run.current_net), behaviour),
                          deployed=(snapshot(run.average_net), run.read(run.average_net)))
            run.update()
            correction_mean, correction_max = distance(run.state[0], behaviour)
            targets = dict(current=run.state[0], deployed=policy(run.state[2], run.game.game.counts))
            optimizer = {}
            for label, net in (('current', run.current_net), ('deployed', run.average_net)):
                theta, p0 = before[label]
                p1 = run.read(net)
                optimizer[label] = dict(collector.summary(label),
                                        param_displacement=float((snapshot(net) - theta).norm()),
                                        intended_tv=distance(targets[label], p0),
                                        achieved_tv=distance(p1, p0), residual_tv=distance(p1, targets[label]))
            health_data = health(run)
            row = run.metrics()
            failed = any(health_data.get(k, {}).get('non_finite', 0) for k in ('current', 'deployed')) \
                or health_data['strategic_non_finite']
            recent.append(dict(current=row['current'], deployed=row['deployed']))
            row.update(health=health_data, correction_mean_tv=correction_mean, correction_max_tv=correction_max,
                       optimizer=optimizer,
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
