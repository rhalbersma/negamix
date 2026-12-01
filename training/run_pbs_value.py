"""DeepStack-style value network on Leduc round-2 situations: data, training and held-out evaluation.

SPDX-License-Identifier: BSL-1.0.

usage: python run_pbs_value.py --output DIR [--train 2000] [--widths 64 128 256]

Train: DeepStack random ranges (seed 1). Held out:
  deepstack   fresh random ranges (seed 2), same distribution;
  selfplay    ranges induced by the policies a PDCFR+ self-play learner actually plays
              (exact tabular trajectory, current iterates at log-spaced t), a distribution shift.
Metrics: per-hand conditional CFV error (MAE, max, range-weighted) and per-seat PBS-value error,
in pot-scale units (payoff / max |payoff|), at log-spaced Adam steps.
"""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pbs_value import Labeller, ValueNet, generate, metrics, to_tensors
from selfplay_game import Chart
from selfplay_train import Config, Learner

MARKS = (0, 100, 300, 1000, 3000, 10000, 30000)


def selfplay_policies(n=40):
    tab = Learner(Config(game='leduc', mode='tabular'))
    marks = set(np.unique(np.geomspace(1, 4096, n).astype(int)))
    out = []
    while tab.t < 4096:
        tab.iterate()
        if tab.t in marks:
            out.append(tab.p.copy())
    return out


def dataset(chart, path, **kw):
    if path.exists():
        return dict(np.load(path))
    tick = perf_counter()
    data = generate(chart, **kw)
    np.savez_compressed(path, **data)
    print(path.name, len(data['k']), 'labels in %.0fs' % (perf_counter() - tick), 'median gap %.1e' % np.median(data['gap']),
          flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train', type=int, default=2000)
    parser.add_argument('--widths', type=int, nargs='+', default=[64, 128, 256])
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    chart = Chart('leduc')
    situations = Labeller(chart).situations
    train = dataset(chart, args.output/'train.npz', n=args.train, seed=1)
    tests = dict(deepstack=dataset(chart, args.output/'test-deepstack.npz', n=200, seed=2),
                 selfplay=dataset(chart, args.output/'test-selfplay.npz', n=0, seed=3, source='policy',
                                  policies=selfplay_policies()))
    obs, r, y, mass = to_tensors(chart, train, situations)
    ok = mass > 0
    rows = []
    for width in args.widths:
        model = ValueNet(chart, width, args.seed)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        gen = torch.Generator().manual_seed(args.seed)
        done, clock = 0, 0.
        for mark in MARKS:
            tick = perf_counter()
            for _ in range(mark - done):
                idx = torch.randint(len(obs), (args.batch,), generator=gen)
                v, _ = model(obs[idx], r[idx])
                loss = ((v - y[idx])[ok[idx]]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            clock += perf_counter() - tick
            done = mark
            row = dict(width=width, steps=mark, seconds=clock, train=metrics(model, chart, train, situations),
                       **{k: metrics(model, chart, d, situations) for k, d in tests.items()})
            rows.append(row)
            print(width, mark, '%.0fs' % clock, ' '.join(f"{k}: hand {row[k]['hand_mae']:.1e} pbs {row[k]['pbs_mae']:.1e}"
                                                         for k in ('train', 'deepstack', 'selfplay')), flush=True)
        torch.save(dict(width=width, state=model.state_dict(), optimizer=opt.state_dict()),
                   args.output/f'value-W{width}.pt')
    with gzip.open(args.output/'value-training.jsonl.gz', 'wt') as s:
        for row in rows:
            s.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
