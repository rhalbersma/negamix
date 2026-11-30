"""Fit a one-hot history linear policy as an LP capacity control. BSL-1.0."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural_only import A, Game
from supervised_leduc import lp_behavior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = Game(16)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    targets, reach = (torch.from_numpy(a[game.ids]) for a in lp_behavior(game, nash))
    legal = torch.from_numpy(np.array([np.arange(A) < len(game.ch[h]) for h in game.ids]))
    model = nn.Embedding(len(game.ids), 3 * A)
    nn.init.zeros_(model.weight)
    idx = torch.arange(len(game.ids))
    optimizer = torch.optim.Adam(model.parameters(), lr=.12)
    weights = (reach > 1e-8).float()
    policy = np.zeros((game.N, 3, A))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'progress.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'ivey', 'nash_loss', 'parameters'])
        for step in range(args.iterations + 1):
            logits = model(idx).reshape(-1, 3, A).masked_fill(~legal[:, None, :], -1e9)
            if step % 100 == 0 or step == args.iterations:
                with torch.no_grad():
                    mixed = (.99999 * logits.softmax(-1).numpy()
                             + .00001 * legal[:, None, :].numpy() /
                             legal.sum(-1).numpy()[:, None, None])
                    policy[game.ids] = mixed / mixed.sum(axis=-1, keepdims=True)
                metrics, _, _ = game.metrics(policy, nash, [])
                writer.writerow([step, metrics['ivey'], metrics['nash_loss'], model.weight.numel()])
                stream.flush()
                print(step, metrics['ivey'], flush=True)
                torch.save(model.state_dict(), args.output / f'step_{step}.pt')
                if metrics['ivey'] < 1:
                    break
            if step == args.iterations:
                break
            loss = -(weights * (targets * logits.log_softmax(-1)).sum(-1)).sum() / weights.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == '__main__':
    main()
