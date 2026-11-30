"""Distill a fixed realization plan into a one-hot history linear policy. BSL-1.0."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural_only import A, Game
from supervised_leduc import lp_behavior


class HistoryPolicy(nn.Embedding):
    """One embedding lookup from the observed public history, with rank-specific logits."""

    def logits(self, ids, legal):
        return self(ids).reshape(-1, 3, A).masked_fill(~legal[:, None, :], -1e9)

    @torch.no_grad()
    def probabilities(self, ids, legal):
        actions = legal[:, None, :]
        mixed = .99999 * self.logits(ids, legal).softmax(-1) + .00001 * actions / actions.sum(-1, keepdim=True)
        return mixed.double() / mixed.double().sum(-1, keepdim=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--verify-weights', type=Path)
    parser.add_argument('--cfr-average', type=Path, help='Use CFR+ average policies as training labels')
    parser.add_argument('--iterations', type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = Game(16)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    legal = torch.from_numpy(np.array([np.arange(A) < len(game.ch[h]) for h in game.ids]))
    model = HistoryPolicy(len(game.ids), 3 * A)
    idx = torch.arange(len(game.ids))
    policy = np.zeros((game.N, 3, A))
    if args.verify_weights:
        with np.load(args.verify_weights) as data, torch.no_grad():
            model.weight.copy_(torch.from_numpy(data['logits']))
        policy[game.ids] = model.probabilities(idx, legal).numpy()
        metrics, _, _ = game.metrics(policy, nash, [])
        print(json.dumps(metrics))
        return
    teacher = nash
    if args.cfr_average:
        with np.load(args.cfr_average) as data:
            teacher = data['average_x'], data['average_y']
    targets, reach = (torch.from_numpy(a[game.ids]) for a in lp_behavior(game, teacher))
    nn.init.zeros_(model.weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=.12)
    weights = (reach > 1e-8).float()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'progress.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['step', 'ivey', 'nash_loss', 'parameters'])
        for step in range(args.iterations + 1):
            logits = model.logits(idx, legal)
            if step % 100 == 0 or step == args.iterations:
                policy[game.ids] = model.probabilities(idx, legal).numpy()
                metrics, _, _ = game.metrics(policy, nash, [])
                writer.writerow([step, metrics['ivey'], metrics['nash_loss'], model.weight.numel()])
                stream.flush()
                print(step, metrics['ivey'], flush=True)
                torch.save(model.state_dict(), args.output / f'step_{step}.pt')
                if metrics['ivey'] < 1 or step == args.iterations:
                    np.savez_compressed(args.output / 'weights.npz', logits=model.weight.detach().numpy())
                    break
            loss = -(weights * (targets * logits.log_softmax(-1)).sum(-1)).sum() / weights.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == '__main__':
    main()
