"""Offline LP-policy capacity checks. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural_only import A, Game
from neural_wide import Net


def lp_behavior(game, nash):
    targets = np.zeros((game.N, 3, A), dtype=np.float32)
    reaches = np.zeros((game.N, 3), dtype=np.float32)
    for seat, groups in enumerate(game.groups):
        for parent, starts, h in groups:
            parent_reach = np.maximum(0, nash[seat][parent:parent + 3])
            x = np.maximum(0, nash[seat][np.array(starts)[:, None] + np.arange(3)].T)
            totals = x.sum(1, keepdims=True)
            targets[h, :, :len(starts)] = np.divide(
                x, totals, out=np.full_like(x, 1 / len(starts)), where=totals > 1e-12)
            reaches[h] = parent_reach
    return targets, reaches


def sparse_features(game, encoding):
    columns = []
    keys = [dict() for _ in range(4)]
    for h in game.ids:
        street, seat, a, b, raise_size, bets, checks, board = game.s[h]
        combinations = [(street, board, seat), (a + b, 16 - max(a, b)),
                        (street, bets, checks, raise_size), (street, seat, a, b, board)]
        row = [column.setdefault(key, len(column)) for column, key in zip(keys, combinations)]
        columns.append(row)
    sizes = [len(column) for column in keys]
    ids = np.zeros((game.N, len(keys)), dtype=np.int64)
    ids[game.ids] = np.array(columns) + np.cumsum([0, *sizes[:-1]])
    if encoding == 'history':
        ids = np.zeros((game.N, 1), dtype=np.int64)
        ids[game.ids, 0] = np.arange(len(game.ids))
        sizes = [len(game.ids)]
    return torch.from_numpy(ids), sum(sizes)


class DiagnosticNet(Net):
    def __init__(self, width, depth, sparse_ids=None, cardinality=0, embedding_width=0):
        super().__init__(width)
        self.extra_layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 2))
        self.sparse_ids = sparse_ids
        if sparse_ids is not None:
            self.embedding = nn.Embedding(cardinality, embedding_width)
            self.h1 = nn.Linear(512 + embedding_width, width)

    def forward_histories(self, ids, features, mass, mask):
        return self.forward(features, mass, mask, ids)

    def forward(self, features, mass, mask, ids=None):
        z = self.ft(features).clamp(0, 1).flatten(1)
        if self.sparse_ids is not None:
            sparse = self.embedding(self.sparse_ids[ids]).mean(1).clamp(0, 1)
            z = torch.cat((z, sparse), dim=1)
        z = self.h2(self.h1(z).clamp(0, 1)).clamp(0, 1)
        for layer in self.extra_layers:
            z = layer(z).clamp(0, 1)
        scores = self.out(z)
        cfv = scores[:, 1:7].reshape(-1, 2, 3)
        cfv = cfv - (cfv * mass).sum((1, 2))[:, None, None] / 2
        logits = scores[:, 7:].reshape(-1, 3, A).masked_fill(~mask[:, None, :], -1e9)
        return scores[:, 0], cfv, logits


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    game = Game(16)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    targets, reach = map(torch.from_numpy, lp_behavior(game, nash))
    if args.encoding == 'dense' and args.depth == 2:
        model = Net(args.width)
        predict = None
    else:
        ids, cardinality = ((None, 0) if args.encoding == 'dense' else
                            sparse_features(game, args.encoding))
        model = DiagnosticNet(args.width, args.depth, ids, cardinality, args.embedding_width)
        predict = model.forward_histories
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    parameters = sum(p.numel() for p in model.parameters())
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'progress.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'ivey', 'nash_loss', 'parameters'])
        for epoch in range(args.epochs + 1):
            policy, _, features, mass, mask, _ = game.policy(model, predict)
            if epoch % args.report == 0 or epoch == args.epochs:
                metrics, _, _ = game.metrics(policy, nash, [])
                writer.writerow([epoch, metrics['ivey'], metrics['nash_loss'], parameters])
                stream.flush()
                print(epoch, metrics['ivey'], metrics['nash_loss'], parameters, flush=True)
                torch.save(model.state_dict(), args.output / f'epoch_{epoch}.pt')
            if epoch == args.epochs:
                break
            features, mass, mask = map(torch.from_numpy, (features, mass.astype('f'), mask))
            for _ in range(args.passes):
                for idx in np.array_split(rng.permutation(game.ids), 6):
                    inputs = features[idx], mass[idx], mask[idx]
                    _, _, logits = model(*inputs) if predict is None else predict(idx, *inputs)
                    ce = -(targets[idx] * logits.log_softmax(-1)).sum(-1)
                    # Zero own-reach LP entries have no conditional policy label.
                    weights = torch.where(reach[idx] > 1e-8,
                                          reach[idx].clamp_min(args.reach_floor), 0)
                    loss = (weights * ce).sum() / weights.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--encoding', choices=['dense', 'structured', 'history'], default='dense')
    parser.add_argument('--embedding-width', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--report', type=int, default=10)
    parser.add_argument('--passes', type=int, default=4)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--reach-floor', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
