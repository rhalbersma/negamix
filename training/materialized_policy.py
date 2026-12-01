"""Full-batch W64 regression of exact CFR average policies. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from math import cos, pi
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import policy_targets, public_policy
from four_quadrant_cfr import ALGORITHMS, GAMES, THRESHOLDS, exploit
from gradient_selfplay import Config, make_net


class Student:
    def __init__(self, game, seed, steps, lr, polish_steps):
        self.game = game
        self.net = make_net(game, Config(game=game.name, seed=seed, variant='public'), memory=False)
        self.steps = steps
        self.lr = lr
        self.polish_steps = polish_steps
        self.rows = game.row_obs, game.row_rank
        self.mask = torch.from_numpy(game.legal[game.row_obs])

    def fit(self, checkpoint, output):
        started = perf_counter()
        game = self.game
        with np.load(checkpoint) as saved:
            np.testing.assert_array_equal(saved['groups'], game.game.groups)
            np.testing.assert_array_equal(saved['counts'], game.game.counts)
            np.testing.assert_array_equal(saved['seats'], game.game.seats)
            target = saved['deployed']
            iteration = int(saved['iteration'])
        score_targets = torch.from_numpy(policy_targets(game, target)[self.rows])
        teacher_exploit = exploit(target, game.tree)
        # Reinitialize Adam moments for every target in both arms. Sequential
        # supervision carries forward exactly the fitted network weights.
        adam = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        total_steps = self.steps + self.polish_steps
        report = {0, 64, 256, 512, 1024, 2048, self.steps, total_steps}
        if self.polish_steps:
            report.update(self.steps + fraction*self.polish_steps//4 for fraction in (1, 2, 3))
            tokens = torch.from_numpy(game.tokens.ravel())
            token_mask = torch.zeros_like(self.net.transform.weight[:, :1])
            token_mask[tokens] = 1.
        evaluations = 0
        match = max(1e-6, .01 * teacher_exploit)

        def loss_and_output():
            out = self.net(game.features)
            error = (out.policy[self.rows] - score_targets)[self.mask]
            return error.square().mean(), out

        with (output / 'trace.jsonl').open('w', buffering=1) as log:
            for step in range(total_steps + 1):
                if step in report:
                    with torch.no_grad():
                        loss, out = loss_and_output()
                        strategy = public_policy(game, out)
                    evaluations += 1
                    tv = .5 * np.abs(strategy - target).sum(axis=1)
                    value = exploit(strategy, game.tree)
                    row = dict(step=step, teacher_iteration=iteration, teacher_exploit=teacher_exploit,
                               student_exploit=value, mean_tv=float(tv.mean()), max_tv=float(tv.max()),
                               score_mse=float(loss), seconds=perf_counter() - started,
                               neural_batches=step + evaluations,
                               neural_public_observations=(step + evaluations)*len(game.seat),
                               student_history_passes=3 * evaluations,
                               matched=(float(tv.max()) <= 1e-4 and abs(value-teacher_exploit) <= match),
                               teacher_evaluation_passes=3,
                               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
                    print(json.dumps(row), file=log)
                    if row['matched']:
                        break
                if step == total_steps:
                    break
                if step == self.steps:
                    # Each public-path token occurs in exactly one observation
                    # and perspective. Hold the shared features and head fixed.
                    self.net.requires_grad_(False)
                    self.net.transform.weight.requires_grad_(True)
                    adam = torch.optim.Adam([self.net.transform.weight], lr=.3 * self.lr)
                if step < self.steps:
                    phase = step / max(1, self.steps - 1)
                    lr = self.lr
                else:
                    phase = (step - self.steps) / max(1, self.polish_steps - 1)
                    lr = .3 * self.lr
                adam.param_groups[0]['lr'] = lr * .5 * (1. + cos(pi * phase))
                adam.zero_grad(set_to_none=True)
                loss, _ = loss_and_output()
                loss.backward()
                if step >= self.steps:
                    self.net.transform.weight.grad.mul_(token_mask)
                adam.step()
        self.net.requires_grad_(True)
        np.savez_compressed(output / 'policy.npz', strategy=strategy, teacher=target,
                            groups=game.game.groups, teacher_iteration=iteration)
        if checkpoint.stem == '1-ubb':
            with gzip.open(output / 'checkpoint.pt.gz', 'wb') as stream:
                torch.save(dict(weights=self.net.state_dict(), adam=adam.state_dict(),
                                teacher_iteration=iteration, strategy=strategy), stream)
        return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('stationary', 'sequential'))
    parser.add_argument('--game', choices=GAMES, default='leduc')
    parser.add_argument('--method', choices=ALGORITHMS, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=4096)
    parser.add_argument('--polish-steps', type=int, default=0)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--labels', choices=[label for label, _ in THRESHOLDS], nargs='+')
    args = parser.parse_args()
    if args.steps < 1 or args.polish_steps < 0:
        parser.error('steps must be positive')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    game = Benchmark(args.game)
    construction = perf_counter() - begin
    student = None
    outcome = []
    labels = args.labels or [label for label, _ in THRESHOLDS]
    for label in labels:
        target = args.teacher / (label + '.npz')
        if not target.is_file():
            raise FileNotFoundError(target)
        if student is None or args.stage == 'stationary':
            student = Student(game, args.seed, args.steps, args.lr, args.polish_steps)
        dest = args.output / label
        dest.mkdir(parents=True, exist_ok=True)
        row = dict(label=label, **student.fit(target, dest))
        outcome.append(row)
        print(args.method, args.stage, args.seed, label, row['teacher_exploit'],
              row['student_exploit'], row['max_tv'], flush=True)
    result = dict(stage=args.stage, game=args.game, method=args.method, seed=args.seed,
                  steps_per_target=args.steps, polish_steps=args.polish_steps, lr=args.lr, construction_seconds=construction,
                  total_seconds=perf_counter() - begin, targets=outcome)
    (args.output / 'run.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
