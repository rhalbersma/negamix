# SPDX-License-Identifier: BSL-1.0
"""Run the established Phase B–E recurrence with matched native P/B/BH work."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import negamix_cpp
import numpy as np
import torch

from nnue_loop import Experiment, NNUELoop, Setup
from nnue_safeguarded_teachers import SCHEDULES


class NativeTeacher:
    def __init__(self, game, schedule):
        self.game = negamix_cpp.Game(game, 'materialized')
        self.meta = self.game.info()
        self.schedule = schedule
        self.budget = negamix_cpp.PredictionBudget()
        self.exploit = self.game.exploit
        self.passes_per_round = 3

    def advance(self, state, begin, end):
        if self.schedule == 'pdcfr+':
            self.game.advance_reuse(*state, begin, end, self.schedule)
        else:
            self.game.advance_guarded(*state, end-begin, self.budget, self.schedule)


def run(game, phase, schedule, seed, fits, steps, save):
    setup = Setup(phase, playing_steps=steps, belief_input='factors' if game == 'ld6' else 'joint')
    cfg = Experiment(game, seed, 'sparse', steps, adam='persistent')
    loop = NNUELoop(cfg, setup)
    loop.backend = backend = NativeTeacher(game, schedule)
    np.testing.assert_array_equal(loop.game.game.groups, backend.meta['groups'])
    if phase == 'B':
        # The independent sequential teacher begins from the native uniform start.
        loop.state[0][:] = backend.game.policy(np.zeros_like(loop.state[0]))
    start, elapsed = perf_counter(), 0.
    for fit in range(fits+1):
        if fit:
            start = perf_counter()
            loop.update()
            elapsed += perf_counter()-start
        row = loop.metrics()
        row.update(phase=phase, game=game, schedule=schedule, seed=seed, end_to_end_updates=elapsed,
                   budget=None if schedule == 'pdcfr+' else backend.budget.checkpoint(),
                   history_visits=int(loop.rounds*backend.meta['histories']*3),
                   training_examples=int(len(loop.state[0])))
        print(json.dumps(row), flush=True)
    if save:
        stem = f'{game}-{phase}-{schedule}-{seed}'
        loop.save(save/f'{stem}.pt.gz', row)
        if schedule != 'pdcfr+':
            (save/f'{stem}.budget.json').write_text(json.dumps(backend.budget.checkpoint())+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', nargs='+', choices=('leduc', 'ld6'), default=('leduc', 'ld6'))
    parser.add_argument('--phases', nargs='+', choices=tuple('BCDE'), default=list('BCDE'))
    parser.add_argument('--fits', type=int, default=2)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for game in args.games:
        for phase in args.phases:
            for seed in (0, 42):
                for schedule in SCHEDULES:
                    run(game, phase, schedule, seed, args.fits, args.steps, args.save)


if __name__ == '__main__':
    main()
