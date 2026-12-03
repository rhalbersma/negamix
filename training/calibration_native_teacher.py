# SPDX-License-Identifier: BSL-1.0
"""Exact native moving teacher for the materialized Phase B learning loop."""
import numpy as np

from cpp_backend import load


SCHEDULES = {'pdcfr+': 'pdcfr+', 'b': 'b-pdcfr+', 'bh': 'bh-pdcfr+'}


class NativePhaseBTeacher:
    """Replace only the strategic update kernel; targets use the existing Python game."""

    def __init__(self, base, game, schedule):
        self.base = base
        self.game = base.game
        self.schedule = SCHEDULES[schedule]
        module = load()
        self.native = module.Game('leduc' if game == 'lp3' else game, 'materialized')
        native_info = self.native.info()
        for attr in ('groups', 'counts', 'seats'):
            if not np.array_equal(native_info[attr], getattr(base.game.game, attr)):
                raise ValueError(f'native teacher has incompatible information-set {attr}')
        self.budget_type = module.PredictionBudget if schedule != 'pdcfr+' else None
        self.budget = self.budget_type() if self.budget_type else None
        self.passes_per_round = 3 if self.budget is not None else base.passes_per_round
        self.rounds = 0

    def __getattr__(self, attr):
        return getattr(self.base, attr)

    def advance(self, state, start, end):
        if start != self.rounds or end < start:
            raise ValueError('native teacher clocks differ')
        if self.budget is None:
            self.native.advance(*state, start, end, self.schedule)
        else:
            self.native.advance_guarded(*state, end - start, self.budget, self.schedule)
        self.rounds = end

    def snapshot(self):
        return dict(schedule=self.schedule, rounds=self.rounds,
                    budget=list(self.budget.snapshot()) if self.budget is not None else None)

    def restore(self, snapshot, rounds):
        if snapshot['schedule'] != self.schedule or snapshot['rounds'] != rounds or rounds < 0:
            raise ValueError('teacher checkpoint does not match the strategic state')
        budget = snapshot['budget']
        if (budget is None) != (self.budget_type is None):
            raise ValueError('teacher checkpoint has an incompatible budget')
        if budget is not None:
            if list(budget[1:3]) != [rounds, rounds]:
                raise ValueError('guarded teacher requires synchronized clocks')
            self.budget = self.budget_type.restore(*budget)
        self.rounds = rounds


def attach(run, schedule):
    if (run.setup.phase != 'B' or run.setup.proposal_kind() != 'exact'
            or run.setup.freeze_teacher or run.cfg.topology != 'materialized'):
        raise ValueError('adapter requires the materialized exact-feedback Phase B loop')
    if run.rounds:
        raise ValueError('attach before training and restore the matching teacher checkpoint')
    run.backend = NativePhaseBTeacher(run.backend, run.cfg.game, schedule)
    return run.backend
