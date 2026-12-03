# SPDX-License-Identifier: BSL-1.0
"""Exact native moving teacher for the materialized Phase B learning loop."""
import hashlib
import importlib

import numpy as np

from cpp_backend import load


SCHEDULES = {'pdcfr+': 'pdcfr+', 'b': 'b-pdcfr+', 'bh': 'bh-pdcfr+'}
MODES = {'pdcfr+': 0, 'b': 1, 'bh': 2}
WORK = ('passes','history_visits','realization_rows','strategic_rows','candidate_policy_rows',
        'candidate_reach_rows','interventions')


def fingerprint(fields):
    result = hashlib.sha256()
    for name,value in sorted(fields.items()):
        dtype = '<f8' if value.dtype.kind=='f' else '<i8'
        encoded = np.ascontiguousarray(value,dtype=dtype)
        result.update(name.encode())
        result.update(np.asarray(encoded.shape,dtype='<i8').tobytes())
        result.update(encoded.tobytes())
    return result.hexdigest()


def identity(game, native, measured):
    names = ('children','owners','info','chance','payoff','seq','reps','parents','counts','seats')
    expected = dict(zip(names,game.tree[:len(names)],strict=True))
    expected['groups'] = game.game.groups
    native_fields = native.history_arrays()
    info = native.info()
    native_fields.update({key:info[key] for key in ('parents','counts','seats','groups')})
    for key in expected:
        if not np.array_equal(expected[key],native_fields[key]):
            raise ValueError(f'native teacher has incompatible {key}')
    if measured is not None:
        for key,value in measured.histories().items():
            if not np.array_equal(value,expected[key].ravel()):
                raise ValueError(f'measured teacher has incompatible {key}')
    return fingerprint(expected)


class NativePhaseBTeacher:
    """Replace only the strategic update kernel; targets use the existing Python game."""

    def __init__(self, base, game, schedule, require_measured=False):
        self.base = base
        self.game = base.game
        self.schedule = SCHEDULES[schedule]
        self.mode = MODES[schedule]
        module = load()
        self.native = module.Game('leduc' if game == 'lp3' else game, 'materialized')
        self.measured = None
        if game in ('kuhn','kuhn13'):
            try:
                work_module = importlib.import_module('negamix_teacher_work')
            except ImportError:
                if require_measured:
                    raise
            else:
                self.measured = work_module.KuhnTeacher(3 if game=='kuhn' else 13)
        if require_measured and self.measured is None:
            raise ValueError('measured materialized teacher required')
        self.game_fingerprint = identity(base.game,self.native,self.measured)
        info = self.native.info()
        width = info['width']
        weights = 1.+(np.arange(len(base.counts)*width).reshape(-1,width)%7)
        probe = self.native.policy(weights)
        reference = base.exploit(probe)
        values = [self.native.exploit(probe)]
        if self.measured is not None:
            values.append(self.measured.exploit(probe))
        self.attachment_error = max(abs(value-reference) for value in values)
        if self.attachment_error>1e-12:
            raise ValueError('fixed profile best-response mismatch')
        self.budget_type = module.PredictionBudget if schedule != 'pdcfr+' else None
        self.budget = self.budget_type() if self.budget_type else None
        self.rounds = 0
        self.work = dict.fromkeys(WORK,0) | dict(candidate_attempts=[0,0,0],candidate_peak_scratch_bytes=0)

    @property
    def passes_per_round(self):
        # The inherited loop multiplies this attribute after advance. The measured
        # pilot publishes the actual cumulative counters instead.
        return 0 if self.measured is not None else (3 if self.budget is not None else self.base.passes_per_round)

    def __getattr__(self, attr):
        return getattr(self.base, attr)

    def advance(self, state, start, end, observe=None):
        if start != self.rounds or end < start:
            raise ValueError('native teacher clocks differ')
        if self.budget is not None and observe is not None:
            raise ValueError('guarded teacher cannot emit seat observations')
        if self.measured is not None:
            callback = None
            if observe is not None:
                def callback(t, seat, root, q, weighted):
                    observe(t,seat,root,q,weighted,state)
            previous = tuple(self.budget.snapshot()) if self.budget is not None else ()
            counters, budget = self.measured.advance(*state,start,end,self.mode,previous,callback)
            if self.budget is not None:
                self.budget = self.budget_type.restore(*budget)
            for key in WORK:
                self.work[key] += counters[key]
            self.work['candidate_attempts'] = [a+b for a,b in
                                                zip(self.work['candidate_attempts'],counters['candidate_attempts'],strict=True)]
            self.work['candidate_peak_scratch_bytes'] = max(self.work['candidate_peak_scratch_bytes'],
                                                           counters['candidate_peak_scratch_bytes'])
        elif self.budget is not None:
            self.native.advance_guarded(*state,end-start,self.budget,self.schedule)
        elif observe is None:
            self.native.advance(*state,start,end,self.schedule)
        else:
            for t in range(start+1,end+1):
                for seat in (0,1):
                    root,q,weighted = self.native.seat_step(*state,t,seat,self.schedule)
                    observe(t,seat,root,q,weighted,state)
        self.rounds = end

    def snapshot(self):
        return dict(schedule=self.schedule, rounds=self.rounds, fingerprint=self.game_fingerprint,
                    measured=self.measured is not None, work=self.work,
                    budget=list(self.budget.snapshot()) if self.budget is not None else None)

    def restore(self, snapshot, rounds):
        if (snapshot['schedule'] != self.schedule or snapshot['rounds'] != rounds or rounds < 0
                or snapshot['fingerprint'] != self.game_fingerprint
                or snapshot['measured'] != (self.measured is not None)):
            raise ValueError('teacher checkpoint does not match the strategic state or backend')
        budget = snapshot['budget']
        if (budget is None) != (self.budget_type is None):
            raise ValueError('teacher checkpoint has an incompatible budget')
        if budget is not None:
            if list(budget[1:3]) != [rounds,rounds]:
                raise ValueError('guarded teacher requires synchronized clocks')
            self.budget = self.budget_type.restore(*budget)
        self.work = snapshot['work']
        self.rounds = rounds


def attach(run, schedule, require_measured=False):
    if (run.setup.phase != 'B' or run.setup.proposal_kind() != 'exact'
            or run.setup.freeze_teacher or run.cfg.topology != 'materialized'):
        raise ValueError('adapter requires the materialized exact-feedback Phase B loop')
    if run.rounds:
        raise ValueError('attach before training and restore the matching teacher checkpoint')
    run.backend = NativePhaseBTeacher(run.backend,run.cfg.game,schedule,require_measured=require_measured)
    return run.backend
