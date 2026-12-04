# SPDX-License-Identifier: BSL-1.0
import json
import unittest

import numpy as np

from calibration_native_teacher import NativePhaseBTeacher
from closed_loop_graph import MaterializedBackend
from cpp_backend import load
from four_quadrant_cfr import initial

try:
    load()
except ImportError:
    AVAILABLE = False
else:
    AVAILABLE = True


@unittest.skipUnless(AVAILABLE, 'native extension is required')
class NativeTeacherTest(unittest.TestCase):
    def test_exact_parity_and_resume(self):
        for name in ('pennies', 'kuhn', 'lp3', 'ld6'):
            base = MaterializedBackend(name)
            width = base.game.tree[-1]
            for schedule in ('pdcfr+', 'b', 'bh'):
                with self.subTest(game=name, optimizer=schedule):
                    uninterrupted = NativePhaseBTeacher(base, name, schedule)
                    split = NativePhaseBTeacher(base, name, schedule)
                    expected = initial(base.counts, width)
                    actual = tuple(array.copy() for array in expected)
                    uninterrupted.advance(expected, 0, 7)
                    split.advance(actual, 0, 3)
                    resumed = NativePhaseBTeacher(base, name, schedule)
                    resumed.restore(json.loads(json.dumps(split.snapshot())), 3)
                    resumed.advance(actual, 3, 7)
                    self.assertEqual(resumed.snapshot(), uninterrupted.snapshot())
                    for received, reference in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(received.view(np.uint64), reference.view(np.uint64))

                    if schedule == 'pdcfr+':
                        control = initial(base.counts, width)
                        base.advance(control, 0, 7)
                        for received, reference in zip(actual, control, strict=True):
                            np.testing.assert_array_equal(received.view(np.uint64), reference.view(np.uint64))
                    else:
                        reference = load().Game('leduc' if name == 'lp3' else name, 'materialized')
                        direct = initial(base.counts, width)
                        budget = load().PredictionBudget()
                        reference.advance_guarded(*direct, 7, budget, resumed.schedule)
                        self.assertEqual(budget.snapshot(), resumed.budget.snapshot())
                        for received, target in zip(actual, direct, strict=True):
                            np.testing.assert_array_equal(received.view(np.uint64), target.view(np.uint64))


@unittest.skipUnless(AVAILABLE, 'native extension is required')
class MeasuredNativeTeacherTest(unittest.TestCase):
    def test_kp3_and_kp13_work_observation_and_resume(self):
        for name in ('kuhn','kuhn13'):
            base = MaterializedBackend(name)
            width = base.game.tree[-1]
            for schedule in ('pdcfr+','b','bh'):
                with self.subTest(game=name, optimizer=schedule):
                    full = NativePhaseBTeacher(base,name,schedule,require_measured=True)
                    split = NativePhaseBTeacher(base,name,schedule,require_measured=True)
                    current = initial(base.counts,width)
                    expected = tuple(a.copy() for a in current)
                    full.advance(expected,0,9)
                    split.advance(current,0,4)
                    checkpoint = json.loads(json.dumps(split.snapshot()))
                    split = NativePhaseBTeacher(base,name,schedule,require_measured=True)
                    split.restore(checkpoint,4)
                    split.advance(current,4,9)
                    self.assertEqual(full.snapshot(),split.snapshot())
                    for a,b in zip(current,expected,strict=True):
                        np.testing.assert_array_equal(a.view(np.uint64),b.view(np.uint64))
                    work = split.work
                    self.assertEqual(work['history_visits'],work['passes']*len(base.game.tree[1]))
                    self.assertEqual(work['strategic_rows'],9*len(base.counts))
                    self.assertEqual(work['passes'],9*(4 if schedule=='pdcfr+' else 3))
                    self.assertEqual(work['candidate_reach_rows'],sum(work['candidate_attempts'])*len(base.counts))
                    observed = initial(base.counts,width)
                    if schedule != 'pdcfr+':
                        forbidden = NativePhaseBTeacher(base,name,schedule,require_measured=True)
                        before = forbidden.snapshot()
                        with self.assertRaises(ValueError):
                            forbidden.advance(observed,0,1, lambda *args: None)
                        self.assertEqual(forbidden.snapshot(),before)
                    else:
                        checked = NativePhaseBTeacher(base,name,schedule,require_measured=True)
                        hooks = []
                        checked.advance(observed,0,9,lambda t,s,v,q,w,state: hooks.append((t,s,q.shape,w.shape)))
                        self.assertEqual(len(hooks),18)
                        self.assertEqual(checked.snapshot(),split.snapshot())
                        for a,b in zip(observed,expected,strict=True):
                            np.testing.assert_array_equal(a.view(np.uint64),b.view(np.uint64))

    def test_identity_refuses_changed_parent_chance_and_utility(self):
        from types import SimpleNamespace
        from calibration_native_teacher import identity

        base = MaterializedBackend('kuhn')
        native = load().Game('kuhn','materialized')
        for index,name in ((3,'chance'),(4,'payoff'),(7,'parents')):
            with self.subTest(field=name):
                arrays = list(base.game.tree)
                altered = arrays[index].copy()
                altered.flat[-1] += 1
                arrays[index] = altered
                game = SimpleNamespace(tree=arrays,game=base.game.game)
                with self.assertRaisesRegex(ValueError,name):
                    identity(game,native,None)

    def test_measured_matches_reference_over_544_rounds(self):
        from calibration_native_teacher import SCHEDULES

        for game in ('kuhn','kuhn13'):
            base = MaterializedBackend(game)
            native = load().Game(game,'materialized')
            for mode,schedule in SCHEDULES.items():
                with self.subTest(game=game,mode=mode):
                    measured = NativePhaseBTeacher(base,game,mode,require_measured=True)
                    expected = initial(base.counts,base.game.tree[-1])
                    actual = tuple(value.copy() for value in expected)
                    budget = None if mode=='pdcfr+' else load().PredictionBudget()
                    start = 0
                    for end in (1,17,68,272,544):
                        if budget is None:
                            native.advance(*expected,start,end,schedule)
                        else:
                            native.advance_guarded(*expected,end-start,budget,schedule)
                        measured.advance(actual,start,end)
                        if budget is not None:
                            self.assertEqual(measured.budget.snapshot(),budget.snapshot())
                        for a,b in zip(actual,expected,strict=True):
                            np.testing.assert_array_equal(a.view(np.uint64),b.view(np.uint64))
                        start = end

    def test_candidate_work_counts_under_monotone_fallback(self):
        from negamix_teacher_work import KuhnTeacher

        rng = np.random.default_rng(42)
        for mode in (1,2):
            teacher = KuhnTeacher(3)
            for _ in range(500):
                state = (rng.dirichlet([1,1],size=12),rng.exponential(.2,(12,2)),
                         np.zeros((12,2)),np.zeros((12,2)))
                previous = (0.,20,20,[20,0,0] if mode==1 else [0,20,0],mode)
                try:
                    work,budget = teacher.advance(*state,20,21,mode,previous,None)
                except RuntimeError:
                    continue
                if work['candidate_attempts'] != [1,1,1]:
                    continue
                self.assertEqual(work['candidate_reach_rows'],36)
                self.assertEqual(work['candidate_policy_rows'],12)
                self.assertEqual(work['history_visits'],165)
                self.assertEqual(work['interventions'],1)
                self.assertEqual(budget[3][2],1)
                break
            else:
                self.fail(f'no tested warm-state fallback for mode {mode}')
