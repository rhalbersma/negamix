# SPDX-License-Identifier: BSL-1.0
"""Native nonintervention, topology, precision and disk-resume checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import negamix_cpp as native
except ImportError:
    native = None


def make(name, topology):
    game = native.Game(name, topology)
    info = game.info()
    shape = len(info['counts']), info['width']
    state = (game.policy(np.zeros(shape)), *(np.zeros(shape) for _ in range(3)))
    return game, state


@unittest.skipIf(native is None, 'build the native backend first')
class PredictionBudgetTests(unittest.TestCase):
    def assert_state_equal(self, expected, actual):
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))

    def test_nonintervention(self):
        names = ('pennies', 'pennies-biased', 'rps', 'rps-biased', 'perturbed',
                 'kuhn', 'kuhn13', 'leduc', 'ld6')
        variants = (('b-pdcfr+', 'pdcfr+', 0), ('bh-pdcfr+', 'h-pdcfr+', 1))
        for topology in ('materialized', 'procedural'):
            for name in names:
                for guarded, plain, preferred in variants:
                    with self.subTest(topology=topology, name=name, schedule=guarded):
                        game, baseline = make(name, topology)
                        guarded_game, actual = make(name, topology)
                        budget = native.PredictionBudget()
                        for t in (0, 1, 2, 8, 24):
                            start = budget.snapshot()[1]
                            game.advance(*baseline, start, t, plain)
                            guarded_game.advance_guarded(*actual, t-start, budget, guarded)
                            account, rt, at, selected, _ = budget.snapshot()
                            self.assertGreaterEqual(account, 0.)
                            self.assertEqual((rt, at, selected[preferred]), (t, t, t))
                            self.assert_state_equal(baseline, actual)

    def test_checkpoint_resume_with_distinct_clocks(self):
        for guarded in ('b-pdcfr+', 'bh-pdcfr+'):
            for topology in ('materialized', 'procedural'):
                with self.subTest(schedule=guarded, topology=topology), TemporaryDirectory() as tmp:
                    game, expected = make('leduc', topology)
                    _, actual = make('leduc', topology)
                    origin = (0., 17, 41, [0, 0, 0], 0)
                    one = native.PredictionBudget.restore(*origin)
                    two = native.PredictionBudget.restore(*origin)
                    game.advance_guarded(*expected, 100, one, guarded)
                    game.advance_guarded(*actual, 33, two, guarded)
                    account, rt, at, accepted, mode = two.snapshot()
                    checkpoint = Path(tmp) / 'budget.npz'
                    np.savez(checkpoint, *actual, account=account, rt=rt, at=at, accepted=accepted, mode=mode)
                    resumed_game = native.Game('leduc', topology)
                    with np.load(checkpoint) as stored:
                        resumed = tuple(stored[f'arr_{i}'] for i in range(4))
                        restored = native.PredictionBudget.restore(stored['account'].item(), stored['rt'].item(),
                                                                   stored['at'].item(), stored['accepted'].tolist(),
                                                                   stored['mode'].item())
                    resumed_game.advance_guarded(*resumed, 67, restored, guarded)
                    self.assertEqual(one.snapshot(), restored.snapshot())
                    self.assert_state_equal(expected, resumed)
                    self.assertEqual(tuple(restored.snapshot()[1:3]), (117, 141))

    def test_checkpoint_validation(self):
        with self.assertRaises(ValueError):
            native.PredictionBudget.restore(float('nan'), 2, 2, [0, 0, 0], 0)
        with self.assertRaises(ValueError):
            native.PredictionBudget.restore(0., 2, 2, [1, 1, 1], 1)
        game, state = make('pennies', 'materialized')
        budget = native.PredictionBudget()
        game.advance_guarded(*state, 1, budget, 'b-pdcfr+')
        with self.assertRaises(ValueError):
            game.advance_guarded(*state, 1, budget, 'bh-pdcfr+')

    def test_exact_reach_reuse_controls(self):
        for topology in ('materialized', 'procedural'):
            for name in ('pennies-biased', 'rps-biased', 'perturbed', 'kuhn', 'kuhn13', 'leduc', 'ld6'):
                for schedule in ('pdcfr+', 'h-pdcfr+'):
                    with self.subTest(topology=topology, name=name, schedule=schedule):
                        ordinary, expected = make(name, topology)
                        reused, actual = make(name, topology)
                        ordinary.advance(*expected, 0, 24, schedule, 17, 41)
                        reused.advance_reuse(*actual, 0, 24, schedule, 17, 41)
                        self.assert_state_equal(expected, actual)

    def test_precision_checkpoint_backward_compatibility(self):
        old = native.PredictionBudget.restore(0., 2, 2, [1, 0, 1], 1)
        self.assertEqual(tuple(old.checkpoint()[-2:]), (0, 0.))
        new = native.PredictionBudget.restore(0., 2, 2, [1, 0, 1], 1, 1, 1e-18)
        self.assertEqual(native.PredictionBudget.restore(*new.checkpoint()).checkpoint(), new.checkpoint())
