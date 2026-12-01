"""Regression cases for exhaustive CFR and policy-only supervision. BSL-1.0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import ALGORITHMS, GAMES, initial, materialized, parity, save
from materialized_policy import Student


def setUpModule():
    torch.set_num_threads(1)


class QuadrantTests(unittest.TestCase):
    def test_reverse_procedural_order_matches_explicit_ladder(self):
        for game in GAMES:
            for method in ALGORITHMS:
                with self.subTest(game=game, method=method):
                    rows = parity(game, method, 8)['checks']
                    for row in rows:
                        self.assertLessEqual(max(row['max_errors'].values()), 1e-12)
                        np.testing.assert_allclose(row['seat_values_q1'], row['seat_values_q2'],
                                                   atol=1e-13, rtol=0.)

    def test_q1_checkpoint_resumes_exact_strategic_state(self):
        game = materialized('leduc')
        for method in ALGORITHMS:
            before = initial(game.counts, game.data[-1])
            run = initial(game.counts, game.data[-1])
            np.testing.assert_array_equal(run[1], 0.)
            schedule = SCHEDULES[method]
            advance(run, game.data, schedule, 0, 64)
            advance(before, game.data, schedule, 0, 17)
            with TemporaryDirectory() as directory:
                dest = Path(directory) / 'state.npz'
                save(dest, game, before, 17, method)
                with np.load(dest) as data:
                    restarted = tuple(data[key] for key in ('current', 'regret', 'average', 'innovation'))
                    round_ = int(data['iteration'])
            advance(restarted, game.data, schedule, round_, 64)
            for x, y in zip(restarted, run):
                np.testing.assert_array_equal(x, y)

    def test_q3_has_no_strategic_memory_and_keeps_teacher_fixed(self):
        game = Benchmark('kuhn')
        state = initial(game.game.counts, game.tree[-1])
        advance(state, game.tree, SCHEDULES['pdcfr+'], 0, 17)
        student = Student(game, 0, 4, .001, 4)
        self.assertIsNone(student.net.regret)
        self.assertIsNone(student.net.average)
        self.assertIsNone(student.net.value)
        self.assertIsNone(student.net.cfv)
        self.assertIsNone(student.net.belief)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / 'teacher.npz'
            save(path, game.game, state, 17, 'pdcfr+')
            before = path.read_bytes()
            summary = student.fit(path, output)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(summary['teacher_iteration'], 17)
            self.assertEqual(summary['step'], 8)
            self.assertEqual(summary['teacher_evaluation_passes'], 3)
