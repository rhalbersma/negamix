"""Regression tests for the four-quadrant accuracy and topology gates. BSL-1.0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from closed_loop_cfr import Experiment
from four_quadrant_cfr import GAMES
from quadrant_endurance import assert_matrix_passes, passing_entry
from quadrant_matrix import gate
from quadrant_parity import audit


def setUpModule():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class QuadrantMatrixTests(unittest.TestCase):
    def test_gaussian_start_agrees_at_every_update(self):
        for game in GAMES:
            with self.subTest(game=game), TemporaryDirectory() as work:
                row = audit(Experiment(game, 42, 'sparse', 4), Path(work) / 'public.npz')
                self.assertEqual(row['checked_seat_updates'], 34)
                self.assertEqual(row['observed_events'], 52)

    def test_gate_records_temporary_success_and_later_loss(self):
        rows = [dict(rounds=t, deployed=score)
                for t, score in enumerate([8e-6, 9e-7, 7e-7, 6e-7, 1e-6, 8e-7])]
        first, worst = gate(rows, 1e-6, 3)
        self.assertEqual(first['rounds'], 3)
        self.assertEqual(worst, 1e-6)

    def test_first_sample_cannot_pass_sustained_gate(self):
        first, worst = gate([dict(rounds=17, deployed=0.)], 1e-6, 32)
        self.assertIsNone(first)
        self.assertIsNone(worst)

    def test_endurance_refuses_open_matrix(self):
        with self.assertRaisesRegex(ValueError, 'accuracy gate remains open for q1/pennies'):
            assert_matrix_passes({})

    def test_endurance_selects_only_passing_checkpoints(self):
        data = {'q3/pennies-0': {'latest_pass': False},
                'q3-512/pennies-0': {'latest_pass': True}}
        self.assertEqual(passing_entry(data, 'q3', 'pennies-0')[0], 'q3-512')
