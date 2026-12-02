# SPDX-License-Identifier: BSL-1.0
"""Rule, flow, certificate, and optimizer regressions for Mia."""
from fractions import Fraction
import unittest

import numpy as np

from mia import (MULTIPLICITIES, RANKS, START, Turn, best_response_interval,
                 best_sender, equilibrium, profile_value, states)
from mia_cfr import advance, initial, readout, sender_flow, sender_q


class MiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values, cls.profiles, cls.work = equilibrium()

    def test_rules_and_counts(self):
        self.assertEqual(MULTIPLICITIES.count(1), 6)
        self.assertEqual(sum(MULTIPLICITIES), 36)
        self.assertEqual(len(states()), 61)
        self.assertEqual(RANKS[-1], 21)
        turn = Turn(*START)
        payoff = turn.challenge()
        self.assertEqual(payoff[-1, -1], 1.)
        self.assertEqual(payoff[-2, -1], -1.)
        self.assertEqual(payoff[0, 0], .5)
        self.assertEqual(payoff[0, 1], -.5)
        self.assertEqual(turn.counting()['variables'], 1428)

    def test_mia_only_has_closed_form(self):
        for n in (1, 2, 3):
            target = 1-2*Fraction(17, 18)**n
            self.assertAlmostEqual(self.values[(19, n)], float(target), places=13)
            _, receiver = self.profiles[19, n]
            np.testing.assert_array_equal(receiver, np.ones((n, 1)))

    def test_independent_rational_certificate(self):
        lo, hi = best_response_interval(self.profiles, exact=True)
        self.assertIsInstance(lo, Fraction)
        self.assertIsInstance(hi, Fraction)
        self.assertLess(float(hi-lo), 1e-12)
        self.assertLess(abs(float((hi+lo)/2)-profile_value(self.profiles)), 1e-12)

    def test_discard_transition_uses_fresh_dice(self):
        turn = Turn(18, 2)
        sender, receiver, *_ = initial(turn.throws, turn.claims)
        sender[0] = 0.
        sender[0, 0, -1] = 1.
        sender[0, 1:, 0] = 1.
        flux, _, signals = sender_flow(sender, turn.challenge(), turn.chance)
        np.testing.assert_allclose(flux[1].sum(axis=1), turn.chance[0]*turn.chance)
        self.assertAlmostEqual(signals.sum(), 1.)
        cont = turn.continuation(self.values)
        values = sender_q(sender, receiver, turn.challenge(), cont, turn.chance)
        expected = np.sum(values[1]*sender[1]*turn.chance[:, None])
        np.testing.assert_allclose(values[0, :, -1], expected)
        self.assertGreaterEqual(best_sender(turn, receiver[:, :, 0], cont, turn.chance), expected)

    def test_guarded_equilibrium_controls(self):
        turn = Turn(*START)
        for plain, budgeted in ((2, 4), (3, 5)):
            a = initial(turn.throws, turn.claims)
            b = initial(turn.throws, turn.claims)
            ca = np.zeros(3, dtype=np.int64)
            cb = np.zeros(3, dtype=np.int64)
            args = turn.challenge(), turn.continuation(self.values), turn.chance
            advance(a, *args, 0, 64, plain, 0., ca, np.zeros(2))
            account = advance(b, *args, 0, 64, budgeted, 0., cb, np.zeros(2))
            self.assertGreaterEqual(account, 0.)
            self.assertEqual(cb[budgeted-4], 64)
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
            self.assertAlmostEqual(readout(b, True)[0].sum(axis=2).max(), 1.)
