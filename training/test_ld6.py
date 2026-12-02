"""LD6 rules, counts, independent LP reference and Q1/Q2 agreement. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from four_quadrant_cfr import exploit, parity, procedural
import ld6
from ld6 import FACES, OBSERVATION, PUBLIC, LD6Rules, actions, channel, seat
import ld6_reference as ref
from ld6_verify import agreement, profiles, reference_rows


GAME = REF = None


def setUpModule():
    global GAME, REF
    GAME = ld6.ld6()
    REF = ref.reference()


class RulesTests(unittest.TestCase):
    def test_reference_counts(self):
        children, owners, info, chance, payoff, _, _, parents, counts, seats, width = GAME.data
        phase = GAME.observations[GAME.groups[np.maximum(info, 0), 0], 0]
        self.assertEqual(len(owners), 352945)
        self.assertEqual(int(np.sum(owners == -2)), 16807)
        self.assertEqual(int(np.sum((owners >= 0) & (phase == 0))), 100842)
        self.assertEqual(int(np.sum((owners >= 0) & (phase == 1))), 117648)
        self.assertEqual(int(np.sum(owners == -1)), 117648)
        self.assertEqual(len(counts), 3240)
        self.assertEqual(np.bincount(seats).tolist(), [2292, 948])
        self.assertEqual([int(counts[seats == s].sum()) + 1 for s in (0, 1)], [3139, 1290])
        self.assertEqual(width, FACES)
        self.assertEqual(len(PUBLIC), 95)
        self.assertEqual(int(np.count_nonzero(children >= 0)), len(owners) - 1)

    def test_legal_actions_chance_and_payoffs(self):
        children, owners, info, chance, payoff, *_ = GAME.data
        counts = GAME.counts
        for h in np.flatnonzero(owners == -2):
            kids = children[h][children[h] >= 0]
            self.assertEqual(len(kids), FACES)
            self.assertAlmostEqual(float(np.sum(chance[kids] / chance[h])), 1., delta=1e-15)
        for i, (obs, ch) in enumerate(GAME.groups):
            public = PUBLIC[obs]
            self.assertEqual(counts[i], len(actions(public)))
            self.assertEqual(GAME.seats[i], seat(public))
            rolls = len(public) // 2 + 1 if len(public) % 2 == 0 else (len(public) + 1) // 2
            own = len(range(seat(public), rolls, 2))
            self.assertLess(ch, FACES ** own)
        self.assertEqual(set(np.unique(payoff[owners == -1])), {-1., 1.})
        self.assertTrue(np.all(payoff[owners != -1] == 0.))
        # Forced decisions: claim 6 can only be doubted; after claim 5 only 6 can be claimed.
        for public in PUBLIC:
            if public and len(public) % 2 == 1 and public[-1] == FACES:
                self.assertEqual(actions(public), ('doubt',))
            if len(public) % 2 == 0 and public and public[-2] == FACES - 1:
                self.assertEqual(actions(public), (FACES,))
        # The expected terminal mass agrees with the independent payoff matrix.
        terminal = owners == -1
        self.assertAlmostEqual(float(np.sum(chance[terminal] * payoff[terminal])),
                               float(REF[1].sum()), delta=1e-12)

    def test_explicit_histories(self):
        rules = LD6Rules()

        def play(rolls_and_moves):
            state = rules.root
            for move in rolls_and_moves:
                state = list(rules.edges(state))[move][1]
            return state

        # P0 rolls 4, claims 3 (slot 2), P1 doubts: claimant P0 wins.
        self.assertEqual(play([3, 2, 0]).payoff, 1.)
        # P0 rolls 2, claims 3, P1 doubts: claimant loses.
        self.assertEqual(play([1, 2, 0]).payoff, -1.)
        # P0 rolls 1, claims 1, P1 accepts and rolls 6, claims 6, P0 must doubt: P1 wins.
        end = play([0, 0, 1, 5, 4])
        self.assertEqual(end.actor, 0)
        self.assertEqual(len(list(rules.edges(end))), 1)
        self.assertEqual(play([0, 0, 1, 5, 4, 0]).payoff, -1.)
        # The responder's key never contains the claimant's roll.
        game = procedural('ld6')
        state = play([3, 2])
        self.assertEqual(state.cards, ((4,), ()))
        self.assertEqual(game.info_key(state), (OBSERVATION[(3,)], channel(())))


class ReferenceTests(unittest.TestCase):
    def test_lp_reference(self):
        game, A, x, y, summary = REF
        self.assertEqual(summary['nodes'], dict(roll=16807, claim=100842, response=117648,
                                                terminal=117648))
        self.assertEqual(summary['histories'], 352945)
        self.assertEqual(summary['infosets'], [2292, 948])
        self.assertEqual(summary['sequences'], [3139, 1290])
        self.assertEqual(summary['payoff_nonzeros'], 117648)
        np.testing.assert_allclose(summary['lp_values'], [11 / 30, -11 / 30], atol=1e-9, rtol=0)
        np.testing.assert_allclose(summary['best_responses'], [11 / 30, -11 / 30], atol=1e-9, rtol=0)
        self.assertLess(abs(summary['half_nashconv']), 1e-9)
        self.assertLess(max(summary['flow_residuals']), 1e-9)
        self.assertAlmostEqual(float(x @ (A @ y)), 11 / 30, delta=1e-9)

    def test_best_response_agreement(self):
        game, A, x, y, _ = REF
        rows = reference_rows(GAME, game)
        for name, p in profiles(GAME, game, x, y, rows):
            with self.subTest(profile=name):
                check = agreement(GAME, game, A, p, rows)
                self.assertLess(check['max_best_response_difference'], 1e-12)
                self.assertLess(check['exploit_difference'], 1e-12)
                self.assertLess(check['value_difference'], 1e-12)
                if name == 'lp':
                    self.assertLess(check['repository_exploit'], 1e-9)


class QuadrantTests(unittest.TestCase):
    def test_procedural_discovery_matches_materialized(self):
        implicit = procedural('ld6')
        mapping = np.array([implicit.indices[tuple(map(int, g))] for g in GAME.groups])
        self.assertEqual(sorted(mapping.tolist()), list(range(len(GAME.counts))))
        np.testing.assert_array_equal(implicit.groups[mapping], GAME.groups)
        np.testing.assert_array_equal(implicit.counts[mapping], GAME.counts)
        np.testing.assert_array_equal(implicit.seats[mapping], GAME.seats)
        parents = GAME.data[7]
        expected = np.array([(mapping[j] if j >= 0 else -1, a) for j, a in parents])
        np.testing.assert_array_equal(implicit.parent_seq[mapping], expected)
        owners, info = GAME.data[1], GAME.data[2]
        np.testing.assert_array_equal(implicit.occurrences[mapping],
                                      np.bincount(info[owners >= 0], minlength=len(GAME.counts)))

    def test_procedural_parity_is_bitwise(self):
        for method in ('cfr+', 'pdcfr+'):
            with self.subTest(method=method):
                for row in parity('ld6', method, 2)['checks']:
                    self.assertTrue(all(row['bitwise'].values()), row)
                    self.assertTrue(row['seat_values_bitwise'], row)


if __name__ == '__main__':
    unittest.main()
