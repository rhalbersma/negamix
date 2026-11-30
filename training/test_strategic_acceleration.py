"""Regression tests for the complete-state strategic acceleration. BSL-1.0."""
import unittest

import numpy as np
from scipy.special import softmax

from spectral_control import kuhn_run
from strategic_acceleration import GameChart, Map, PUBLISHED, anderson, mmd, oracle


class StrategicAccelerationTest(unittest.TestCase):
    def test_anderson_secant_solves_affine_scalar_map(self):
        history = [(np.array([2.]), np.array([1.5])),
                   (np.array([1.5]), np.array([1.25]))]
        np.testing.assert_allclose(anderson(history, 1., 0.), [1.])
        np.testing.assert_allclose(anderson(history, .5, 0.), [1.125])

    def test_complete_state_matches_reference_kuhn(self):
        game = GameChart('kuhn')
        initial = np.random.default_rng(123).uniform(.15, .85, (4, 3))
        original = np.column_stack((1-initial.ravel(), initial.ravel()))
        state = np.r_[game.encode(original), game.initial]
        scores, policies, _ = kuhn_run(initial, np.full_like(initial, .5), *PUBLISHED, 20)
        for policy, score in zip(policies, scores):
            predicted = game.decode(state[:game.n])
            np.testing.assert_allclose(predicted[:, 1], policy.ravel(), atol=1e-14)
            self.assertAlmostEqual(game.exploit(game.realization(predicted)), score)
            state = mmd(state, game.gradient(predicted), PUBLISHED)

    def test_leduc_realization_matches_reference(self):
        game = GameChart('leduc')
        rng = np.random.default_rng(73)
        expected = softmax(np.where(game.legal, rng.normal(size=game.legal.shape), -np.inf),axis=-1)
        p = game.decode(game.encode(expected))
        np.testing.assert_allclose(p, expected)
        for found, reference in zip(game.realization(p), game.game.realization(game.full_policy(p))):
            np.testing.assert_allclose(found, reference, atol=1e-14)

    def test_quadratically_accurate_dense_whitening(self):
        _, report = oracle(GameChart('kuhn'))
        dense = report['variants']['dense']
        self.assertAlmostEqual(dense['condition'], 1., places=8)
        self.assertLess(dense['linearization_error'], 1e-12)
        self.assertLess(dense['radius'], .72)
        self.assertNotAlmostEqual(report['variants']['block']['condition'],
                                  report['variants']['infoset']['condition'])

    def test_online_basis_preserves_relative_inactive_gradients(self):
        chart = GameChart('leduc')
        chart.set_references(False)
        z = chart.encode(chart.face)
        state = np.tile(z,2)
        op = Map(chart,PUBLISHED)
        op.refresh(state)
        read, write = op.online_basis
        np.testing.assert_allclose(read@write,np.eye(len(read)))
        self.assertEqual(op.estimation_calls,2*len(read))
        self.assertTrue(np.all(np.isfinite(op(state))))

    def test_strict_inactive_logit_has_constant_drift(self):
        eta, alpha, gamma = PUBLISHED
        gap = .5
        drift = -gamma*eta*gap/(gamma+eta*alpha)
        state = np.array([-10., -10.-(1-gamma)*drift/gamma])
        np.testing.assert_allclose(mmd(state, np.array([-gap]), PUBLISHED)-state, drift)


if __name__ == '__main__':
    unittest.main()
