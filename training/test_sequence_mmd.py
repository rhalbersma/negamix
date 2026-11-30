"""Check the dilated prox against an independent constrained solve. BSL-1.0."""
import unittest

import numpy as np
from scipy.optimize import minimize

from sequence_mmd import proximal, regularizer, soft_reply
from tabular_leduc import realization


class DilatedProxChecks(unittest.TestCase):
    def test_child_values_enter_parent_and_match_constrained_optimum(self):
        rows = np.array([[3, 9, 12], [0, 3, 6]])
        reference = np.zeros(15)
        reference[3:6], reference[6:9] = .6, .4
        reference[9:12], reference[12:15] = .3, .7
        logs = np.log(np.maximum(reference, 1e-300))
        values = np.zeros(15)
        values[3:6], values[6:9] = .08, .2
        values[9:12], values[12:15] = .41, -.15
        alpha = .17
        policy, value = soft_reply(rows, values, logs, alpha)
        x = realization(rows, policy, 15)
        self.assertAlmostEqual(value, values @ x - alpha * regularizer(x, policy, logs))

        def objective(z):
            parent, _, first, second = z
            base = np.array([.6, .4, parent * .3, parent * .7])
            return -(np.array([.08, .2, .41, -.15]) @ z - alpha * np.sum(z * np.log(z / base)))

        result = minimize(objective, [.6, .4, .18, .42], method='SLSQP',
                          bounds=[(1e-8, 1)] * 4,
                          constraints=[dict(type='eq', fun=lambda z: [z[0]+z[1]-1, z[2]+z[3]-z[0]])],
                          options=dict(ftol=1e-13))
        self.assertTrue(result.success)
        np.testing.assert_allclose(x[[3, 6, 9, 12]], result.x, atol=1e-6)

    def test_leaf_prox_reduces_to_behavioral_closed_form(self):
        rows = np.array([[0, 3, 6]])
        p = np.r_[np.zeros(3), np.full(3, .2), np.full(3, .8)]
        magnet = np.r_[np.zeros(3), np.full(3, .65), np.full(3, .35)]
        g = np.r_[np.zeros(3), np.full(3, -.5), np.full(3, .6)]
        alpha, eta = .1, .3
        log_magnet = np.log(np.maximum(magnet, 1e-300))
        result = proximal(rows, p, g, log_magnet, alpha, eta)[3:].reshape(2, 3)
        expected = np.exp((np.log(p[3:]) + eta * (g[3:] + alpha * log_magnet[3:])) / (1 + eta * alpha))
        expected = expected.reshape(2, 3)
        np.testing.assert_allclose(result, expected / expected.sum(0))


if __name__ == '__main__':
    unittest.main()
