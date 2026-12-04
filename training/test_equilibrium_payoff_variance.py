# SPDX-License-Identifier: BSL-1.0
"""Checks for equilibrium payoff moments: probability mass, LP value, closed forms for MP/RPS."""
import unittest

import numpy as np

from equilibrium_payoff_variance import mia_moments, run


class Moments(unittest.TestCase):
    def check(self, r):
        self.assertAlmostEqual(r['total_probability'], 1., places=12)
        self.assertLess(r['value_error'], 1e-12)
        self.assertGreaterEqual(r['E_u2'], r['E_u'] ** 2)

    def test_matrix_games_closed_form(self):
        mp, rps = run('pennies'), run('rps')
        self.check(mp); self.check(rps)
        self.assertAlmostEqual(mp['sigma'], 1., places=12)           # u = +-1, E u = 0
        self.assertAlmostEqual(rps['sigma'], np.sqrt(2 / 3), places=12)  # P(u != 0) = 2/3 at uniform play

    def test_kp3_and_mia(self):
        self.check(run('kuhn'))
        m = mia_moments()
        self.check(m)
        self.assertAlmostEqual(m['profile_value_check'], m['lp_value'], places=12)


if __name__ == '__main__':
    unittest.main()
