# SPDX-License-Identifier: BSL-1.0
"""Engine extension (cpp-ext, new pin): Mia turn rules. Independent tests, deterministic, seconds.

  * layout: rows, observations and channels of the perfect-recall turn; action counts (claims, reroll, forced
    challenge of the top claim);
  * chance and payoffs: roll probabilities (multiplicity / 36), and a turn whose only claim is Mia has value
    P(roll = Mia) - P(roll != Mia) for every policy;
  * counterfactual values: procedural = materialized = history brute force;
  * best responses: the engine's exact best responses equal an independent Bellman evaluation of the reduced turn
    (roller: maximize per throw and current roll; receiver: minimize per signal), for random strategies and
    continuations (perfect recall reduces to the controller's Markov roller);
  * whole game: native backward induction over the turn DAG brackets the game value: lower <= V <= upper.
Parity with the controller's own implementation: `mia_parity.py` (needs NEGAMIX_CONTROLLER_ROOT; tested below).
"""

import os
from pathlib import Path
import sys
import unittest

import numpy as np

import mia_parity as mp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_ext_cpp as ext
except ImportError:
    ext = None
FACES = (31, 32, 41, 42, 43, 51, 52, 53, 54, 61, 62, 63, 64, 65, 11, 22, 33, 44, 55, 66, 21)
Q = np.array([1. if f//10 == f % 10 else 2. for f in FACES])/36
# the controller's reduced LP equilibrium value to the first roller (research/calibration-controller mia.py, cash units)
CONTROLLER_VALUE = 0.2224503725673593


def challenge(previous, k):
    claim = np.arange(previous + 1, 21)
    return np.where(np.arange(21)[:, None] >= claim, 1., -1.)*np.where(claim == 20, 1., .5)


def reduced(rng, n, k):
    p = rng.dirichlet(np.ones(k + 1), size=(n, 21))
    p[n - 1, :, k] = 0.
    p /= p.sum(-1, keepdims=True)
    d = rng.random((n, k))
    d[:, -1] = 1.
    return p, d


def bellman_sender(c, n, d, cont):
    sign, k = challenge(c, 20 - c), 20 - c
    value = 0.
    for j in range(n - 1, -1, -1):
        options = d[j][None, :]*sign + (1 - d[j][None, :])*cont[j][None, :]
        best = options.max(1)
        if j + 1 < n:
            best = np.maximum(best, value)
        value = float(Q @ best)
    return value


def bellman_receiver(c, n, p, cont):
    sign, k = challenge(c, 20 - c), 20 - c
    total, carry = 0., 1.
    for j in range(n):
        mass = carry*Q[:, None]*p[j][:, :k]
        challenged = (mass*sign).sum(0)
        accepted = mass.sum(0)*cont[j]
        total += float(np.minimum(challenged[:-1], accepted[:-1]).sum() + challenged[-1])
        carry = float((carry*Q*p[j][:, k]).sum())
    return total


@unittest.skipIf(ext is None, 'build cpp-ext first')
class MiaTurn(unittest.TestCase):
    def test_layout(self):
        for c, n in ((19, 1), (15, 2), (10, 3), (-1, 3)):
            k = 20 - c
            info = ext.mia_turn(c, n, np.zeros((n, k))).info()
            sender = sum(21**(j + 1) for j in range(n))
            self.assertEqual(info['channels'], sender)
            seats, counts = info['seats'], info['counts']
            self.assertEqual(int((seats == 0).sum()), sender)
            self.assertEqual(int((seats == 1).sum()), n*k)
            self.assertEqual(info['observations'], n + n*k)
            self.assertEqual(int((counts[seats == 1] == 1).sum()), n)               # the top claim is challenged
            self.assertEqual(int((counts[seats == 0] == k + 1).sum()), sender - 21**n)  # reroll until the last throw

    def test_chance_and_payoffs(self):
        self.assertAlmostEqual(Q.sum(), 1., delta=1e-15)
        g = ext.mia_turn(19, 1, np.zeros((1, 1)))
        info = g.info()
        p = np.zeros((len(info['counts']), info['width']))
        p[:, 0] = 1.
        self.assertAlmostEqual(g.seat_values(p, 0)[0], Q[20] - (1 - Q[20]), delta=1e-15)

    def test_procedural_materialized_and_brute_force(self):
        rng = np.random.default_rng(2)
        cont = rng.normal(size=(2, 5))
        cont[:, -1] = 0.
        mat, proc = ext.mia_turn(15, 2, cont, 'materialized'), ext.mia_turn(15, 2, cont, 'procedural')
        info = mat.info()
        p = np.zeros((len(info['counts']), info['width']))
        for i, c in enumerate(info['counts']):
            p[i, :c] = rng.dirichlet(np.ones(c))
        for s in (0, 1):
            rm, qm = mat.seat_values(p, s)
            rp, qp = proc.seat_values(p, s)
            self.assertLess(np.abs(qm - qp).max(), 1e-13)
            self.assertLess(np.abs(qm - mat.brute_counterfactual_values(p, s)).max(), 1e-13)
            self.assertAlmostEqual(rm, rp, delta=1e-13)

    def test_best_responses_equal_independent_bellman(self):
        rng = np.random.default_rng(3)
        for c, n in ((18, 1), (15, 2), (12, 3)):
            k = 20 - c
            cont = np.c_[rng.normal(scale=.5, size=(n, k - 1)), np.zeros(n)]
            g = ext.mia_turn(c, n, cont)
            for _ in range(2):
                p, d = reduced(rng, n, k)
                b = g.best_responses(mp.tree_policy(g, p, d, k))
                self.assertAlmostEqual(b[0], bellman_sender(c, n, d, cont), delta=1e-13)
                self.assertAlmostEqual(-b[1], bellman_receiver(c, n, p, cont), delta=1e-13)

    def test_backward_induction_brackets_the_game_value(self):
        r = mp.native_equilibrium(16)
        self.assertLessEqual(r['lower'], r['upper'])
        self.assertLessEqual(r['lower'], CONTROLLER_VALUE + 1e-12)
        self.assertGreaterEqual(r['upper'], CONTROLLER_VALUE - 1e-12)


@unittest.skipIf(ext is None or not os.environ.get('NEGAMIX_CONTROLLER_ROOT'), 'needs the controller checkout')
class ControllerParity(unittest.TestCase):
    def test_intervals_and_values_match_the_controller(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'theirs.npz'
            subprocess.run([sys.executable, '-I', mp.__file__, '--side', 'theirs', os.environ['NEGAMIX_CONTROLLER_ROOT'],
                            str(out)], check=True)
            with np.load(out) as data:
                data = {k: data[k] for k in data.files}
        self.assertTrue(np.array_equal(data['probabilities'], Q))
        self.assertTrue(np.array_equal(data['challenge/-1'], challenge(-1, 21)))
        self.assertAlmostEqual(float(data['equilibrium/start'][0]), CONTROLLER_VALUE, delta=1e-15)
        for name, row in mp.compare(data).items():
            for k in ('upper_max_abs', 'lower_max_abs', 'value_max_abs'):
                self.assertLess(row[k], 1e-12, (name, k))


if __name__ == '__main__':
    unittest.main()
