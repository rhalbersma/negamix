# SPDX-License-Identifier: BSL-1.0
"""Mia turn-graph search and network adapter interface (mia_search.py). Deterministic, seconds.

  * full-depth limit: an invocation with depth=None at any turn reproduces the full backward pass's policy there
    bitwise, and the full deployment is mia_parity.native_equilibrium;
  * depth-limited with exact frontier values (every reachable turn is a direct successor, so depth 1 is the only
    proper depth limit and depth 2 is the full graph): an invocation of depth d whose frontier is valued by the full pass's
    own turn values reproduces that pass's policy at the invoked turn bitwise (frontier replacement by the values the
    deeper search would have computed);
  * the deployed profile's certified interval brackets the controller's game value (16 rounds);
  * network candidates are used only within tau of local exploitability; the network adapter reproduces the
    controller's interval and profile values for a decoded network profile (controller checkout needed).
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import mia_parity as mp
from mia_search import ExactValues, MiaGraphSearch, MiaNetwork, successors

CONTROLLER_VALUE = 0.2224503725673593
try:
    mp.ext()
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'build cpp-ext first')
class GraphSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = mp.native_equilibrium(8)

    def test_full_depth_reproduces_the_backward_pass(self):
        search = MiaGraphSearch(depth=None, iterations=8)
        for key in ((15, 2), (12, 3)):
            policy, record = search.invoke(key)
            self.assertTrue(np.array_equal(policy, self.full['policies'][key]))
            self.assertEqual(record['frontier'], 0)
        deployed = search.deploy()
        self.assertEqual((deployed['lower'], deployed['upper']), (self.full['lower'], self.full['upper']))

    def test_frontier_replacement_by_the_deeper_values_is_exact(self):
        values = ExactValues(self.full['values'])
        for depth in (1, 2):
            search = MiaGraphSearch(values, depth=depth, iterations=8)
            for key in ((10, 3), (12, 2)):
                policy, record = search.invoke(key)
                self.assertTrue(np.array_equal(policy, self.full['policies'][key]), (depth, key))
                # every turn reachable from a turn is a direct successor: depth 2 is already the full graph
                self.assertEqual(record['frontier'] > 0, depth == 1)
                inside, frontier = search.region(key)
                self.assertTrue(all(s in inside or s in frontier for k in inside for s in successors(k)))

    def test_deployment_brackets_the_game_value(self):
        r = MiaGraphSearch(ExactValues(self.full['values']), depth=1, iterations=16).deploy()
        self.assertLessEqual(r['lower'], CONTROLLER_VALUE + 1e-12)
        self.assertGreaterEqual(r['upper'], CONTROLLER_VALUE - 1e-12)
        self.assertEqual(r['invocations'], 61)


@unittest.skipUnless(AVAILABLE and os.environ.get('NEGAMIX_CONTROLLER_ROOT'), 'needs cpp-ext and the controller checkout')
class NetworkAdapter(unittest.TestCase):
    def test_exported_network_profile_matches_the_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'mia.npz'
            subprocess.run([sys.executable, '-I', str(Path(mp.__file__).with_name('mia_export.py')),
                            str(Path(os.environ['NEGAMIX_CONTROLLER_ROOT'])/'training'), '--random', '0', str(out)],
                           check=True, capture_output=True)
            for context in ('learned', 'own'):
                net = MiaNetwork(out, context)
                lower, upper, value = mp.interval(net.profile())
                self.assertAlmostEqual(lower[mp.START], float(net.data[f'{context}/interval'][0]), delta=1e-12)
                self.assertAlmostEqual(upper[mp.START], float(net.data[f'{context}/interval'][1]), delta=1e-12)
                ours = np.array([value[k] for k in mp.states()])
                self.assertLess(np.abs(ours - net.data[f'{context}/profile_values']).max(), 1e-12)
            net = MiaNetwork(out, 'own')
            search = MiaGraphSearch(net, depth=1, iterations=4, tau=1e9, network=net)    # every candidate accepted
            policy, record = search.invoke((15, 2))
            self.assertEqual(record['network'], record['turns'])
            search = MiaGraphSearch(net, depth=1, iterations=4, tau=-1., network=net)    # none accepted
            policy, record = search.invoke((15, 2))
            self.assertEqual(record['network'], 0)


if __name__ == '__main__':
    unittest.main()
