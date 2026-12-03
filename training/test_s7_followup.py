# SPDX-License-Identifier: BSL-1.0
"""S7 follow-up: the F2 candidate against `FrozenNetwork.reconstruct` and the F1 performance-difference split against
NashConv."""

import unittest
from pathlib import Path

import numpy as np

from native_search import load
from neural_boundary import BASES, CHECKPOINTS, FrozenNetwork
from decompose_deployed_loss import continuation_regions
from s7_followup import candidate, fade_weights, region_split
from search_diagnostics import Diagnostics

ns = load()
ROOT = Path(__file__).resolve().parent.parent


def setting(game, cut, checkpoint):
    net = FrozenNetwork(ROOT/checkpoint)
    local = ns.Local(game, cut)
    boundary = {b['observation']: b for b in ns.Search(game, 'procedural', cut, 'profile').info()['boundary']}
    return net, local, boundary


class CandidateTest(unittest.TestCase):
    def test_network_propagation_reproduces_reconstruct(self):
        net, local, boundary = setting('leduc', 'd2', BASES[('leduc', 0)])
        rows_of = [np.asarray(r['rows']) for r in local.rows()]
        rng = np.random.default_rng(2)
        for state, o in enumerate(boundary):
            q = dict(state=state, observation=o,
                     range0=rng.uniform(size=len(boundary[o]['channels0'])), range1=rng.uniform(size=len(boundary[o]['channels1'])))
            ref, v0, v1 = net.reconstruct(boundary, [q], rows_of)[0]
            mine, (w0, w1), _ = candidate(net, boundary, q, rows_of)
            np.testing.assert_array_equal(mine, ref)
            np.testing.assert_array_equal(w0, v0)
            np.testing.assert_array_equal(w1, v1)


class SplitTest(unittest.TestCase):
    def test_performance_difference_split_sums_to_nashconv(self):
        reference = np.load(ROOT/'results'/'native-search'/'reference'/'leduc.npz')['policy']
        diag = Diagnostics('leduc', reference)
        info = ns.Search('leduc', 'procedural', 'd2', 'profile').info()
        regions = continuation_regions(ns.game_info('leduc'), info)
        rng = np.random.default_rng(4)
        p = rng.dirichlet(np.ones(diag.width), len(diag.counts))
        for i, n in enumerate(diag.counts):
            p[i, n:] = 0.
        p /= p.sum(1, keepdims=True)
        split = region_split(ns, 'leduc', diag, p, np.asarray(info['active']), regions)
        self.assertAlmostEqual(split['total'], split['nashconv'], delta=1e-12)
        parts = sum(split['prefix_total']) + sum(sum(v) for v in split['states'].values())
        self.assertAlmostEqual(parts, split['total'], delta=1e-12)


class FadeTest(unittest.TestCase):
    def test_fade_weights_match_the_recurrence(self):
        w, acc = fade_weights(32), np.zeros(32)
        for t in range(1, 33):
            acc *= ((t - 1)/t)**5
            acc[t - 1] += 1.
        np.testing.assert_allclose(w, acc/acc.sum(), rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
