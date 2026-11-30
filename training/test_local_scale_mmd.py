"""Regression controls for local-scale MMD. SPDX-License-Identifier: BSL-1.0."""
from itertools import product
import unittest

import numpy as np

from local_scale_mmd import (COMMON, METHODS, Experiment, Frame, LocalRun,
                             advance_statistics, invariance, normalized_update,
                             probe_sq, scale_from_stats, scale_init)
from strategic_acceleration import GameChart


class LocalScaleMMDTest(unittest.TestCase):
    def test_trajectory_invariance_all_games(self):
        for name in ('perturbed','kuhn','leduc'):
            with self.subTest(game=name):
                data = invariance(GameChart(name),steps=70)
                for method in METHODS:
                    with self.subTest(method=method):
                        self.assertLess(max(data[method].values()),1e-7)

    def test_independently_rescaled_local_statistic_inputs(self):
        ex = Experiment(GameChart('kuhn'))
        rng = np.random.default_rng(48)
        g = rng.normal(size=len(ex.frame.rows))
        probes = rng.uniform(.2,2.,len(ex.B))
        scales = np.geomspace(.01,100.,len(ex.B))
        for method in METHODS:
            with self.subTest(method=method):
                r = scale_init(method,ex.B)
                h = probes if method.startswith('probe') else None
                a = advance_statistics(method,ex.frame,ex.B,r,g,h)
                b = advance_statistics(method,ex.frame,ex.B*scales,
                                       None if r is None else r*scales**2,
                                       g*scales[ex.frame.rows],None if h is None else h*scales**2)
                if a is not None:
                    np.testing.assert_allclose(a,b/scales**2)
                s = scale_from_stats(method,ex.B,a)
                t = scale_from_stats(method,ex.B*scales,b)
                np.testing.assert_allclose(s,t/scales)
                z,m = np.zeros_like(g),np.ones_like(g)
                np.testing.assert_allclose(
                    normalized_update(z,m,g,s,ex.frame.rows,COMMON[0]),
                    normalized_update(z,m,g*scales[ex.frame.rows],t,ex.frame.rows,COMMON[0]))

    def test_exact_expected_probe_block_norm(self):
        ex = Experiment(GameChart('perturbed'))
        K = np.arange(16,dtype=float).reshape(4,4)
        signs = np.array(list(product((-1.,1.),repeat=4)))
        actual = probe_sq(lambda x: K@x,np.zeros(4),ex.frame,signs)
        np.testing.assert_allclose(actual,ex.frame.row_sum(np.sum(K*K,axis=1)),rtol=1e-10)

    def test_zero_range_takes_anchor_update_without_force(self):
        z,m = np.array([100.]),np.array([10.])
        new,anchor = normalized_update(z,m,np.array([0.]),np.array([0.]),np.array([0]),(.2,.5,.1))
        np.testing.assert_allclose(new,[70.])
        np.testing.assert_allclose(anchor,[16.])

    def test_reused_decode_preserves_update_and_probe_stream(self):
        chart = GameChart('kuhn')
        ref = LocalRun(Experiment(chart),'probe4',COMMON[0],chart.neutral,9)
        cached = LocalRun(Experiment(chart),'probe4',COMMON[0],chart.neutral,9)
        for t in range(70):
            ref.advance(t)
            cached.advance(t,policy=cached.ex.frame.decode(cached.z))
        np.testing.assert_array_equal(cached.z,ref.z)
        np.testing.assert_array_equal(cached.m,ref.m)
        np.testing.assert_array_equal(cached.r,ref.r)
        self.assertEqual(cached.ex.calls,ref.ex.calls)

    def test_conditionally_fixed_face(self):
        chart = GameChart('leduc')
        frame = Frame(chart.support,chart.face)
        p = frame.decode(frame.encode(chart.face))
        np.testing.assert_allclose(p,chart.face,atol=1e-13)
        self.assertEqual(len(frame.rows),113)
        self.assertEqual(int(sum(Experiment(chart).trivial)),0)


if __name__=='__main__':
    unittest.main()
