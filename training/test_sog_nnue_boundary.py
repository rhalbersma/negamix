"""Exact-belief W64 native inference differential. SPDX-License-Identifier: BSL-1.0."""

from pathlib import Path
import unittest

import numpy as np
import torch

from sog_native_frontier import NativeFrontierSoG
from sog_nnue_boundary import load_nnue
from sog_procedural import ProceduralLeduc

CHECKPOINT = Path('results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz')


class AllocationTrace(NativeFrontierSoG):
    def evaluate(self, budget, seed):
        self.expanded = []
        return super().evaluate(budget, seed)

    def solve(self, *args):
        outcome = super().solve(*args)
        self.expanded.append(outcome.expanded)
        return outcome


class NNUEBoundaryParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.chart = ProceduralLeduc()
        cls.native, cls.reference = load_nnue(CHECKPOINT, cls.chart)

    def test_exact_factors_with_impossible_deals(self):
        random = np.random.default_rng(42)
        observations = random.permutation(len(self.chart.rows)).astype(np.int64)
        factors = random.random((len(observations), 2, 3))
        factors[::5, 0] = 0.
        factors[1::5, 1] = 0.
        factors[2::5] = 0.
        factors[3::5, :, 1:] = 0.
        x = self.native.infer_batch(observations, factors)
        y = self.reference.infer_batch(observations, factors)
        for actual, expected in zip(x, y, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-13)
        self.assertEqual(self.native.cache_fills, len(observations))
        self.native.infer_batch(observations, factors[:, ::-1].copy())
        self.assertEqual(self.native.cache_fills, len(observations))

    def test_continual_resolving(self):
        native = AllocationTrace(self.chart, None, predictor=self.native)
        reference = AllocationTrace(self.chart, None, predictor=self.reference)
        for seed in (0, 42):
            for budget in (0, 5, 17):
                with self.subTest(seed=seed, budget=budget):
                    p, work = native.evaluate(budget, seed)
                    q, other = reference.evaluate(budget, seed)
                    # Regret matching near zero amplifies inference round-off.
                    np.testing.assert_allclose(p, q, rtol=0., atol=1e-8)
                    for x, y in zip(native.expanded, reference.expanded, strict=True):
                        np.testing.assert_array_equal(x, y)
                    self.assertEqual(work, other)


if __name__ == '__main__':
    unittest.main()
