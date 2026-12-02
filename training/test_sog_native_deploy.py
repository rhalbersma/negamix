"""Complete native deployment parity against the integrated hybrid. SPDX-License-Identifier: BSL-1.0."""

from pathlib import Path
import gzip
import unittest

import numpy as np
import torch

from sog_nnue_training import Actor, NativeActor
from sog_native_controller import CompiledSoG
from sog_native_deploy import NativeSoG

TRAINED = Path('results/sog-trained-nnue/seed-0/nnue-512.pt.gz')


class AuditedHybrid(CompiledSoG):
    def __init__(self, chart, predictor):
        super().__init__(chart, None, predictor=predictor)
        self.trace = []

    def solve(self, roots, entry, cap, hero, budget, seed, **kwargs):
        out = super().solve(roots, entry, cap, hero, budget, seed, **kwargs)
        self.trace.append((hero, self.chart.obs(roots[0]), [x.path for x in roots],
                           entry, cap, out.expanded))
        return out


class NativeDeploymentParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        from sog_nnue_training import LeducNNUEInputs
        from published_poker_tree import Leduc

        cls.inputs = LeducNNUEInputs(Leduc())

    def network(self, path):
        with gzip.open(path, 'rb') as ckpt:
            net = self.inputs.network()
            net.load_state_dict(torch.load(ckpt, weights_only=False)['net'])
        return self.inputs.solver(net).predictor

    def check_deploy(self, network, budget, seed):
        hybrid = AuditedHybrid(self.inputs.procedural, network)
        native = NativeSoG(network)
        expected, ref_work = hybrid.evaluate(budget, seed)
        actual, work, trace = native.evaluate(budget, seed, record=True)
        for a, b in zip(trace, hybrid.trace, strict=True):
            self.assertEqual(a[:3], b[:3])
            for x, y in zip(a[3:], b[3:], strict=True):
                np.testing.assert_array_equal(x, y)
        for key, value in vars(ref_work).items():
            self.assertEqual(value, getattr(work, key), key)
        np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))

    def test_complete_reach_cap_allocation_policy_and_work(self):
        for path in (TRAINED, TRAINED.parent.parent/'seed-42'/'nnue-512.pt.gz'):
            network = self.network(path)
            for seed in (0, 42):
                for budget in (0, 5, 33):
                    with self.subTest(path=path, seed=seed, budget=budget):
                        self.check_deploy(network, budget, seed)

    def test_actor_query_and_handoff(self):
        x = self.inputs
        from published_poker_tree import Leduc
        chart = Leduc()
        network = self.network(TRAINED)
        hybrid = Actor(chart, AuditedHybrid(x.procedural, network), x.forests, x.histories, x.rows)
        native = NativeActor(chart, NativeSoG(network), x.forests, x.histories, x.rows)
        for hero in (0, 1):
            o = chart.first
            reach = np.ones((len(chart.roots[o]), 2))
            cap = None
            for seed in (0, 42):
                a = hybrid.solve(o, reach, cap, hero, 33, seed, record=True)
                b = native.solve(o, reach, cap, hero, 33, seed, record=True)
                for k in (0, 4, 6, 7, 8, 9, 11, 12):
                    np.testing.assert_array_equal(a[k], b[k])
                roots = chart.roots[o]
                np.testing.assert_array_equal(a[2][roots], b[2][roots])
                child = chart.following[o][0]
                reach, cap = hybrid.handoff(a, child, hero)
                other_reach, other_cap = native.handoff(b, child, hero)
                np.testing.assert_array_equal(reach, other_reach)
                np.testing.assert_array_equal(cap, other_cap)
                o = child

    def test_budget_1000(self):
        self.check_deploy(self.network(TRAINED), 1000, 42)


if __name__ == '__main__':
    unittest.main()
