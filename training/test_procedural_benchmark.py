"""Procedural (Q4) targets and topology parity of the three-headed loop. BSL-1.0."""

from pathlib import Path
import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from procedural_benchmark import ProceduralBenchmark

CHARTS = Path(__file__).resolve().parent.parent/'results/four-quadrant-convergence/charts'


def random_policy(game, seed):
    rng = np.random.default_rng(seed)
    c = game.game.counts
    p = rng.random((len(c), game.width))*(np.arange(game.width)[None] < c[:, None])
    p[rng.random(p.shape) < .2] = 0.                     # some exact zeros (zero-reach subtrees)
    p[:, 0] += 1e-3*(c > 0)
    return p/p.sum(1, keepdims=True)


class ProceduralTargets(unittest.TestCase):
    def test_bitwise_targets_all_games(self):
        for name in ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc'):
            m, q = Benchmark(name), ProceduralBenchmark(name, CHARTS/f'{name}.npz')
            for attr in ('chance', 'parent', 'depth', 'prior', 'cfv_mask', 'legal', 'seat'):
                self.assertTrue(np.array_equal(getattr(m, attr), getattr(q, attr)), (name, attr))
            self.assertEqual(m.scale, q.scale)
            for seed in (0, 1):
                p = random_policy(m, seed)
                a, b = m.targets(p), q.targets(p)
                for field in ('joint', 'reachable', 'weight', 'value', 'cfv', 'conditional', 'opponent_mass'):
                    self.assertTrue(np.array_equal(getattr(a, field), getattr(b, field)), (name, seed, field))

    def test_topology_parity_of_the_three_headed_loop(self):
        from nnue_topology_parity import window
        from nnue_loop import Setup
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for phase in ('D', 'E'):
            report = window(None, 'kuhn13', 0, Setup(phase), CHARTS/'kuhn13.npz', 2, from_random=True)
            self.assertEqual(len(report), 2)
            for r in report:
                self.assertEqual(r['tensor_mismatches'], {})
                self.assertEqual(r['row_mismatches'], {})


if __name__ == '__main__':
    unittest.main()
