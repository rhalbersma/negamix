"""Persistent-Adam fitting option of the closed-loop recurrence. BSL-1.0."""

import tempfile
from pathlib import Path
import unittest

import torch

from closed_loop_cfr import ClosedLoop, Experiment


def states(run):
    nets = [p.detach().clone() for net in (run.current_net, run.average_net) for p in net.parameters()]
    moments = [v.clone() for pair in run.optimizers.values() for o in pair.values()
               for s in o.state.values() for v in s.values() if torch.is_tensor(v)]
    return nets, moments, [x.copy() for x in run.state]


class PersistentAdam(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_resume_is_bitwise_identical(self):
        cfg = Experiment('pennies', 0, 'sparse', 16, adam='persistent')
        straight = ClosedLoop(cfg)
        for _ in range(4):
            straight.update()
        first = ClosedLoop(cfg)
        for _ in range(2):
            first.update()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'checkpoint.pt.gz'
            first.save(path, first.metrics())
            second = ClosedLoop(cfg)
            second.restore(path)
        for _ in range(2):
            second.update()
        a, b = states(straight), states(second)
        self.assertTrue(len(a[1]) > 0)
        for x, y in zip(a[0] + a[1], b[0] + b[1]):
            self.assertTrue(torch.equal(x, y))
        for x, y in zip(a[2], b[2]):
            self.assertTrue((x == y).all())

    def test_fresh_default_keeps_no_optimizer_state(self):
        run = ClosedLoop(Experiment('pennies', 0, 'sparse', 16))
        run.update()
        self.assertEqual(run.optimizers, {})


if __name__ == '__main__':
    unittest.main()
