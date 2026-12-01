"""Forks of NegamixNNUE closed-loop checkpoints (D1-D3, phase E). BSL-1.0."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from closed_loop_cfr import Experiment
from nnue_loop import NNUELoop, Setup, deployed_policy


def tensors_of(run):
    out = [torch.as_tensor(x) for x in run.state] + list(run.playing.state_dict().values())
    if run.current_net is not None:
        out += list(run.current_net.state_dict().values())
    for o in (run.fitter.full, run.fitter.sparse):
        for st in o.state_dict()['state'].values():
            out += [v for v in st.values() if torch.is_tensor(v)]
    return out


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


class Forks(unittest.TestCase):
    cfg = Experiment('kuhn13', 0, 'sparse', 128, adam='persistent')

    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.dir = Path(tempfile.mkdtemp())
        run = NNUELoop(self.cfg, Setup('D'))
        for _ in range(2):
            run.update()
        run.save(self.dir/'base.pt.gz', run.metrics())

    def continued(self, setup, fits=2, fork=True):
        run = NNUELoop(self.cfg, setup)
        run.restore(self.dir/'base.pt.gz', fork=fork)
        for _ in range(fits):
            run.update()
        return run

    def test_unchanged_fork_is_bitwise_resume(self):
        self.assertTrue(same(tensors_of(self.continued(Setup('D'), fork=False)),
                             tensors_of(self.continued(Setup('D'), fork=True))))

    def test_resume_refuses_changed_setup(self):
        with self.assertRaises(ValueError):
            self.continued(Setup('D', playing_steps=256), fork=False)

    def test_frozen_teacher_keeps_strategy_and_fits(self):
        run = NNUELoop(self.cfg, Setup('D'))
        run.restore(self.dir/'base.pt.gz')
        before = [x.copy() for x in run.state]
        steps = run.fitter.adam_steps
        frozen = self.continued(Setup('D', freeze_teacher=True))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(before, frozen.state)))
        self.assertEqual(frozen.rounds, run.rounds)
        self.assertEqual(frozen.fitter.adam_steps, steps + 2*128)
        self.assertEqual(frozen.schedule_rounds, run.rounds + 2*17)

    def test_double_steps(self):
        run = self.continued(Setup('D', playing_steps=256))
        self.assertEqual(run.fitter.adam_steps, 2*128 + 2*256)
        self.assertEqual(run.adam_steps, 4*128)          # the proposal network keeps its recipe

    def test_phase_e_behaviour_is_the_policy_head(self):
        run = NNUELoop(self.cfg, Setup('E'))
        run.restore(self.dir/'base.pt.gz', fork=True)
        self.assertIsNone(run.current_net)
        expected = deployed_policy(run.game, run.playing, 'learned')[0]
        calls = []
        advance = run.backend.advance
        def spy(state, *args, **kw):
            calls.append(state[0].copy())
            return advance(state, *args, **kw)
        run.backend.advance = spy
        run.update()
        np.testing.assert_array_equal(calls[0], expected)
        np.testing.assert_array_equal(run.snapshot.policy_target, run.state[0])

    def test_factorial_cells(self):
        """D-current: proposal net, current-iterate targets; X-*: no proposal (optimizer keeps its own p)."""
        d_cur = self.continued(Setup('D', target='current'))
        self.assertIsNotNone(d_cur.current_net)
        np.testing.assert_array_equal(d_cur.snapshot.policy_target, d_cur.state[0])
        exact = NNUELoop(self.cfg, Setup('D', proposal='exact'))
        exact.restore(self.dir/'base.pt.gz', fork=True)
        self.assertIsNone(exact.current_net)
        own = exact.state[0].copy()
        calls = []
        advance = exact.backend.advance
        def spy(state, *args, **kw):
            calls.append(state[0].copy())
            return advance(state, *args, **kw)
        exact.backend.advance = spy
        exact.update()
        np.testing.assert_array_equal(calls[0], own)
        self.assertEqual(exact.proposal_error['proposal_tv_max'], 0.)
        self.assertEqual(Setup('E').target_kind(), 'current')
        self.assertEqual(Setup('D').target_kind(), 'average')
        self.assertEqual(Setup('E').proposal_kind(), 'playing')


if __name__ == '__main__':
    unittest.main()
