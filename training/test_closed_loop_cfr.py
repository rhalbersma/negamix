"""Regression cases for policy feedback and warm resume. BSL-1.0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dataclasses import replace

import numpy as np
import torch

from cfr_optimizer import SCHEDULES, advance
from closed_loop_cfr import ClosedLoop, Experiment
from closed_loop_graph import write_public_chart
from four_quadrant_cfr import GAMES


def setUpModule():
    torch.set_num_threads(1)


class ClosedLoopTests(unittest.TestCase):
    def test_exact_arrays_persist_when_neural_behavior_is_inserted(self):
        for game in GAMES:
            with self.subTest(game=game):
                run = ClosedLoop(Experiment(game, 0, 'joint', 2))
                run.update()
                expected = tuple(v.copy() for v in run.state)
                fed_back = run.read(run.current_net)
                assert np.max(np.abs(fed_back - expected[0])) > 1e-8
                expected[0][:] = fed_back
                advance(expected, run.game.tree, SCHEDULES['pdcfr+'], 17, 34)
                with patch.object(run, 'fit'):
                    run.update()
                for left, right in zip(expected, run.state):
                    np.testing.assert_array_equal(left, right)

    def test_teacher_uses_its_own_policy_after_initialization(self):
        run = ClosedLoop(Experiment('kuhn', 42, 'teacher', 2))
        expected = tuple(v.copy() for v in run.state)
        advance(expected, run.game.tree, SCHEDULES['pdcfr+'], 0, 34)
        with patch.object(run, 'read', side_effect=AssertionError):
            run.update()
            run.update()
        for left, right in zip(expected, run.state):
            np.testing.assert_array_equal(left, right)

    def test_resume_reproduces_models_and_strategic_arrays(self):
        cfg = Experiment('kuhn', 42, 'sparse', 4)
        run = ClosedLoop(cfg)
        run.update()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            run.save(checkpoint, run.metrics())
            resumed = ClosedLoop(cfg)
            resumed.restore(checkpoint)
        run.update()
        resumed.update()
        for left, right in zip(run.state, resumed.state):
            np.testing.assert_array_equal(left, right)
        for label in ('current_net', 'average_net'):
            a = getattr(run, label)
            b = getattr(resumed, label)
            for x, y in zip(a.parameters(), b.parameters()):
                assert torch.equal(x, y)

    def test_topology_switch_matches_trainable_state(self):
        cfg = Experiment('leduc', 0, 'sparse', 4)
        left = ClosedLoop(cfg)
        left.update()
        with TemporaryDirectory() as directory:
            chart = Path(directory) / 'public.npz'
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            write_public_chart(left.game, chart)
            left.save(checkpoint, left.metrics())
            right = ClosedLoop(replace(cfg, topology='procedural'), chart)
            right.restore(checkpoint, switch_topology=True)
        assert not hasattr(right.game, 'tree')
        left.update()
        right.update()
        for a,b in zip(left.state, right.state):
            np.testing.assert_array_equal(a,b)
        for label in ('current_net', 'average_net'):
            a = getattr(left,label)
            b = getattr(right,label)
            for x,y in zip(a.parameters(),b.parameters()):
                assert torch.equal(x,y)
        assert abs(left.metrics()['deployed']-right.metrics()['deployed']) < 1e-14
