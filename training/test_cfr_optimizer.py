"""Independent CFR update and neural resume regressions. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import load
from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_cfr import advance as old_advance
from generic_neural_tree import policy
from nnue_cfr_optimizer import train


def matrix_fixture(benchmark):
    g = benchmark.game
    seats, children, owners, payoff = g.seats, g.data[0], g.data[1], g.data[4]
    first = np.flatnonzero(seats == 0)[0]
    second = np.flatnonzero(seats == 1)[0]
    action_counts = g.counts[[first, second]]
    assert owners[0] == 0 and not np.any(owners == -2)
    return payoff[children[children[0, :action_counts[0]], :action_counts[1]]]


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_paper_updates_on_matrix(self):
        benchmark = Benchmark('perturbed')
        matrix = matrix_fixture(benchmark)
        initial = np.array([[.2, .5, .3], [.4, .2, .4]])
        for name, cfg in SCHEDULES.items():
            anchored = state_from(initial)
            current = initial.copy()
            memory = .1 * initial
            average = np.zeros_like(initial)
            for t in range(1, 13):
                avg_before = current.copy()
                for s in (0, 1):
                    q = matrix @ current[1] if s == 0 else -matrix.T @ current[0]
                    advantage = q - current[s] @ q
                    positive = (1. if name == 'cfr+' else
                                (t-1)**cfg.alpha / ((t-1)**cfg.alpha+cfg.damping))
                    negative = 0. if t == 1 else .5
                    carry = np.where(memory[s] < 0., negative, positive) if name == 'dcfr' else positive
                    updated = carry * memory[s] + advantage
                    memory[s] = updated if name == 'dcfr' else updated.clip(0.)
                    scores = memory[s]
                    if name == 'pdcfr+':
                        scores = memory[s] * t**cfg.alpha / (t**cfg.alpha+1) + advantage
                    scores = scores.clip(0.)
                    current[s] = scores / scores.sum() if scores.sum() > 0 else 1/3
                average += t**cfg.gamma * avg_before
                advance(anchored, benchmark.tree, cfg, t-1, t)
                np.testing.assert_allclose(anchored[0], current, atol=1e-13)
                np.testing.assert_allclose(anchored[1], memory, atol=1e-13)
                np.testing.assert_allclose(anchored[2], average/t**cfg.gamma, atol=1e-13)

    def test_cfr_plus_agrees_with_archive_short_horizon(self):
        g = Benchmark('leduc')
        rng = np.random.default_rng(42)
        initial = policy(rng.uniform(size=(len(g.row_obs),g.width)), g.game.counts)
        state = state_from(initial)
        advance(state,g.tree,SCHEDULES['cfr+'],0,12)
        tiny = np.empty((1,1))
        r,a,*_ = old_advance(.1*initial,np.zeros_like(initial),g.tree,g.game.groups,tiny,tiny,
                              False,0,12,False,1.5,.5,1,42,0,0.,0.)
        np.testing.assert_allclose(state[1],r,atol=2e-13)
        np.testing.assert_allclose(policy(state[2],g.game.counts),policy(a,g.game.counts),atol=2e-13)

    def test_batched_recurrence_is_identical(self):
        g = Benchmark('kuhn')
        p = policy(np.ones((len(g.row_obs),g.width)),g.game.counts)
        for cfg in SCHEDULES.values():
            a,b = state_from(p),state_from(p)
            advance(a,g.tree,cfg,0,16,12,5)
            advance(b,g.tree,cfg,0,7,12,5)
            advance(b,g.tree,cfg,7,16,12,5)
            for x,y in zip(a,b):
                np.testing.assert_array_equal(x,y)

    def test_neural_predictive_state_and_resume(self):
        g = Benchmark('kuhn')
        cfg = dict(variant='D',width=64,init_bias=.08,seed=42,method='pdcfr+',
                   schedule=asdict(SCHEDULES['pdcfr+']))
        with TemporaryDirectory() as tmp, patch.object(g,'exact_policy',side_effect=AssertionError('LP')):
            a,b=[Path(tmp)/f'{x}.pt.gz' for x in ('a','b')]
            rows=[]
            train(g,cfg,12,a,rows.append)
            train(g,cfg,5,b,lambda _: None)
            train(g,cfg,12,b,lambda _: None,resume=True)
            for k,v in load(a)['net'].items():
                torch.testing.assert_close(v,load(b)['net'][k],rtol=0.,atol=0.)
            self.assertLess(max(r['current_policy_fit_tv'] for r in rows),2e-12)
            self.assertLess(max(r['regret_fit_max'] for r in rows),2e-12)


if __name__ == '__main__':
    unittest.main()
