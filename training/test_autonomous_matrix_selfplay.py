# SPDX-License-Identifier: BSL-1.0
import unittest

import numpy as np
import torch

from autonomous_matrix_selfplay import (
    GAMES, PolicyNNUE, PolicyTable, RealizedGame, learn, nashconv, probabilities, sampled_force,
)
from generic_leduc_games import load_game
from generic_neural_tree import best_responses


class SampledSelfPlayTest(unittest.TestCase):
    def test_importance_estimator_and_centering(self):
        # Exhaust the random action distribution in the test only.
        played = np.array([.125,.375,.5])
        reward = np.array([.25,-.25,1.])
        expected = sum(played[a]*sampled_force(np.array([a]),np.array([reward[a]]),played,.125)
                       for a in range(3))
        np.testing.assert_allclose(expected,reward-reward.mean(),atol=2e-16,rtol=0.)

    def test_realized_own_feedback(self):
        backend = RealizedGame(GAMES['pennies'])
        left,right = backend.play(np.array([[0.,1.],[1.,0.]]),np.random.default_rng(42),10)
        np.testing.assert_array_equal(left[0],np.ones(10))
        np.testing.assert_array_equal(right[0],np.zeros(10))
        np.testing.assert_array_equal(left[1],-np.ones(10))
        np.testing.assert_array_equal(right[1],-left[1])

    def test_observer_independence(self):
        a,b = [PolicyTable(np.array([[.4,-.3],[.2,-.5]])) for _ in range(2)]
        def noisy_observer(t,current,average):
            current[:],average[:] = np.inf,np.nan
            return -100.
        for learner,observer in ((a,noisy_observer),(b,lambda *args:None)):
            learn(learner,RealizedGame(GAMES['pennies']),np.random.default_rng(42),
                  32,128,.4,.02,'optimistic',observer)
        np.testing.assert_array_equal(a.logits(),b.logits())

    def test_network_dual_step_and_reference_evaluators(self):
        torch.set_num_threads(1)
        for game,payoff in GAMES.items():
            shape = (2,len(payoff))
            initial = np.random.default_rng(0).normal(size=shape)
            tabular = PolicyTable(initial)
            neural = PolicyNNUE(initial,30_000)
            args = (64,128,.4,.02,'optimistic',lambda *args:None)
            p = learn(tabular,RealizedGame(payoff),np.random.default_rng(42),*args)
            q = learn(neural,RealizedGame(payoff),np.random.default_rng(42),*args)
            np.testing.assert_allclose(tabular.logits(),neural.logits(),atol=2e-14,rtol=0.)
            np.testing.assert_allclose(p,q,atol=2e-14,rtol=0.)
            checkpoint, deployed = neural.average_checkpoint(q)
            restored = PolicyNNUE(initial,30_000)
            restored.net.load_state_dict(checkpoint)
            np.testing.assert_allclose(probabilities(restored.logits()),p,atol=2e-14,rtol=0.)
            tree = load_game(game)
            self.assertAlmostEqual(nashconv(payoff,*deployed)/2,best_responses(deployed,tree.data).sum()/2)
            if game=='perturbed':
                uniform = np.full((2,3),1/3)
                self.assertGreater(nashconv(payoff,*uniform)/2,.1)


if __name__=='__main__':
    unittest.main()
