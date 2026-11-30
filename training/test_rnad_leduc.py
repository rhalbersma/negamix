"""Independent checks of exact shaped values and NeuRD. SPDX-License-Identifier: BSL-1.0."""
import unittest

import numpy as np
import torch

from neural_only import A, Game, chance
from rnad_leduc import full_behavior, infosets, log_policy, nerd_direction, regularized_values
from tabular_leduc import critic, tree_arrays


class LearningChecks(unittest.TestCase):
    def setUp(self):
        self.game = Game(16)
        self.tree = tree_arrays(self.game)
        self.deck = np.array([chance(board) for board in self.game.pub])
        rng = np.random.default_rng(72)
        _, legal = infosets(self.game)
        rows = rng.random((len(self.game.ids), 3, A)) * legal
        self.policy = full_behavior(self.game, rows / rows.sum(-1, keepdims=True))
        uniform = np.broadcast_to(legal / legal.sum(-1, keepdims=True), rows.shape)
        self.reference = log_policy(full_behavior(self.game, uniform))

    def test_alpha_zero_matches_independent_critic(self):
        g = self.game
        q, _, root = regularized_values(self.policy, self.policy, self.reference,
                                        *self.tree, g.term, self.deck, 0.)
        expected = critic(self.policy, *self.tree, g.term, self.deck)
        np.testing.assert_allclose(q, expected, atol=1e-12)
        x, y = g.realization(self.policy)
        self.assertAlmostEqual(root, x @ (g.matrix @ y) / 2, places=12)

    def test_shaped_value_matches_forward_reward_sum(self):
        g = self.game
        alpha = .2
        _, _, shaped = regularized_values(self.policy, self.policy, self.reference,
                                           *self.tree, g.term, self.deck, alpha)
        reach = np.ones((g.N, 3, 3))
        reward = 0.
        for h, children in enumerate(g.ch):
            if not children:
                reward += np.sum(reach[h] * g.term[h]) / 2
                continue
            actor = g.owner[h]
            for action, child in enumerate(children):
                if actor < 0:
                    reach[child] = reach[h]
                    continue
                prob = self.policy[h, :, action]
                reward0 = (2 * actor - 1) * alpha * (np.log(prob) - self.reference[h, :, action])
                shape = (3, 1) if actor == 0 else (1, 3)
                reach[child] = reach[h] * prob.reshape(shape)
                reward += np.sum(reach[child] * self.deck[h] * reward0.reshape(shape))
        self.assertAlmostEqual(reward, shaped, places=12)

    def test_categorical_payoffs_match_scalar_critic(self):
        from ataraxos_leduc import payoff_distributions

        g = self.game
        distributions = payoff_distributions(self.policy, *self.tree, g.term, self.deck)
        q = critic(self.policy, *self.tree, g.term, self.deck)
        expected = (self.policy * q).sum(-1)
        np.testing.assert_allclose(distributions[g.ids].sum(-1), 1., atol=1e-12)
        np.testing.assert_allclose(distributions @ (np.arange(-16, 17) / 2),
                                   expected, atol=1e-12)

    def test_neurd_logit_gradient_and_mask(self):
        logits = torch.tensor([[0., 1.99, -1.99, 0.]], requires_grad=True)
        legal = np.array([[True, True, True, False]])
        advantages = np.array([[.5, 2., -2., 1.]])
        direction = nerd_direction(logits.detach().numpy(), advantages, legal, .02)
        np.testing.assert_array_equal(direction, [[.5, 0., 0., 0.]])
        loss = -(torch.from_numpy(direction) * logits).sum()
        gradient, = torch.autograd.grad(loss, logits)
        np.testing.assert_array_equal(-gradient.numpy(), direction)


if __name__ == '__main__':
    unittest.main()
