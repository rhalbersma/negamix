"""Small differential checks for the Leduc reproduction. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np
import torch

from generic_neural_tree import evaluate, forward
from published_poker_tree import Leduc, prefix_backup, profile_values, reach_prefix
from published_rebel_leduc import ReBeL
from published_sog_leduc import StudentOfGames, follow_reach, update_gadget
from sog_selfplay_leduc import CVPN, Learner
from sog_value_inference import decode


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.chart = Leduc()

    def test_paper_units_and_board_frontier(self):
        c = self.chart
        self.assertAlmostEqual(c.score(c.uniform), 2373.611111111111)
        boundaries = [o for o in c.breadth_first if c.second_round[o]
                      and not c.second_round[c.parent[o]]]
        self.assertEqual(len(boundaries), 15)
        self.assertEqual(len(c.breadth_first), len(c.nodes))

    def test_public_two_seat_backup_matches_exact_full_tree(self):
        c = self.chart
        tree = c.game.data
        root = c.first
        flags = np.ones(len(c.nodes), dtype=bool)
        x, y = reach_prefix(c.uniform, c.roots[root], c.descendants[root],
                            np.ones((len(c.roots[root]), 2)), flags, c.layout.observation, tree)
        v, q, m = prefix_backup(c.uniform, c.descendants[root], x, y, flags, c.layout.observation,
                                tree, profile_values(c.uniform, tree))
        reference = forward(c.uniform, tree)
        for seat in (0, 1):
            values, _ = evaluate(c.uniform, reference, tree, seat)
            active = c.game.seats == seat
            np.testing.assert_array_equal(q[active], values[active])
        np.testing.assert_array_equal(v[0], -v[1])
        self.assertTrue(np.all(m > 0.))

    def test_opt_out_and_mix_use_rival_type(self):
        hands = np.array([[0, 0], [1, 1], [2, 2]])
        roots = np.arange(3)
        base = np.ones((3, 2))
        base[:, 1] = [.1, .2, .4]
        values = np.array([[0., 0., 0.], [1., -1., 0.]])
        follow = np.full((3, 2), .5)
        update = update_gadget(np.zeros((3, 2)), follow, roots, hands, base,
                               np.ones(3), values, 0, np.zeros(3))
        np.testing.assert_array_equal(update[:, 0], [1., 0., .5])
        np.testing.assert_allclose(follow_reach(base, roots, hands, 0, update, .5)[:, 1],
                                   [.55, .1, .45])

    def test_frozen_cvpn_matches_torch_and_masks_actions(self):
        c = self.chart
        model = CVPN(len(c.nodes), 8)
        with torch.no_grad():
            model.head.weight.normal_(0, .1)
        o = c.first
        factors = np.array([[.2, .3, .5], [.5, .5, 0.]])
        n = c.game.counts[c.nodes[o, 0]]
        v, p = decode(model.frozen(), o, factors, n)
        target = model(torch.tensor([o]), torch.from_numpy(factors)).detach()
        np.testing.assert_allclose(v.ravel(), target[0, :6], rtol=0., atol=1e-14)
        prior = target[:, 6:].reshape(3, 3)[:, :n].softmax(-1)
        np.testing.assert_allclose(p[:, :n], prior, rtol=0., atol=1e-14)
        np.testing.assert_array_equal(p[:, n:], 0.)

    def test_seeded_sog_preserves_public_closure_and_reproduces(self):
        c = self.chart
        agent = StudentOfGames(c, c.uniform)
        x, a = agent.evaluate(8, 42)
        y, b = agent.evaluate(8, 42)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_allclose(x.sum(1), 1., atol=1e-15, rtol=0.)
        self.assertEqual(a, b)
        self.assertEqual(a.resolves, 2*len(c.nodes))

    def test_zero_search_uses_public_neural_prior(self):
        c = self.chart
        net = CVPN(len(c.nodes), 8)
        agent = StudentOfGames(c, c.uniform, model=net.frozen())
        p, work = agent.evaluate(0, 42)
        np.testing.assert_array_equal(p, c.uniform)
        self.assertEqual(work.resolves, 0)
        self.assertEqual(work.queries, len(c.nodes))

    def test_training_uses_actor_queries_and_policy_targets(self):
        c = self.chart
        run = Learner(c, 42, lr=.001, batch=8, steps=1, width=8, teacher_rounds=4, caps='iterate')
        initial_head = run.net.head.weight.detach().clone()
        run.episode(8)
        self.assertGreater(run.training.teacher_rounds, 0)
        self.assertEqual(run.training.steps, 1)
        self.assertFalse(torch.equal(initial_head, run.net.head.weight))
        self.assertGreater(len(run.policies), 0)

    def test_rebel_deployment_realization_mixture_is_legal(self):
        c = self.chart
        probe = ReBeL(c)
        mix, static, targets, scores, work = probe.evaluate(2)
        np.testing.assert_allclose(mix.sum(1), 1., atol=1e-14)
        np.testing.assert_allclose(static.sum(1), 1., atol=1e-14)
        self.assertEqual(work.child_solves, (2+1)*15)
        self.assertEqual(len(scores), 2)
        self.assertTrue(np.isfinite(targets).all())


if __name__ == '__main__':
    unittest.main()
