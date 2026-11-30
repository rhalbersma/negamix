"""Check sampled deal conservation and the belief routing controls. BSL-1.0."""
import unittest

import numpy as np
import torch

from negamix_b import NegamixB, encode_public
from neural_only import Game, chance
from selfplay_mmd import sample_deals
from tabular_leduc import tree_arrays


class SelfPlayChecks(unittest.TestCase):
    def test_sampled_rank_pairs_are_conserved(self):
        game = Game(16)
        children, sizes, owner = tree_arrays(game)
        weights = np.array([chance(board) for board in game.pub])
        legal = np.arange(children.shape[1])[None, :] < sizes[:, None]
        policy = np.zeros((game.N, 3, children.shape[1]))
        policy[game.ids] = (legal[game.ids, None, :] / sizes[game.ids, None, None])
        def draw():
            return sample_deals(policy, children, sizes, owner, weights, 100_000,
                                np.random.default_rng(42))
        deals = draw()
        np.testing.assert_array_equal(deals, draw())
        self.assertEqual(deals[owner == -1].sum(), 100_000)
        self.assertEqual(deals[weights == 0].sum(), 0)
        for h in np.flatnonzero(sizes):
            np.testing.assert_array_equal(deals[h], deals[children[h, :sizes[h]]].sum(0))

    def test_sparse_vocabulary_and_detached_conditioning(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        features = encode_public(Game(16), enriched=True)
        model = NegamixB(len(features.vocabulary))
        self.assertEqual(set(features.indices.tolist()), set(range(len(features.vocabulary))))
        features = features.subset([0, 5, 10])
        joint = model(features, 'joint')
        detached = model(features, 'detached')
        torch.testing.assert_close(joint[0], detached[0])
        for branch, expected in ((joint, True), (detached, False)):
            gradient, = torch.autograd.grad(branch[0][:, :, 0].sum(), model.belief.weight,
                                            allow_unused=True)
            self.assertEqual(gradient is not None, expected)

    def test_residual_is_additive_and_starts_at_zero(self):
        torch.set_num_threads(1)
        public = encode_public(Game(16), enriched=True).subset([0, 20, 120])
        base = NegamixB(len(public.vocabulary))
        residual = NegamixB(len(public.vocabulary), policy_residual=True)
        extras = residual.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(extras.missing_keys, ['policy_residual.weight'])
        self.assertFalse(extras.unexpected_keys)
        self.assertEqual(residual.policy_residual.weight.numel(), 4096 * 18)
        torch.testing.assert_close(base(public)[0], residual(public)[0])
        with torch.no_grad():
            residual.policy_residual.weight[:, 0].fill_(.01)
        active = public.offsets[2::2] - public.offsets[:-2:2]
        torch.testing.assert_close(residual(public)[0][:, 0, 0] - base(public)[0][:, 0, 0],
                                   active.to(torch.float32) * .01)


if __name__ == '__main__':
    unittest.main()
