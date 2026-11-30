"""Architecture and information-boundary checks for Negamix B. BSL-1.0."""
import unittest

import torch

from negamix_b import NegamixB, encode_public
from neural_only import Game


class IntegratedBeliefs(unittest.TestCase):
    def test_parameter_budget_masks_and_gradient_paths(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        game = Game(16)
        public = encode_public(game)
        model = NegamixB()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_088_610)
        self.assertLessEqual(len(public.vocabulary), 4096)
        ids = [0, 5, 20, 200, 1000]
        subset = public.subset(ids)
        logits, value, cfv, posterior_log = model(subset)
        self.assertTrue((logits[~subset.legal[:, None, :].expand_as(logits)] == -1e9).all())
        self.assertTrue((posterior_log.exp()[~subset.valid_deals] == 0).all())
        torch.testing.assert_close(posterior_log.exp().sum(-1), torch.ones(len(ids)))
        with torch.no_grad():
            for actual, all_rows in zip((logits, value, cfv, posterior_log), model(public)):
                torch.testing.assert_close(actual, all_rows[ids])
        for strategic in (logits[:, :, 0].sum(), value.sum(), cfv.sum()):
            gradient, = torch.autograd.grad(strategic, model.belief.weight, retain_graph=True)
            self.assertGreater(gradient.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
