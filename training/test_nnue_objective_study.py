# SPDX-License-Identifier: BSL-1.0
"""Check reduced policy normalization and objective routing."""
import unittest

import torch

from belief_bootstrap_game import Benchmark
from nnue_loop import Setup, snapshot_targets
from nnue_objective_study import SubsetFitter, model_for, objective_weights


class ObjectiveStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sog_coefficients(self):
        for arm, expected in (('BPV', (1., 1., 1.)), ('PV', (0., 1., 1.)),
                              ('PV20', (0., .05, 1.)), ('PV100', (0., .01, 1.))):
            row = objective_weights(arm)
            self.assertEqual((row['belief'], row['policy'], row['value']), expected)

    def test_public_sum_changes_only_policy_denominator(self):
        for name in ('pennies', 'kuhn'):
            game = Benchmark(name)
            legal = game.legal[game.row_obs].astype(float)
            setup = Setup('A')
            target = snapshot_targets(game, legal/legal.sum(axis=1, keepdims=True), setup=setup).tensors(game)
            model = model_for(game, 0)
            _, mean, _ = SubsetFitter(game, model, setup, 'PV20', 'mean').losses(target)
            loss, summed, _ = SubsetFitter(game, model, setup, 'PV20', 'public_sum').losses(target)
            torch.testing.assert_close(summed['policy'], mean['policy']*len(game.row_obs)/len(game.seat))
            self.assertEqual(summed['value'].item(), mean['value'].item())
            loss.backward()
            self.assertIsNone(model.belief.weight.grad)
            self.assertGreater(model.policy.weight.grad.norm().item(), 0.)
            self.assertGreater(model.value.weight.grad.norm().item(), 0.)


    def test_dyadic_bracket_encloses_original_rational_game(self):
        from mia import Turn, best_response_interval, states
        from mia_cfr import initial
        from mia_nnue_components import dyadic_security_bracket
        profiles = {}
        for key in states():
            turn = Turn(*key)
            p, d, *_ = initial(turn.throws, turn.claims)
            profiles[key] = (p, d[..., 0])
        lo, hi, radius = dyadic_security_bracket(profiles)
        a, b = best_response_interval(profiles, exact=True)
        self.assertLessEqual(lo, a)
        self.assertGreaterEqual(hi, b)
        self.assertLess(float(radius), 4e-9)


if __name__ == '__main__':
    unittest.main()
