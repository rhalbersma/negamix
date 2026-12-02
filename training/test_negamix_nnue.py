"""NegamixNNUE contracts. BSL-1.0."""

import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from negamix_nnue import NegamixNNUE, derived_values
from nnue_loop import Targets, deployed_policy, snapshot_targets, tremble


def random_policy(game, seed=0):
    rng = np.random.default_rng(seed)
    counts = game.game.counts
    p = rng.random((len(counts), game.width))*(np.arange(game.width)[None] < counts[:, None])
    return p/p.sum(1, keepdims=True)


class NegamixContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.game = Benchmark('leduc')
        g = self.game
        self.net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width).double().initialize(0)
        self.t = Targets(g, random_policy(g))
        self.tens = self.t.tensors(g)

    def run_net(self, ranges=None):
        x = self.tens
        return self.net(self.game.features, x['compatibility'], x['type_mask'], x['legal'], ranges)

    def test_dense_weight_count(self):
        dense = sum(m.weight.numel() for m in (self.net.shared, self.net.belief, self.net.strategic,
                                                self.net.value, self.net.policy))
        self.assertEqual(dense, 39744)

    def test_factorized_joint_is_the_exact_posterior(self):
        out = self.run_net(self.tens['ranges'])
        ok = self.t.possible
        np.testing.assert_allclose(out['joint'].detach().numpy()[ok], self.t.joint[ok], atol=1e-14)

    def test_impossible_belief_states_are_flagged_not_renormalized(self):
        ranges = self.tens['ranges'].clone()
        ranges[0, 1] = 0.
        out = self.run_net(ranges)
        self.assertTrue(bool(out['impossible'][0]))
        self.assertEqual(float(out['joint'][0].abs().sum()), 0.)

    def test_derived_values_match_exact_counterfactual_values(self):
        values = torch.from_numpy(self.t.values)
        scalar, cfv = derived_values(values, torch.from_numpy(self.t.joint), torch.from_numpy(self.t.cf_mass))
        m = self.t.value_mask
        np.testing.assert_allclose(cfv.numpy()[m], self.t.cfv[m], atol=1e-14)
        seat = self.game.seat
        s = np.where(seat == 0, scalar.numpy()[:, 0], -scalar.numpy()[:, 1])
        np.testing.assert_allclose(s[self.t.possible], self.t.scalar[self.t.possible], atol=1e-14)

    def test_policy_masks_illegal_actions(self):
        out = self.run_net(self.tens['ranges'])
        p = out['policy'].detach().numpy()
        legal = self.game.legal
        self.assertEqual(float(np.abs(p*(~legal[:, None, None, :])).max()), 0.)
        np.testing.assert_allclose(p.sum(-1)[legal.any(1)], 1., atol=1e-14)

    def test_zero_own_reach_types_keep_value_supervision(self):
        g = self.game
        p = random_policy(g, 1)
        p[:, 0] = 0.                                   # never take action 0: creates zero-own-reach types
        p /= p.sum(1, keepdims=True)
        t = Targets(g, p)
        own_zero = (g.inputs(p)*t.type_mask == 0) & t.type_mask
        self.assertTrue((own_zero & t.value_mask).any())


class TrembleContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.game = Benchmark('leduc')
        self.sigma = random_policy(self.game, 3)
        self.sigma[:, 0] += 1e3*(self.game.game.counts > 1)          # near-pure snapshot, vanishing off-path reach
        self.sigma *= (np.arange(self.game.width)[None] < self.game.game.counts[:, None])
        self.sigma /= self.sigma.sum(1, keepdims=True)

    def test_zero_tremble_is_bitwise_identity(self):
        self.assertIs(tremble(self.game, self.sigma, 0.), self.sigma)
        a, b = snapshot_targets(self.game, self.sigma), Targets(self.game, self.sigma)
        for k in ('ranges', 'joint', 'values', 'policy'):
            self.assertTrue(torch.equal(a.tensors(self.game)[k], b.tensors(self.game)[k]))

    def test_trembled_contexts_with_untrembled_policy_targets(self):
        g, eps = self.game, 1e-3
        t = snapshot_targets(g, self.sigma, eps)
        rows = t.tensors(g)['policy'][g.row_obs, g.seat[g.row_obs], g.row_rank].numpy()
        np.testing.assert_array_equal(rows, self.sigma)
        np.testing.assert_allclose(t.sigma.sum(1), 1.)
        self.assertGreaterEqual((t.sigma*g.legal[g.row_obs][:, :g.width]).min(where=g.legal[g.row_obs][:, :g.width] > 0,
                                                                              initial=1.), eps/g.width)
        self.assertTrue(t.range_defined[g.row_obs, g.seat[g.row_obs]].all())

    def test_deployment_is_trembled(self):
        g, eps = self.game, 1e-3
        net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width).double().initialize(1)
        t = snapshot_targets(g, self.sigma, eps)
        for mode in ('snapshot', 'own', 'learned'):
            p, _ = deployed_policy(g, net, mode, t.tensors(g)['ranges'], eps)
            legal = g.legal[g.row_obs][:, :g.width]
            self.assertGreaterEqual(p[legal].min(), eps/g.width*(1 - 1e-12))
            np.testing.assert_allclose(p.sum(1), 1.)


class RelativeLogitAndPerturbation(unittest.TestCase):
    def test_relative_logit_loss_shift_invariance_and_masking(self):
        from negamix_nnue import relative_logit_loss
        torch.manual_seed(0)
        logits = torch.randn(4, 2, 3, 3, dtype=torch.float64)
        target = torch.log_softmax(torch.randn(4, 2, 3, 3, dtype=torch.float64), -1)
        target[0, 0, 0, 2] = -torch.inf                       # exact zero: masked, no finite target invented
        weight = torch.ones(4, 2, 3, dtype=torch.float64)
        base = relative_logit_loss(logits, target, weight)
        shifted = relative_logit_loss(logits + torch.randn(4, 2, 3, 1, dtype=torch.float64)*7, target, weight)
        self.assertAlmostEqual(float(base), float(shifted), places=12)
        changed = logits.clone(); changed[0, 0, 0, 2] += 100.  # the masked action's logit does not matter
        self.assertAlmostEqual(float(relative_logit_loss(changed, target, weight)), float(base), places=12)
        perfect = relative_logit_loss(target.masked_fill(~torch.isfinite(target), 0.) + 3., target, weight)
        self.assertLess(float(perfect), 1e-24)

    def test_rare_probability_is_penalized_relatively(self):
        from negamix_nnue import relative_logit_loss, distribution_kl
        t = torch.tensor([[[[1 - 1e-19, 1e-19]]]], dtype=torch.float64)
        p = torch.tensor([[[[1 - 1e-6, 1e-6]]]], dtype=torch.float64)
        w = torch.ones(1, 1, 1, dtype=torch.float64)
        self.assertLess(float(distribution_kl(t, p).sum()), 2e-6)               # KL barely notices
        self.assertGreater(float(relative_logit_loss(p.log(), t.log(), w)), 10.)  # ~30 nats of log-ratio error

    def test_quantal_mixture_matches_probability_space(self):
        from perturbation import Perturbation, action_values
        g = Benchmark('leduc')
        sigma = random_policy(g, 5)
        values = action_values(g, sigma)
        for pert in (Perturbation('uniform', 1e-3), Perturbation('quantal', 2e-4, .1)):
            mixed = pert.apply(g, sigma, values)
            q = np.exp(pert.log_component(g, sigma.shape[1], values))
            np.testing.assert_allclose(mixed, (1 - pert.eps)*sigma + pert.eps*q, rtol=1e-12, atol=1e-300)
            np.testing.assert_allclose(mixed.sum(1), 1., rtol=1e-12)
        legal = g.legal[g.row_obs][:, :sigma.shape[1]]
        q = np.exp(Perturbation('quantal', 1e-3, .1).log_component(g, sigma.shape[1], values))
        best = np.where(legal, values[0], -np.inf).argmax(1)
        self.assertTrue((q[np.arange(len(q)), best] >= q.max(1) - 1e-15).all())   # best action gets most mass

    def test_action_values_are_consistent_with_state_values(self):
        from perturbation import action_values
        g = Benchmark('leduc')
        sigma = random_policy(g, 9)
        q, defined = action_values(g, sigma)
        t = g.targets(sigma)
        rows = (g.row_obs, g.seat[g.row_obs], g.row_rank)
        state = t.conditional[rows][:, 0]
        np.testing.assert_allclose((sigma*q).sum(1)[defined], state[defined], rtol=1e-10, atol=1e-12)


class FactorizedBelief(unittest.TestCase):
    def test_factorized_joint_and_loss_equal_dense_under_independent_chance(self):
        from negamix_nnue import playing_loss
        torch.manual_seed(0)
        g = Benchmark('leduc')                  # features only; an independent compatibility is built by hand
        n, T, A = len(g.seat), g.channels, g.width
        c0, c1 = torch.rand(n, T, dtype=torch.float64), torch.rand(n, T, dtype=torch.float64)
        C = c0[:, :, None]*c1[:, None, :]
        mask = torch.ones(n, 2, T, dtype=torch.bool)
        legal = torch.from_numpy(g.legal)
        dense = NegamixNNUE(len(g.features.vocabulary), T, A).double().initialize(3)
        indep = NegamixNNUE(len(g.features.vocabulary), T, A, independent_chance=True).double().initialize(3)
        a, b = dense(g.features, C, mask, legal), indep(g.features, C, mask, legal)
        torch.testing.assert_close(a['joint'], b['joint'], rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(a['policy'], b['policy'], rtol=1e-12, atol=1e-15)   # same dense input
        target = torch.rand(n, T, dtype=torch.float64)[:, :, None]*torch.rand(n, T, dtype=torch.float64)[:, None, :]
        target = target/target.sum(dim=(1, 2), keepdim=True)
        w = torch.ones(n, dtype=torch.float64)
        zv, zp, zw = torch.zeros(n, 2, T, dtype=torch.float64), torch.zeros(n, 2, T, A, dtype=torch.float64), torch.zeros(n, 2, T, dtype=torch.float64)
        _, ta = playing_loss(a, target, zv, zp, w, zw, zw, lambdas=(1., 0., 0.))
        factors_only = NegamixNNUE(len(g.features.vocabulary), T, A, joint_input=False,
                                   independent_chance=True).double().initialize(3)
        nb = factors_only(g.features, C, mask, legal, need_joint=False)
        self.assertIsNone(nb['joint'])
        _, tb = playing_loss(nb, target, zv, zp, w, zw, zw, lambdas=(1., 0., 0.))
        torch.testing.assert_close(ta['belief'], tb['belief'], rtol=1e-10, atol=1e-14)
        dense_count = sum(p.numel() for p in dense.strategic.parameters())
        factor_count = sum(p.numel() for p in factors_only.strategic.parameters())
        self.assertEqual(dense_count - factor_count, T*T*64)


if __name__ == '__main__':
    unittest.main()
