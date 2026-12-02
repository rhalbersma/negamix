"""Three-headed NegamixNNUE on LD6: belief adapter and dense-versus-factorized parity. BSL-1.0."""

from pathlib import Path
import gzip
import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import forward
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE, playing_loss
from nnue_loop import RECIPES, Targets

ROOT = Path(__file__).resolve().parent.parent
LEDUC_TRAINED = ROOT/'results/negamix-nnue/q3/D1-t1e-4/leduc-0/checkpoint.pt.gz'


def random_policy(game, seed):
    rng = np.random.default_rng(seed)
    c = game.game.counts
    p = rng.random((len(c), game.width))*(np.arange(game.width)[None] < c[:, None])
    return p/p.sum(1, keepdims=True)


def loss_and_grads(net, tens, compatibility, target_belief, recipe='equal', target_factors=None):
    net.zero_grad(set_to_none=True)
    out = net(tens['features'], compatibility, tens['type_mask'], tens['legal'], need_joint=False)
    total, terms = playing_loss(out, target_belief, tens['values'], tens['policy'], tens['belief_weight'],
                                tens['value_weight'], tens['policy_weight'], lambdas=RECIPES[recipe],
                                target_factors=target_factors)
    total.backward()
    return total.detach(), {k: v.detach() for k, v in terms.items()}, \
        {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


class LD6Beliefs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = LD6Benchmark()

    def test_public_structure(self):
        g = self.g
        self.assertEqual(len(g.histories), 218490)                 # claim + response decision histories
        np.testing.assert_allclose(g.chance.sum(axis=(1, 2)), 1., rtol=1e-12)
        c0, c1 = g.chance_factors
        np.testing.assert_allclose(g.chance, c0[:, :, None]*c1[:, None, :], rtol=0, atol=1e-15)
        for obs in range(len(g.seat)):                             # valid types are exactly the 6**m roll tuples
            for s in (0, 1):
                self.assertEqual(int((g.chance[obs].sum(1 - s) > 0).sum()), 6**g.rolls[obs, s])

    def test_propagated_posterior_equals_history_posterior(self):
        g = self.g
        p = random_policy(g, 0)
        b0, b1, possible = g.posterior_factors(g.inputs(p))
        fr = forward(p, g.tree)
        joint = np.zeros((len(g.seat), g.channels, g.channels))
        for h, obs, a, b in g.histories:
            joint[obs, a, b] += g.tree[3][h]*fr[h, 0]*fr[h, 1]
        joint /= joint.sum(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(b0[:, :, None]*b1[:, None, :], joint, rtol=1e-10, atol=1e-15)

    def test_factored_targets_equal_dense_targets(self):
        g = self.g
        p = random_policy(g, 1)
        a, b = Benchmark.targets(g, p), g.targets(p)
        for f in ('cfv', 'conditional', 'opponent_mass'):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
        np.testing.assert_allclose(a.value, b.value, rtol=1e-12, atol=1e-15)

    def test_dense_and_factorized_loss_and_gradient_parity_random_init(self):
        g = self.g
        t = Targets(g, random_policy(g, 2))
        tens = dict(t.tensors(g), features=g.features)
        self.assertIsNone(tens['joint'])                                                  # no T^2 tensor
        self.assertEqual(tuple(tens['belief_factors'].shape), (len(g.seat), 2, g.channels))
        self.assertEqual(tuple(tens['compatibility'][0].shape), (len(g.seat), g.channels))
        dense = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=False).double().initialize(7)
        fact = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=False,
                           independent_chance=True).double().initialize(7)
        la, ta, ga = loss_and_grads(dense, tens, torch.from_numpy(g.chance), torch.from_numpy(t.joint))
        lb, tb, gb = loss_and_grads(fact, tens, tens['compatibility'], None, target_factors=tens['belief_factors'])
        torch.testing.assert_close(la, lb, rtol=1e-10, atol=1e-13)
        for k in ta:
            torch.testing.assert_close(ta[k], tb[k], rtol=1e-10, atol=1e-13)
        self.assertEqual(set(ga), set(gb))
        for n in ga:
            torch.testing.assert_close(ga[n], gb[n], rtol=1e-8, atol=1e-12, msg=n)

    def test_dense_and_factorized_parity_on_trained_ld6_checkpoint(self):
        """Trained LD6 phase E weights (factor input): the dense joint KL and the factor-KL decomposition give the same
        loss and parameter gradients on the targets of the checkpoint's own deployed policy."""
        g = self.g
        path = ROOT/'results/ld6-nnue/E-quantal/ld6-0/checkpoint.pt.gz'
        with gzip.open(path, 'rb') as s:
            weights = torch.load(s, weights_only=False)['playing']
        dense = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=False).double()
        fact = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=False,
                           independent_chance=True).double()
        dense.load_state_dict(weights)
        fact.load_state_dict(weights)
        with torch.no_grad():
            tens0 = dict(Targets(g, random_policy(g, 4)).tensors(g), features=g.features)
            out = fact(tens0['features'], tens0['compatibility'], tens0['type_mask'], tens0['legal'], need_joint=False)
            policy = out['policy']
        rows = policy[g.row_obs, g.seat[g.row_obs], g.row_rank].numpy()
        legal = g.legal[g.row_obs][:, :rows.shape[1]]
        rows = np.where(legal, rows, 0.)
        rows /= rows.sum(1, keepdims=True)
        t = Targets(g, rows)
        tens = dict(t.tensors(g), features=g.features)
        la, ta, ga = loss_and_grads(dense, tens, torch.from_numpy(g.chance), torch.from_numpy(t.joint))
        lb, tb, gb = loss_and_grads(fact, tens, tens['compatibility'], None, target_factors=tens['belief_factors'])
        torch.testing.assert_close(la, lb, rtol=1e-10, atol=1e-13)
        for k in ta:
            torch.testing.assert_close(ta[k], tb[k], rtol=1e-10, atol=1e-13)
        for n in ga:
            torch.testing.assert_close(ga[n], gb[n], rtol=1e-8, atol=1e-12, msg=n)

    def test_dense_and_factorized_gradient_parity_on_trained_weights(self):
        """Trained Leduc reference weights (dense joint input), with an independent compatibility built from the
        Leduc compatibility's marginals: the joint formed densely or as a product gives the same loss/gradient."""
        lg = Benchmark('leduc')
        with gzip.open(LEDUC_TRAINED, 'rb') as s:
            weights = torch.load(s, weights_only=False)['playing']
        c0, c1 = lg.chance.sum(2), lg.chance.sum(1)
        C = c0[:, :, None]*c1[:, None, :]
        C = C/C.sum(axis=(1, 2), keepdims=True)
        rng = np.random.default_rng(3)
        n, T, A = len(lg.seat), lg.channels, lg.width
        tb0 = rng.random((n, T))*(c0 > 0)
        tb1 = rng.random((n, T))*(c1 > 0)
        tb0 /= tb0.sum(1, keepdims=True)
        tb1 /= tb1.sum(1, keepdims=True)
        tens = dict(features=lg.features, type_mask=torch.from_numpy(np.stack((c0 > 0, c1 > 0), axis=1)),
                    legal=torch.from_numpy(lg.legal), values=torch.zeros(n, 2, T, dtype=torch.float64),
                    policy=torch.zeros(n, 2, T, A, dtype=torch.float64), belief_weight=torch.ones(n, dtype=torch.float64),
                    value_weight=torch.zeros(n, 2, T, dtype=torch.float64),
                    policy_weight=torch.zeros(n, 2, T, dtype=torch.float64))
        dense = NegamixNNUE(len(lg.features.vocabulary), T, A).double()
        fact = NegamixNNUE(len(lg.features.vocabulary), T, A, independent_chance=True).double()
        dense.load_state_dict(weights)
        fact.load_state_dict(weights)
        joint_target = torch.from_numpy(tb0[:, :, None]*tb1[:, None, :])
        la, ta, ga = loss_and_grads(dense, tens, torch.from_numpy(C), joint_target)
        lb, tb, gb = loss_and_grads(fact, tens, (torch.from_numpy(c0/c0.sum(1, keepdims=True)*1.),
                                                 torch.from_numpy(c1/c1.sum(1, keepdims=True))),
                                    None, target_factors=torch.from_numpy(np.stack((tb0, tb1), axis=1)))
        torch.testing.assert_close(ta['belief'], tb['belief'], rtol=1e-10, atol=1e-13)
        for name in ga:
            torch.testing.assert_close(ga[name], gb[name], rtol=1e-8, atol=1e-12, msg=name)


if __name__ == '__main__':
    unittest.main()
