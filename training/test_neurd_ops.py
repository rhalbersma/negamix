# SPDX-License-Identifier: BSL-1.0
"""Tests for neurd_ops: the imitation-average weighting (contracts A/B/C against the exact tabular average),
the NeuRD bridge on free logits (= tabular logit rules), the samplers, and artefact reload."""
import unittest

import numpy as np

import autonomous_kp3 as K
from autonomous_kp3_vr import EPISODES, episode_probs
from kp3_fp import Tabular
from neurd_ops import KP3, Learner, Matrix, OPS, evaluate_artefact, imitation_weights, make_game, run, softmax


def rand_sigma(seed, shape=(4, 3, 2)):
    return softmax(np.random.default_rng(seed).normal(0, 1.5, shape))


def expected_increment(sigma, eps):
    """Exact E[imitation increment] by enumerating all 30 KP3 episodes under the played profile."""
    played = (1 - eps) * sigma + eps / 2
    di, deal, obs, act, pay = EPISODES
    p = episode_probs(played) / 6.
    out = np.zeros((4, 3, 2))
    for e in range(len(di)):
        out += p[e] * imitation_weights(deal[e:e + 1], obs[e:e + 1], act[e:e + 1], sigma, played)
    return out


class Imitation(unittest.TestCase):
    def test_A_unbiased_per_iteration(self):
        # contract A: E[sum of weights at (I,a)] = pi_i^sigma(I) sigma(I,a) / 3 exactly
        for sd in range(4):
            s = rand_sigma(sd)
            np.testing.assert_allclose(expected_increment(s, .1), K.own_reach(s)[..., None] * s / 3, atol=1e-14)

    def test_B_exploration_and_opponent_invariance(self):
        # contract B: the expectation does not depend on the exploration rate (behaviour policy)
        s = rand_sigma(7)
        for eps in (0., .02, .3, .9):
            np.testing.assert_allclose(expected_increment(s, eps), K.own_reach(s)[..., None] * s / 3, atol=1e-14)

    def test_C_temporal_weighting_equals_realization_average(self):
        # contract C: sum_t t * E[increment_t] normalised per infoset = the exact linear realization-weighted average
        S, acc = np.zeros((4, 3, 2)), np.zeros((4, 3, 2))
        for t in range(1, 9):
            s = rand_sigma(100 + t)
            S += t * expected_increment(s, .1)
            acc += t * K.own_reach(s)[..., None] * s
        np.testing.assert_allclose(K.realization_average(S), K.realization_average(acc), atol=1e-13)

    def test_C_monte_carlo_and_naive_counts_are_wrong(self):
        rng = np.random.default_rng(0)
        from autonomous_kp3_vr import simulate_deals
        S, N, acc = np.zeros((4, 3, 2)), np.zeros((4, 3, 2)), np.zeros((4, 3, 2))
        for t in range(1, 41):
            s = rand_sigma(200 + t); played = .8 * s + .1
            deal, obs, act, pay = simulate_deals(played, rng, rng.integers(6, size=20000))
            S += t * imitation_weights(deal, obs, act, s, played)
            for k in range(3):                     # naive NFSP-style counts of played actions, linear in t
                v = obs[:, k] >= 0
                seat = K.OWNER[obs[v, k]]
                np.add.at(N, (obs[v, k], deal[v][np.arange(v.sum()), seat], act[v, k]), t)
            acc += t * K.own_reach(s)[..., None] * s
        exact = K.realization_average(acc)
        self.assertLess(np.abs(K.realization_average(S) - exact).max(), .01)
        self.assertGreater(np.abs(K.realization_average(N) - exact).max(), .03)

    def test_imitation_network_fits_weighted_statistic(self):
        # the infoset-balanced weighted cross entropy is minimised at the per-infoset normalised statistic
        G = KP3()
        L = Learner(G, 'nnue', 'hedge', .1, seed=0)
        L.S = (K.own_reach(rand_sigma(5))[..., None] * rand_sigma(5)).reshape(12, 2)
        L.imit_step(3000)
        np.testing.assert_allclose(L.deploy_imit(), K.realization_average(L.S), atol=.02)

    def test_matrix_imitation_unbiased(self):
        G = Matrix('RPS*')
        s = softmax(np.random.default_rng(3).normal(0, 1, (2, 3)))
        tot, gs = np.zeros((2, 3)), np.zeros((2, 3))
        rng, st = np.random.default_rng(1), {}
        for _ in range(200):
            g, im, _ = G.sample(s, rng, 4096, st)
            tot += im / 200; gs += g / 200
        np.testing.assert_allclose(tot, s, atol=.02)
        ex = G.exact(s)
        np.testing.assert_allclose(gs - gs.mean(1, keepdims=True), ex - ex.mean(1, keepdims=True), atol=.02)


class Bridge(unittest.TestCase):
    def test_free_logits_equal_tabular_rules(self):
        G = KP3()
        for op, rule in (('hedge', 'hedge'), ('ohedge', 'ohedge'), ('mmd', 'mmd')):
            L = Learner(G, 'tabular', op, .7, alpha=.1, gamma=.05, init_scale=0., imitate=False)
            self.assertAlmostEqual(L.lam, 1., places=12)
            T = Tabular(rule, eta=.7, alpha=.1 if op == 'mmd' else 0., gamma=.05 if op == 'mmd' else 0.)
            for _ in range(50):
                L.update(G.exact(L.sigma())); T.update(K.cfv_exact(T.sigma()))
            np.testing.assert_allclose(L.sigma().reshape(4, 3, 2), T.sigma(), atol=1e-12)
            np.testing.assert_allclose(L.average().reshape(4, 3, 2), T.average(), atol=1e-12)

    def test_crn_identical_streams(self):
        G = make_game('MP')
        a = run(Learner(G, 'tabular', 'hedge', .1), 'sampled', B=8, iters=20, checkpoints=20)
        b = run(Learner(G, 'tabular', 'hedge', .1), 'sampled', B=8, iters=20, checkpoints=20)
        np.testing.assert_array_equal(a['current'], b['current'])

    def test_artefact_reload(self):
        for gn in ('MP', 'KP3'):
            G = make_game(gn)
            L = Learner(G, 'nnue', 'ohedge', .3, seed=0)
            tr = run(L, 'sampled', B=16, iters=10, checkpoints=10, final_imit_steps=5)
            ev = evaluate_artefact(L.artefact(), G, 'nnue', 0)
            self.assertAlmostEqual(ev['current'], G.hnc(L.sigma()), places=12)
            self.assertAlmostEqual(ev['polyak'], G.hnc(L.deploy_polyak()), places=12)
            self.assertAlmostEqual(ev['imit'], G.hnc(L.deploy_imit()), places=12)

    def test_all_ops_run(self):
        for op in OPS:
            run(Learner(make_game('RPS*'), 'tabular', op, .3), 'exact', iters=5)


if __name__ == '__main__':
    unittest.main()
