# SPDX-License-Identifier: BSL-1.0
"""S7 follow-up: the exact torch continuation-game gap (F3 objective) against the native check and brute force, the
F2 candidate against `FrozenNetwork.reconstruct`, and the F1 performance-difference split against NashConv."""

from itertools import product
import unittest
from pathlib import Path

import numpy as np
import torch

from native_search import load
from neural_boundary import BASES, CHECKPOINTS, FrozenNetwork
from decompose_deployed_loss import continuation_regions
from s7_followup import (ContinuationGame, candidate, fade_weights, gain_by_round, logits_of, region_split,
                         direct_method, direct_tracked, root_round_swaps, round_attribution, traced)
from search_diagnostics import Diagnostics

ns = load()
ROOT = Path(__file__).resolve().parent.parent
torch.set_default_dtype(torch.float64)


def setting(game, cut, checkpoint):
    net = FrozenNetwork(ROOT/checkpoint)
    local = ns.Local(game, cut)
    boundary = {b['observation']: b for b in ns.Search(game, 'procedural', cut, 'profile').info()['boundary']}
    return net, local, boundary


def random_policy(g, rng):
    p = rng.dirichlet(np.ones(g.A), g.n)*g.legal.numpy()
    return p/p.sum(1, keepdims=True)


def brute_gap(g):
    """(max over pure strategies of seat 0 + max over pure strategies of seat 1) / joint mass, by enumeration."""
    def value(policy, s):
        sign = 1. if s == 0 else -1.
        return float((g.chance*g.realization(policy, 0)*g.realization(policy, 1)*sign*g.payoff).sum())

    def best(policy, s):
        mine = [j for j in range(g.n) if g.seats[j] == s]
        out = -np.inf
        for choice in product(*[range(int(g.counts[j])) for j in mine]):
            q = policy.clone()
            for j, a in zip(mine, choice):
                q[j] = 0.
                q[j, a] = 1.
            out = max(out, value(q, s))
        return out
    return lambda policy: (best(policy, 0) + best(policy, 1))/g.Z


class ContinuationGameTest(unittest.TestCase):
    def test_kuhn_gap_equals_brute_force_and_native_check(self):
        net, local, boundary = setting('kuhn', 'd1', CHECKPOINTS['kuhn'][0])
        rng = np.random.default_rng(0)
        for r in local.rows():
            o, rows = int(r['observation']), np.asarray(r['rows'])
            for _ in range(5):
                ranges = rng.uniform(0., 1., (2, net.T))*net.type_mask[o]
                g = ContinuationGame(ns, 'kuhn', rows, ranges, net.game.row_rank)
                brute = brute_gap(g)
                native = [np.ascontiguousarray(ranges[s, np.asarray(boundary[o][f'channels{s}'])]) for s in (0, 1)]
                for _ in range(4):
                    p = random_policy(g, rng)
                    mine = float(g.gap(torch.tensor(p)))
                    self.assertAlmostEqual(mine, brute(torch.tensor(p)), delta=1e-12)
                    self.assertAlmostEqual(mine, local.check(o, *native, np.ascontiguousarray(p))['gap'], delta=1e-12)

    def test_leduc_gap_equals_native_check_and_its_gradient_is_a_derivative(self):
        net, local, boundary = setting('leduc', 'd2', BASES[('leduc', 0)])
        rng = np.random.default_rng(1)
        for r in local.rows()[:4]:
            o, rows = int(r['observation']), np.asarray(r['rows'])
            ranges = rng.uniform(0., 1., (2, net.T))*net.type_mask[o]
            g = ContinuationGame(ns, 'leduc', rows, ranges, net.game.row_rank)
            native = [np.ascontiguousarray(ranges[s, np.asarray(boundary[o][f'channels{s}'])]) for s in (0, 1)]
            p = random_policy(g, rng)
            self.assertAlmostEqual(float(g.gap(torch.tensor(p))), local.check(o, *native, np.ascontiguousarray(p))['gap'],
                                   delta=1e-12)
            logits = torch.tensor(rng.normal(size=(g.n, g.A)), requires_grad=True)
            g.gap(g.policy(logits)).backward()
            direction = torch.tensor(rng.normal(size=(g.n, g.A)))*g.legal
            h = 1e-6
            with torch.no_grad():
                fd = (g.gap(g.policy(logits + h*direction)) - g.gap(g.policy(logits - h*direction)))/(2*h)
            self.assertAlmostEqual(float(fd), float((logits.grad*direction).sum()), delta=1e-6)


class CertificateTest(unittest.TestCase):
    def test_gap_is_nonnegative_and_an_exact_solve_is_a_representable_feasible_point(self):
        # F3 follow-up certificates: 0 is an exact lower bound on the gap (BR_0 + BR_1 >= u - u); the policy of a
        # fresh exact solve, mapped to logits, is reproduced by the masked softmax and its gap is the native gap
        net, local, boundary = setting('leduc', 'd2', BASES[('leduc', 0)])
        rng = np.random.default_rng(5)
        for r in local.rows()[:4]:
            o, rows = int(r['observation']), np.asarray(r['rows'])
            ranges = rng.uniform(0., 1., (2, net.T))*net.type_mask[o]
            g = ContinuationGame(ns, 'leduc', rows, ranges, net.game.row_rank)
            for _ in range(20):
                self.assertGreaterEqual(float(g.gap(torch.tensor(random_policy(g, rng)))), -1e-14)
            native = [np.ascontiguousarray(ranges[s, np.asarray(boundary[o][f'channels{s}'])]) for s in (0, 1)]
            sol = local.solve(o, *native, 4096, 1e-9, 32)
            pol = g.policy(logits_of(sol['policy']))
            np.testing.assert_allclose(pol.numpy(), sol['policy'], atol=1e-15)
            self.assertAlmostEqual(float(g.gap(pol)), sol['gap'], delta=1e-12)
            self.assertAlmostEqual(local.check(o, *native, np.ascontiguousarray(pol.numpy()))['gap'], sol['gap'], delta=1e-12)


class DirectMethodTest(unittest.TestCase):
    def test_constant_schedule_is_the_f3_path_and_stopping_freezes_accepted_contexts(self):
        net, local, boundary = setting('leduc', 'd2', BASES[('leduc', 0)])
        rng = np.random.default_rng(6)
        items = []
        for r in local.rows()[:3]:
            o, rows = int(r['observation']), np.asarray(r['rows'])
            ranges = rng.uniform(.1, 1., (2, net.T))*net.type_mask[o]
            items.append(dict(game=ContinuationGame(ns, 'leduc', rows, ranges, net.game.row_rank)))
        start = [torch.zeros(it['game'].n, it['game'].A) for it in items]
        a, ga, _ = direct_method(items, start, 25, .1, 'constant', False)
        b, gb, _ = direct_tracked(items, start, 25, .1)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))
        np.testing.assert_array_equal(ga, gb)
        final, gaps, frozen = direct_method(items, start, 60, .1, 'cosine', True)
        for c, f in enumerate(frozen):
            if f is not None:
                self.assertLessEqual(gaps[f, c], 1e-2)
                self.assertTrue(np.all(gaps[f:, c] == gaps[f, c]))        # frozen: the accepted iterate is kept


class CandidateTest(unittest.TestCase):
    def test_network_propagation_reproduces_reconstruct(self):
        net, local, boundary = setting('leduc', 'd2', BASES[('leduc', 0)])
        rows_of = [np.asarray(r['rows']) for r in local.rows()]
        rng = np.random.default_rng(2)
        for state, o in enumerate(boundary):
            q = dict(state=state, observation=o,
                     range0=rng.uniform(size=len(boundary[o]['channels0'])), range1=rng.uniform(size=len(boundary[o]['channels1'])))
            ref, v0, v1 = net.reconstruct(boundary, [q], rows_of)[0]
            mine, (w0, w1), _ = candidate(net, boundary, q, rows_of)
            np.testing.assert_array_equal(mine, ref)
            np.testing.assert_array_equal(w0, v0)
            np.testing.assert_array_equal(w1, v1)


class SplitTest(unittest.TestCase):
    def test_performance_difference_split_sums_to_nashconv(self):
        reference = np.load(ROOT/'results'/'native-search'/'reference'/'leduc.npz')['policy']
        diag = Diagnostics('leduc', reference)
        info = ns.Search('leduc', 'procedural', 'd2', 'profile').info()
        regions = continuation_regions(ns.game_info('leduc'), info)
        rng = np.random.default_rng(4)
        p = rng.dirichlet(np.ones(diag.width), len(diag.counts))
        for i, n in enumerate(diag.counts):
            p[i, n:] = 0.
        p /= p.sum(1, keepdims=True)
        split = region_split(ns, 'leduc', diag, p, np.asarray(info['active']), regions)
        self.assertAlmostEqual(split['total'], split['nashconv'], delta=1e-12)
        parts = sum(split['prefix_total']) + sum(sum(v) for v in split['states'].values())
        self.assertAlmostEqual(parts, split['total'], delta=1e-12)


class RoundAttributionTest(unittest.TestCase):
    def test_round_contributions_telescope_to_the_average_and_split_the_prefix_gain(self):
        # a short cold Leduc d2 run stepped one round at a time: the per-round contributions of the prefix average
        # numerator sum to it, are nonnegative, and their gain split sums to the performance-difference prefix gain
        search = ns.Search('leduc', 'materialized', 'd2', 'nested', nested_iterations=32,
                           adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2, reuse=False, forget=True))
        active = np.flatnonzero(np.asarray(search.info()['active']))
        averages = []
        for _ in range(6):
            search.advance(1)
            averages.append(np.asarray(search.state()['average'])[active])
        weighted, raw = round_attribution(np.stack(averages))
        np.testing.assert_allclose(weighted.sum(0), averages[-1], atol=1e-13)
        self.assertGreaterEqual(raw.min(), -1e-13)
        policy = search.stitch_accumulated()
        reference = np.load(ROOT/'results'/'native-search'/'reference'/'leduc.npz')['policy']
        diag = Diagnostics('leduc', reference)
        info = ns.Search('leduc', 'procedural', 'd2', 'profile').info()
        split = region_split(ns, 'leduc', diag, policy, np.asarray(info['active']),
                             continuation_regions(ns.game_info('leduc'), info))
        own = ns.reach_statistics('leduc', np.ascontiguousarray(policy))['own']
        full = np.zeros((len(weighted),) + policy.shape)
        full[:, active] = weighted
        for seat in (0, 1):
            _, q = diag.best_response(policy, seat)
            rows = [i for i in active if diag.seats[i] == seat]
            self.assertAlmostEqual(float(gain_by_round(full, policy, own, q, rows, diag.counts).sum()),
                                   split['prefix_total'][seat], delta=1e-12)


class RootSwapTest(unittest.TestCase):
    def test_full_window_swap_equals_root_row_substitution_and_self_swap_is_identity(self):
        # two short Leduc d2 runs (cold and stored rule, no network); the round-window swap of the seat-0 root
        # contribution over all rounds equals substituting the other run's root rows; swapping with itself is exact
        runs, cut, policies = {}, dict(runs={}), {}
        diag = Diagnostics('leduc', np.load(ROOT/'results'/'native-search'/'reference'/'leduc.npz')['policy'])
        for mode in ('cold', 'stored'):
            run = traced(ns, None, 'leduc', 'd2', 5, mode)
            weighted, _ = round_attribution(run['averages'])
            policies[mode] = run['policy']
            cut['runs'][mode] = dict(prefix_rows=dict(rows=run['active'].tolist(),
                                                      observation=[int(diag.groups[i, 0]) for i in run['active']],
                                                      seat=[int(diag.seats[i]) for i in run['active']]),
                                     current=run['currents'].tolist(), contribution=weighted.tolist())
        root = [i for i in cut['runs']['cold']['prefix_rows']['rows'] if diag.seats[i] == 0 and int(diag.groups[i, 0]) == 0]
        self.assertTrue(root)
        p = policies['stored'].copy()
        p[root] = policies['cold'][root]
        swap = root_round_swaps(ns, 'leduc', cut, policies, 'stored', 'cold', observations=(0,))
        self.assertAlmostEqual(swap['windows']['1-32'], ns.exploit('leduc', np.ascontiguousarray(p)), delta=1e-12)
        same = root_round_swaps(ns, 'leduc', cut, policies, 'stored', 'stored', observations=(0,))
        self.assertAlmostEqual(same['windows']['1-32'], ns.exploit('leduc', np.ascontiguousarray(policies['stored'])),
                               delta=1e-12)


class FadeTest(unittest.TestCase):
    def test_fade_weights_match_the_recurrence(self):
        w, acc = fade_weights(32), np.zeros(32)
        for t in range(1, 33):
            acc *= ((t - 1)/t)**5
            acc[t - 1] += 1.
        np.testing.assert_allclose(w, acc/acc.sum(), rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
