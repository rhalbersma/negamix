"""Tests for pinned root-policy security. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import Node, best_responses, compile_tree, policy
from nested_fixtures import options, random_game
from pinned_root import (Bounds, behavior, decomposition, pin_game, root_rows, security_lp,
                         witness_bounds)
from root_decision import run as run_decision
from root_search import split_error

TOL = 1e-9


def rand_policy(game, seed):
    return policy(np.random.default_rng(seed).random((len(game.counts), game.data[-1])), game.counts)


def games():
    for name in GAMES_ORDER:
        yield name, load_game(name)
    for s in range(6):
        yield f'random{s}', random_game(s, hidden=.4, depth=4)


def optimal(game, seat, fallback):
    """Optimal behavior of `seat` from the LP oracle."""
    return behavior(game, seat, security_lp(game, seat).plan, fallback)


def delta(game, rows, probs):
    pin = pin_game(game, 0, rows, probs)
    return security_lp(pin.game, 0).value - security_lp(game, 0).value


class Oracle(unittest.TestCase):
    def test_known_values_and_zero_sum(self):
        self.assertAlmostEqual(security_lp(load_game('kuhn'), 0).value, 1/18, places=12)
        self.assertAlmostEqual(security_lp(load_game('leduc'), 0).value, .085606424078/2, places=10)
        for name, g in games():
            self.assertAlmostEqual(security_lp(g, 0).value + security_lp(g, 1).value, 0., places=10)

    def test_pinned_game_equals_pinned_constraints(self):
        for name, g in games():
            rows = root_rows(g, 0)
            p = rand_policy(g, 3)
            pins = {int(i): p[i, :g.counts[i]] for i in rows}
            a = security_lp(g, 0, pins).value
            pin = pin_game(g, 0, rows, p)
            self.assertAlmostEqual(a, security_lp(pin.game, 0).value, places=10, msg=name)
            # A pinned-game profile and its lift have the same opponent best response.
            q = rand_policy(pin.game, 4)
            lifted = pin.lift(q, p)
            self.assertAlmostEqual(float(best_responses(q, pin.game.data)[1]),
                                   float(best_responses(lifted, g.data)[1]), places=12)

    def test_zero_probability_actions_are_dropped(self):
        g = load_game('kuhn')
        rows = root_rows(g, 0)
        p = rand_policy(g, 1)
        p[rows] = [1., 0.]
        pin = pin_game(g, 0, rows, p)
        self.assertLess(len(pin.game.data[1]), len(g.data[1]))
        self.assertAlmostEqual(security_lp(pin.game, 0).value,
                               security_lp(g, 0, {int(i): p[i, :2] for i in rows}).value, places=10)


class Bounds_(unittest.TestCase):
    def test_bounds_sandwich_and_are_tight_at_optimal_witnesses(self):
        for name, g in games():
            rows = root_rows(g, 0)
            for seed in range(3):
                p = rand_policy(g, seed)
                pin = pin_game(g, 0, rows, p)
                d = delta(g, rows, p)
                x, y = rand_policy(g, seed+10), rand_policy(g, seed+20)
                b = witness_bounds(g, pin, 0, x, y, pin.lower(x), pin.lower(y))
                self.assertLessEqual(b.lower, d + TOL, name)
                self.assertGreaterEqual(b.upper, d - TOL, name)
            # Optimal witnesses make both bounds exact.
            x_star = optimal(g, 0, p)
            y_star = optimal(g, 1, p)
            xp = optimal(pin.game, 0, pin.lower(p))
            yp = optimal(pin.game, 1, pin.lower(p))
            b = witness_bounds(g, pin, 0, x_star, y_star, xp, yp)
            self.assertAlmostEqual(b.upper, d, delta=1e-8, msg=name)
            self.assertAlmostEqual(b.lower, max(0., d), delta=1e-8, msg=name)

    def test_decisions_are_never_wrong(self):
        wrong = 0
        for name, g in games():
            rows = root_rows(g, 0)
            for seed in range(4):
                p = rand_policy(g, seed)
                pin = pin_game(g, 0, rows, p)
                d = delta(g, rows, p)
                x, y = rand_policy(g, seed+1), optimal(g, 1, p)
                b = witness_bounds(g, pin, 0, x, y, optimal(pin.game, 0, pin.lower(p)),
                                   optimal(pin.game, 1, pin.lower(p)))
                for eps in (0., 1e-3, 1e-2, .1, .5):
                    verdict = b.decide(eps)
                    wrong += (verdict == 'accept' and d > eps + TOL) or (verdict == 'reject' and d <= eps - TOL)
        self.assertEqual(wrong, 0)

    def test_error_decomposition_is_exact(self):
        for name in ('kuhn', 'leduc'):
            g = load_game(name)
            rows = root_rows(g, 0)
            p = rand_policy(g, 5)
            x, y = rand_policy(g, 6), rand_policy(g, 7)
            for depth in (1, 2):
                dcmp = decomposition(g, 0, rows, p, x, y, depth)
                total = dcmp['delta'] + dcmp['witness_strategic'] + dcmp['witness_spatial'] + dcmp['opponent_witness']
                self.assertAlmostEqual(total, dcmp['upper'], places=9)
                for k in ('witness_strategic', 'witness_spatial', 'opponent_witness'):
                    self.assertGreaterEqual(dcmp[k], -1e-9, (name, depth, k))

    def test_restricted_split_matches_nashconv(self):
        for name, g in games():
            p = rand_policy(g, 2)
            for depth in (1, 2, None):
                s = split_error(g, p, depth)
                self.assertAlmostEqual(s['spatial'] + s['strategic'], s['nashconv'], places=10)
                self.assertGreaterEqual(min(s['spatial'], s['strategic']), -1e-12)


class Fixtures(unittest.TestCase):
    def test_optimal_root_despite_exploitable_descendants(self):
        for name in ('kuhn', 'leduc'):
            g = load_game(name)
            rows = root_rows(g, 0)
            nash = optimal(g, 0, rand_policy(g, 0))
            junk = rand_policy(g, 9)
            junk[rows] = nash[rows]          # optimal root, random continuation
            exploit = float(best_responses(junk, g.data).sum())
            self.assertGreater(exploit, .05, name)                      # complete policy is poor
            self.assertLess(abs(delta(g, rows, junk)), 1e-9, name)      # root policy is optimal
            pin = pin_game(g, 0, rows, junk)
            # The poor continuation alone gives a loose bound...
            loose = witness_bounds(g, pin, 0, junk, optimal(g, 1, junk), pin.lower(junk), pin.lower(junk))
            self.assertEqual(loose.decide(1e-6), 'unresolved')
            # ...and a better continuation witness for the same root certifies it.
            tight = witness_bounds(g, pin, 0, junk, optimal(g, 1, junk),
                                   optimal(pin.game, 0, pin.lower(junk)), pin.lower(junk))
            self.assertEqual(tight.decide(1e-6), 'accept')

    def test_exploitability_improves_without_root_improvement(self):
        g = load_game('leduc')
        rows = root_rows(g, 0)
        p = rand_policy(g, 11)
        before = float(best_responses(p, g.data).sum())
        rd = run_decision(g, p, 2e5, 'certified')          # never replaces within this budget
        pin = rd.pinned
        lifted = pin.lift(rd.P.average, p)
        after = float(best_responses(lifted, g.data).sum())
        self.assertTrue(np.allclose(rd.incumbent, p[rows]))
        self.assertLess(after, before - .1)                 # complete policy improved a lot
        self.assertAlmostEqual(delta(g, rows, lifted), delta(g, rows, p), places=12)

    def test_root_security_improves_without_complete_improvement(self):
        found = []
        for name, g in [('kuhn', load_game('kuhn'))] + [(f'random{s}', random_game(s, hidden=.4, depth=4))
                                                       for s in range(8)]:
            rows = root_rows(g, 0)
            nash = optimal(g, 0, rand_policy(g, 0))
            for seed in range(4):
                bad = rand_policy(g, seed+30)
                # A pure root leaves branches unreached, so the tuned continuation is
                # arbitrary there and the better root exposes it.
                pure = np.zeros_like(bad[rows])
                pure[np.arange(len(rows)), np.argmax(bad[rows], axis=1)] = 1.
                bad[rows] = pure
                pin = pin_game(g, 0, rows, bad)
                adapted = pin.lift(optimal(pin.game, 0, pin.lower(bad)), bad)   # continuation tuned for bad
                switched = adapted.copy()
                switched[rows] = nash[rows]                                     # better root, same continuation
                d_bad, d_good = delta(g, rows, adapted), delta(g, rows, switched)
                e_bad = float(best_responses(adapted, g.data)[1])
                e_good = float(best_responses(switched, g.data)[1])
                if d_good < d_bad - 1e-6 and e_good > e_bad + 1e-6:
                    found.append((name, d_bad - d_good, e_good - e_bad))
        self.assertTrue(found, 'no instance where root security improves while the complete policy worsens')

    def test_cheap_threshold_test_rejects_without_search(self):
        """A risky root action is rejected from crude witnesses; no descendant work is needed."""
        sub = random_game(3, hidden=.4, depth=5)

        def clone(h):
            children, owners, info, chance, payoff = sub.data[:5]
            cs = children[h][children[h] >= 0]
            if owners[h] == -1:
                return Node(-1, payoff=float(payoff[h]) - 6.)          # every risky outcome costs 6
            if owners[h] == -2:
                return Node(-2, tuple((float(chance[c]/chance[h]), clone(c)) for c in cs))
            o, ch = sub.groups[info[h]]
            return Node(int(owners[h]), options(*[clone(c) for c in cs]), info=('s', int(info[h])),
                        observation=int(o)+1, channel=int(ch))
        root = Node(0, options(Node(-1, payoff=0.), clone(0)), info='root', observation=0)
        g = compile_tree(root, np.eye(len(sub.observations)+1), 1.)
        rows = root_rows(g, 0)
        risky = rand_policy(g, 0)
        risky[rows] = 0.
        risky[rows, 1] = 1.
        pin = pin_game(g, 0, rows, risky)
        crude = rand_policy(g, 1)                                     # untrained witnesses only
        safe = crude.copy()
        safe[rows] = 0.
        safe[rows, 0] = 1.                                            # the alternative root action
        b = witness_bounds(g, pin, 0, safe, crude, pin.lower(crude), pin.lower(crude))
        self.assertEqual(b.decide(1.), 'reject')
        self.assertGreater(delta(g, rows, risky), 1.)
        self.assertGreater(len(g.data[1]), 50*len(rows))              # the avoided subtree is large


class Search(unittest.TestCase):
    def test_certified_replacement_never_increases_actual_loss(self):
        for s in range(6):
            g = random_game(s, hidden=.4, depth=4)
            rows = root_rows(g, 0)
            p = rand_policy(g, s)
            for policy_name in ('certified', 'challenger', 'directed'):
                rd = run_decision(g, p, 2e5, policy_name, chunk=4)
                losses = [delta(g, rows, rd._probs(pt.deployed)) for pt in rd.points]
                self.assertTrue(all(b <= a + 1e-9 for a, b in zip(losses, losses[1:])), (s, policy_name))
                for pt, d in zip(rd.points, losses):
                    self.assertLessEqual(pt.lower, d + 1e-9)
                    self.assertGreaterEqual(pt.upper, d - 1e-9)

    def test_uniform_stream_bound_converges(self):
        g = load_game('kuhn')
        p = rand_policy(g, 0)
        rd = run_decision(g, p, 4e6, 'follow', chunk=64)
        self.assertLess(rd.points[-1].upper, 1e-3)


if __name__ == '__main__':
    unittest.main()
