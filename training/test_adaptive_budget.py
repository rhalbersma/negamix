# SPDX-License-Identifier: BSL-1.0
"""S4 invariants: never-accept limits of the adaptive acceptance rules, resume parity, typed values and the typed-error
measurement against brute force on small games."""

import itertools
import unittest

import numpy as np

from native_search import contiguous, load
from recursive_depth import PokerAdapter
from recursive_leaf_oracle import PublicEntries
from run_recursive_depth import problem
from typed_error_audit import typed_errors

ns = load()
RULES = [dict(rule=0, low=8), dict(rule=1), dict(rule=2, threshold=.05, low=8, high=16),
         dict(rule=3, threshold=1e-3, low=8, high=16), dict(rule=4, threshold=1., low=8, high=16),
         dict(rule=5, threshold=.01, low=8, high=16), dict(rule=0, low=8, power=.5),
         dict(rule=0, low=8, budget=1e-9), dict(rule=0, low=8, tremble=1e-3, tremble_tolerance=1.)]


def arrays(search):
    s = search.state()
    return [s[k] for k in ('current', 'regret', 'average', 'innovation')]


def brute_typed(name, horizon_spec, observation, policy, ranges):
    """Typed best-response values B_s[t] / M_s[t] by explicit enumeration of every pure continuation plan of each seat
    (#67's pure-Python game, independent of the native code), against the rival's continuation `policy`."""
    adapter = PokerAdapter(name)
    depth = problem(adapter, horizon_spec)
    key = tuple(ns.game_info(name)['paths'][observation])
    roots = depth.roots[key]
    entries = PublicEntries(adapter, roots)
    out = []
    for seat in (0, 1):
        rows = set()

        def collect(ctx):
            actor = adapter.actor(ctx)
            if actor == -1:
                return
            if actor == seat:
                rows.add(adapter.info(ctx))
            for a, edge in enumerate(adapter.edges(ctx)):
                collect(adapter.child(ctx, a, edge))

        for ctx in roots:
            collect(ctx)
        rows = sorted(rows)
        counts = [adapter.counts[i] for i in rows]
        types = entries.type_sizes[seat]
        best = np.full(types, -np.inf)
        mass = np.zeros(types)
        for h, ctx in enumerate(roots):
            mass[entries.entry[h, seat]] += entries.chance[h] * ranges[1 - seat][entries.entry[h, 1 - seat]]
        for plan in itertools.product(*[range(n) for n in counts]):
            choice = dict(zip(rows, plan))

            def value(ctx):
                actor = adapter.actor(ctx)
                if actor == -1:
                    return adapter.payoff(ctx) * (1 - 2 * seat)
                total = 0.
                for a, edge in enumerate(adapter.edges(ctx)):
                    child = adapter.child(ctx, a, edge)
                    if actor == -2:
                        prob = adapter.chance(child) / adapter.chance(ctx)
                    elif actor == seat:
                        prob = 1. if choice[adapter.info(ctx)] == a else 0.
                    else:
                        prob = policy[adapter.info(ctx), a]
                    if prob:
                        total += prob * value(child)
                return total

            typed = np.zeros(types)
            for h, ctx in enumerate(roots):
                typed[entries.entry[h, seat]] += (entries.chance[h] * ranges[1 - seat][entries.entry[h, 1 - seat]]
                                                  * value(ctx))
            best = np.maximum(best, typed)
        out.append(np.divide(best, mass, out=np.zeros(types), where=mass > 0))
    return out


class NeverAccept(unittest.TestCase):
    def test_every_rule_reproduces_always_solve_bitwise(self):
        base = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        base.advance(5)
        for rule in RULES:
            with self.subTest(rule=rule):
                s = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16,
                              adaptive=dict(rule, tolerance=1e-300, check=4))
                s.advance(5)
                for x, y in zip(arrays(base), arrays(s)):
                    self.assertEqual(x.tobytes(), y.tobytes())
                self.assertEqual(s.work()['provisional_accepted'] + s.work()['early_accepted'], 0)
                self.assertEqual(s.stitch_accumulated().tobytes(), base.stitch_accumulated().tobytes())

    def test_resume_parity_with_adaptive_rules(self):
        for rule in RULES[:6]:
            kw = dict(nested_iterations=32, adaptive=dict(rule, tolerance=1e-2, check=8))
            a = ns.Search('leduc', 'materialized', 'round', 'nested', **kw)
            a.advance(8)
            b = ns.Search('leduc', 'materialized', 'round', 'nested', **kw)
            b.advance(4)
            st = b.state()
            c = ns.Search('leduc', 'materialized', 'round', 'nested', **kw)
            c.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                        evaluator=st['evaluator'], work=st['work'])
            c.advance(4)
            for x, y in zip(arrays(a), arrays(c)):
                self.assertEqual(x.tobytes(), y.tobytes())
            self.assertEqual(a.work(), c.work())


class TypedValues(unittest.TestCase):
    def test_native_typed_values_equal_brute_force_kuhn(self):
        rng = np.random.default_rng(1)
        info = ns.game_info('kuhn')
        for o in (1, 2):  # the two depth-1 public states (after check / after bet)
            path = info['paths'][o]
            if len(path) != 1:
                continue
            for trial in range(3):
                r0 = rng.random(3) * (rng.random(3) > .3)
                r1 = rng.random(3)
                if r0.sum() == 0:
                    r0[0] = 1.
                solved = ns.nested_solve('kuhn', 'd1', o, r0, r1, iterations=8 + 8 * trial)
                brute = brute_typed('kuhn', '1', o, solved['policy'], [r0, r1])
                np.testing.assert_allclose(solved['values0'], brute[0], rtol=0, atol=1e-12)
                np.testing.assert_allclose(solved['values1'], brute[1], rtol=0, atol=1e-12)

    def test_typed_error_measurement_on_the_three_type_control(self):
        info = ns.game_info('three-type')
        enter = next(o for o, path in enumerate(info['paths']) if path == (1,))
        order = ns.nested_solve('three-type', 'd1', enter, np.ones(3), np.ones(1), iterations=1)['channels0']
        zero = np.zeros(3)
        zero[order.index(0)] = 1.
        x = zero.copy()
        x[order.index(1)] = 1e-6
        r = ns.reuse_probe('three-type', 'd1', enter, zero, np.ones(1), x, np.ones(1), iterations=64, tremble=1e-2)
        self.assertLess(r['reuse_gap'], 1e-5)        # the ranged criterion accepts the reused continuation ...
        self.assertGreater(r['trembled_gap'], 5e-3)  # ... the floored-range typed criterion rejects it
        u = ns.reuse_probe('three-type', 'd1', enter, zero, np.ones(1), x, np.ones(1), iterations=64, tremble=-1e-2)
        self.assertLess(u['trembled_gap'], 1e-5)     # a uniform tremble does not (symmetric absent types cancel)
        b = order.index(1)
        item = dict(range0=x, range1=np.ones(1), mass0=np.array(r['reuse_mass0']), mass1=np.ones(1) / 3,
                    values0=np.array(r['reuse_values0']), values1=np.array(r['reuse_values1']))
        exact = {0: [np.array([0. if t != b else -1. for t in range(3)]), np.zeros(1)]}
        errors = typed_errors(item, exact)
        self.assertAlmostEqual(errors['low']['max_error'], 1., places=9)  # B used 0, exact limit -1


if __name__ == '__main__':
    unittest.main()
