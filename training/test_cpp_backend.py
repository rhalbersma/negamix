# SPDX-License-Identifier: BSL-1.0
"""Parity of the compiled C++ backend (cpp/) with the Python specification. BSL-1.0.

Every comparison is bitwise (float64 bit patterns) unless stated otherwise. Run from training/ with
`OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m unittest test_cpp_backend` after building the module
(`cmake --preset gcc-release && cmake --build --preset gcc-release` in cpp/).
"""

from functools import lru_cache
from pathlib import Path
import unittest

import numpy as np

from cfr_optimizer import SCHEDULES, advance
from cpp_backend import CppBackend, CppBenchmark, load
from four_quadrant_cfr import EXACT_GAMES, exploit, initial, materialized, procedural
from generic_neural_tree import best_responses, evaluate, forward, policy

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / 'results/four-quadrant-convergence/charts'
LD6_CHART = ROOT / 'results/cpp-procedural/charts/ld6.npz'
Q1 = ROOT / 'results/ld6-four-quadrant'
TOPOLOGIES = ('procedural', 'materialized')
FIELDS = ('current', 'regret', 'average', 'innovation')


def chart(name):
    return LD6_CHART if name == 'ld6' else CHARTS / f'{name}.npz'


@lru_cache(maxsize=None)
def tree(name):
    return materialized(name)


@lru_cache(maxsize=None)
def native(name, topology):
    return load().Game(name, topology)


def bitwise(a, b):
    a, b = np.atleast_1d(np.asarray(a)), np.atleast_1d(np.asarray(b))
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def copy(state):
    return tuple(x.copy() for x in state)


def random_policy(counts, width, seed, zeros=.2):
    rng = np.random.default_rng(seed)
    p = rng.random((len(counts), width)) * (np.arange(width)[None] < counts[:, None])
    p[rng.random(p.shape) < zeros] = 0.
    p[:, 0] += 1e-3
    return p / p.sum(1, keepdims=True)


def random_state(counts, width, seed):
    """A random strategic state: policy, signed regrets, average numerators, innovations."""
    rng = np.random.default_rng(seed)
    legal = np.arange(width)[None] < counts[:, None]
    p = random_policy(counts, width, seed)
    regret = rng.normal(size=p.shape) * legal
    average = rng.random(p.shape) * legal
    innovation = rng.normal(size=p.shape) * legal
    return p, regret, average, innovation


class Structure(unittest.TestCase):
    def test_information_sets_match_the_implicit_game(self):
        for name in EXACT_GAMES:
            implicit = procedural(name)
            for topology in TOPOLOGIES:
                with self.subTest(game=name, topology=topology):
                    info = native(name, topology).info()
                    self.assertTrue(np.array_equal(info['groups'], implicit.groups))
                    self.assertTrue(np.array_equal(info['parents'], implicit.parent_seq))
                    self.assertTrue(np.array_equal(info['counts'], implicit.counts))
                    self.assertTrue(np.array_equal(info['seats'], implicit.seats))
                    self.assertTrue(np.array_equal(info['occurrences'], implicit.occurrences))
                    self.assertEqual(tuple(info['paths']), implicit.paths)
                    self.assertEqual(info['width'], implicit.width)

    def test_path_identities(self):
        """Path identity (radix encoding of slot sequences) of each row's first-visited history."""
        for name in EXACT_GAMES:
            implicit = procedural(name)
            first = {}

            def walk(ctx):
                if ctx.state.actor == -1:
                    return
                if ctx.state.actor >= 0:
                    first.setdefault(implicit.info(ctx), ctx.path)
                for a, edge in enumerate(implicit.edges(ctx)):
                    walk(implicit.child(ctx, a, edge))

            walk(implicit.root)
            expected = np.array([first[i] for i in range(len(first))], dtype=np.uint64)
            with self.subTest(game=name):
                self.assertTrue(np.array_equal(native(name, 'procedural').info()['first_paths'], expected))
                ctx = implicit.decode(int(expected[-1]))
                self.assertEqual(implicit.info(ctx), len(expected) - 1)

    def test_history_arrays_match_compile_tree(self):
        for name in EXACT_GAMES:
            with self.subTest(game=name):
                t = tree(name).data
                h = native(name, 'materialized').history_arrays()
                self.assertTrue(np.array_equal(h['children'], t[0]))
                for key, k in (('owners', 1), ('info', 2), ('seq', 5), ('reps', 6)):
                    self.assertTrue(np.array_equal(h[key], t[k]), key)
                self.assertTrue(bitwise(h['chance'], t[3]))
                self.assertTrue(bitwise(h['payoff'], t[4].astype(float)))


class Strategic(unittest.TestCase):
    def check(self, a, b, label):
        for field, x, y in zip(FIELDS, a, b):
            self.assertTrue(bitwise(x, y), f'{label}: {field}')

    def test_rounds_from_the_initial_state(self):
        for name in EXACT_GAMES:
            g = tree(name)
            rounds = 20 if name == 'ld6' else 200
            for method in ('cfr+', 'pdcfr+', 'dcfr', 'dcfr+', 'dcfr+-reference-code'):
                if name == 'ld6' and method not in ('cfr+', 'pdcfr+'):
                    continue
                reference = initial(g.counts, g.data[-1])
                advance(reference, g.data, SCHEDULES[method], 0, rounds)
                for topology in TOPOLOGIES:
                    with self.subTest(game=name, method=method, topology=topology):
                        state = initial(g.counts, g.data[-1])
                        native(name, topology).advance(*state, 0, rounds, method)
                        self.check(reference, state, f'{name} {method} {topology}')

    def test_random_states_and_clock_offsets(self):
        for name in EXACT_GAMES:
            g = tree(name)
            for method in ('cfr+', 'pdcfr+', 'dcfr'):
                start = random_state(g.counts, g.data[-1], 7)
                reference = copy(start)
                advance(reference, g.data, SCHEDULES[method], 37, 41, regret_clock=3, average_clock=11)
                for topology in TOPOLOGIES:
                    with self.subTest(game=name, method=method, topology=topology):
                        state = copy(start)
                        native(name, topology).advance(*state, 37, 41, method, 3, 11)
                        self.check(reference, state, f'{name} {method} {topology}')

    def test_checkpoint_interchange(self):
        """Python N rounds -> C++ M rounds equals Python N + M rounds, and the reverse."""
        for name in ('kuhn', 'leduc', 'ld6'):
            g = tree(name)
            n, m = (9, 8) if name == 'ld6' else (60, 40)
            schedule = SCHEDULES['pdcfr+']
            reference = initial(g.counts, g.data[-1])
            advance(reference, g.data, schedule, 0, n + m)
            for topology in TOPOLOGIES:
                with self.subTest(game=name, topology=topology):
                    forward_state = initial(g.counts, g.data[-1])
                    advance(forward_state, g.data, schedule, 0, n)
                    native(name, topology).advance(*forward_state, n, n + m)
                    self.check(reference, forward_state, 'python -> c++')
                    backward_state = initial(g.counts, g.data[-1])
                    native(name, topology).advance(*backward_state, 0, n)
                    advance(backward_state, g.data, schedule, n, n + m)
                    self.check(reference, backward_state, 'c++ -> python')

    def test_ld6_intermediate_and_converged_checkpoints(self):
        g = tree('ld6')
        for label in ('1e-3', 'final'):
            with np.load(Q1 / 'q1-pdcfr+' / f'{label}.npz') as data:
                start = tuple(np.array(data[f]) for f in FIELDS)
                t = int(data['iteration'])
            reference = copy(start)
            advance(reference, g.data, SCHEDULES['pdcfr+'], t, t + 6)
            for topology in TOPOLOGIES:
                with self.subTest(checkpoint=label, topology=topology):
                    state = copy(start)
                    native('ld6', topology).advance(*state, t, t + 6)
                    self.check(reference, state, label)

    def test_observed_seat_updates(self):
        from closed_loop_graph import MaterializedBackend
        for name in ('kuhn13', 'leduc'):
            python = MaterializedBackend(name)
            for topology in ('cpp-procedural', 'cpp-materialized'):
                with self.subTest(game=name, topology=topology):
                    compiled = CppBackend(name, None, topology)
                    logs = [], []
                    states = []
                    for backend, log in zip((python, compiled), logs):
                        state = random_state(python.counts, python.game.width, 3)
                        backend.advance(state, 5, 7, lambda t, s, root, q, w, _, log=log: log.append(
                            (t, s, root, q.copy(), w.copy())))
                        states.append(state)
                    self.check(*states, name)
                    for x, y in zip(*logs):
                        self.assertEqual(x[:2], y[:2])
                        self.assertTrue(bitwise(x[2], y[2]) and bitwise(x[3], y[3]) and bitwise(x[4], y[4]))


class Evaluation(unittest.TestCase):
    def test_best_responses_and_exploitability(self):
        for name in EXACT_GAMES:
            g = tree(name)
            profiles = [policy(np.zeros((len(g.counts), g.data[-1])), g.counts)]
            profiles += [random_policy(g.counts, g.data[-1], seed) for seed in range(3)]
            for k, p in enumerate(profiles):
                expected = best_responses(p, g.data)
                for topology in TOPOLOGIES:
                    with self.subTest(game=name, profile=k, topology=topology):
                        game = native(name, topology)
                        self.assertTrue(bitwise(game.best_responses(p), expected))
                        self.assertTrue(bitwise(game.exploit(p), exploit(p, g.data)))
                        self.assertTrue(bitwise(game.policy(p * 3. - 1.), policy(p * 3. - 1., g.counts)))

    def test_ld6_lp_value(self):
        """The independent sequence-form LP equilibrium: C++ best responses equal the repository's and
        bracket the game value 11/30; the root value under the LP profile is 11/30."""
        import ld6_reference as ref
        from ld6_verify import reference_rows, to_generic
        g = tree('ld6')
        game, _, x, y, summary = ref.reference()
        rows = reference_rows(g, game)
        lp = to_generic(g, rows, [ref.behavioural(game.seats[0], x), ref.behavioural(game.seats[1], y)])
        self.assertLess(abs(summary['lp_values'][0] - 11/30), 1e-15)
        _, root = evaluate(lp, forward(lp, g.data), g.data, 0)
        for topology in TOPOLOGIES:
            with self.subTest(topology=topology):
                values = native('ld6', topology).best_responses(lp)
                self.assertTrue(bitwise(values, best_responses(lp, g.data)))
                self.assertLess(abs(values[0] - 11/30), 1e-15)
                self.assertLess(abs(values[1] + 11/30), 1e-15)
                state = (lp.copy(), np.zeros_like(lp), np.zeros_like(lp), np.zeros_like(lp))
                value, _, _ = native('ld6', topology).seat_step(*state, 1, 0, 'pdcfr+')
                self.assertTrue(bitwise(value, root))
                self.assertLess(abs(value - 11/30), 1e-15)

    def test_ld6_pdcfr_trajectory(self):
        """Per-round deployed exploitability of the 132-round Q1 PDCFR+ run and its threshold crossings."""
        with np.load(Q1 / 'q1-pdcfr+' / 'curve.npz') as data:
            curve = data['average']
        g = tree('ld6')
        for topology in TOPOLOGIES:
            with self.subTest(topology=topology):
                game = native('ld6', topology)
                state = initial(g.counts, g.data[-1])
                scores = [game.exploit(state[0])]
                for t in range(1, len(curve)):
                    game.advance(*state, t - 1, t)
                    scores.append(game.exploit(game.policy(state[2])))
                self.assertTrue(bitwise(np.asarray(scores), curve))
                crossings = [int(np.argmax(np.asarray(scores) < level)) for level in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)]
                self.assertEqual(crossings, [13, 47, 56, 81, 132])
                with np.load(Q1 / 'q1-pdcfr+' / '1e-6.npz') as data:
                    for field, x in zip(FIELDS, state):
                        self.assertTrue(bitwise(x, data[field]), field)

    def test_ld6_cfr_plus_control(self):
        with np.load(Q1 / 'q1-cfr+' / 'curve.npz') as data:
            curve = data['average'][:257]
        g = tree('ld6')
        game = native('ld6', 'procedural')
        state = initial(g.counts, g.data[-1])
        scores = [game.exploit(state[0])]
        for t in range(1, len(curve)):
            game.advance(*state, t - 1, t, 'cfr+')
            scores.append(game.exploit(game.policy(state[2])))
        self.assertTrue(bitwise(np.asarray(scores), curve))


class Targets(unittest.TestCase):
    def python_benchmark(self, name):
        if name == 'ld6':
            from ld6_benchmark import LD6Benchmark
            return LD6Benchmark()
        from belief_bootstrap_game import Benchmark
        return Benchmark(name)

    def test_public_tables_and_targets(self):
        for name in EXACT_GAMES:
            reference = self.python_benchmark(name)
            policies = [random_policy(reference.game.counts, reference.width, seed) for seed in (0, 1)]
            policies.append(policy(np.zeros((len(reference.game.counts), reference.width)), reference.game.counts))
            for topology in ('cpp-procedural', 'cpp-materialized'):
                compiled = CppBenchmark(name, chart(name), topology)
                with self.subTest(game=name, topology=topology, part='tables'):
                    for attr in ('chance', 'prior', 'parent', 'depth', 'cfv_mask', 'legal', 'seat', 'valid'):
                        self.assertTrue(bitwise(getattr(compiled, attr), getattr(reference, attr)), attr)
                    self.assertEqual(compiled.scale, reference.scale)
                    self.assertEqual(compiled.ntypes, reference.ntypes)
                    self.assertEqual(compiled.matrix, reference.matrix)
                    for a, b in zip(compiled.levels, reference.levels):
                        self.assertTrue(np.array_equal(a, b))
                    if name == 'ld6':
                        self.assertTrue(bitwise(compiled.type_prefix, reference.type_prefix))
                        for a, b in zip(compiled.chance_factors, reference.chance_factors):
                            self.assertTrue(bitwise(a, b))
                for k, p in enumerate(policies):
                    with self.subTest(game=name, topology=topology, policy=k):
                        reach = reference.inputs(p)
                        self.assertTrue(bitwise(compiled.inputs(p), reach))
                        for a, b in zip(compiled.posterior(reach), reference.posterior(reach)):
                            self.assertTrue(bitwise(a, b))
                        if name == 'ld6':
                            for a, b in zip(compiled.posterior_factors(reach), reference.posterior_factors(reach)):
                                self.assertTrue(bitwise(a, b))
                        a, b = compiled.targets(p), reference.targets(p, reach)
                        for field in ('joint', 'fallback', 'reachable', 'weight', 'value', 'cfv', 'cfv_mask',
                                      'conditional', 'opponent_mass'):
                            x, y = getattr(a, field), getattr(b, field)
                            if y is None:
                                self.assertIsNone(x, field)
                            else:
                                self.assertTrue(bitwise(x, y), field)

    def test_procedural_benchmark_parity(self):
        from procedural_benchmark import ProceduralBenchmark
        for name in ('kuhn13', 'leduc'):
            reference = ProceduralBenchmark(name, chart(name))
            compiled = CppBenchmark(name, chart(name))
            p = random_policy(reference.game.counts, reference.width, 5)
            a, b = compiled.targets(p), reference.targets(p)
            for field in ('joint', 'value', 'cfv', 'conditional', 'opponent_mass'):
                self.assertTrue(bitwise(getattr(a, field), getattr(b, field)), (name, field))


class Loops(unittest.TestCase):
    def test_closed_loop_cpp_topologies(self):
        """ClosedLoop with the compiled backends reproduces the materialized Q3 run bitwise."""
        import torch
        from dataclasses import replace
        from closed_loop_cfr import ClosedLoop, Experiment
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for name in ('kuhn', 'leduc'):
            cfg = Experiment(name, 0, 'sparse', 4)
            left = ClosedLoop(cfg)
            rights = [ClosedLoop(replace(cfg, topology=t), chart(name)) for t in ('cpp-procedural', 'cpp-materialized')]
            for _ in range(2):
                left.update()
                expected = left.metrics()
                for right in rights:
                    right.update()
                    row = right.metrics()
                    with self.subTest(game=name, topology=right.cfg.topology):
                        for x, y in zip(left.state, right.state):
                            self.assertTrue(bitwise(x, y))
                        for key in ('current', 'deployed', 'exact_proposal', 'exact_average', 'current_mean_tv'):
                            self.assertEqual(expected[key], row[key], key)
                        for x, y in zip(left.current_net.parameters(), right.current_net.parameters()):
                            self.assertTrue(torch.equal(x, y))

    def test_three_headed_loop_cpp_topology(self):
        import torch
        from nnue_loop import Setup
        from nnue_topology_parity import window
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for other in ('cpp-procedural', 'cpp-materialized'):
            report = window(None, 'kuhn13', 0, Setup('D'), CHARTS / 'kuhn13.npz', 2, from_random=True, other=other)
            self.assertEqual(len(report), 2)
            for r in report:
                self.assertEqual(r['tensor_mismatches'], {}, other)
                self.assertEqual(r['row_mismatches'], {}, other)


if __name__ == '__main__':
    unittest.main()
