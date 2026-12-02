# SPDX-License-Identifier: BSL-1.0
"""S6 invariants: frozen-network parity, on-demand reconstruction without a cache, never-accept limits, resume."""

import unittest
from pathlib import Path

import numpy as np

from native_search import contiguous, load
from neural_boundary import CHECKPOINTS, FrozenNetwork, Provider

ns = load()
ROOT = Path(__file__).resolve().parent.parent
NETS = {}


def network(game, k=0):
    if (game, k) not in NETS:
        NETS[(game, k)] = FrozenNetwork(ROOT/CHECKPOINTS[game][k])
    return NETS[(game, k)]


def search(game, horizon, provider='net', **adaptive):
    a = dict(rule=0, low=16, check=16, tolerance=1e-2)
    a.update(adaptive)
    s = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=64, adaptive=a)
    if provider == 'net':
        s.set_neural(Provider(network(game), s))
    elif provider == 'uniform':
        s.set_neural(Provider(network(game), s, uniform=True))
    return s


def same(a, b):
    sa, sb = a.state(), b.state()
    return all(sa[k].tobytes() == sb[k].tobytes() for k in ('current', 'regret', 'average', 'innovation')) \
        and a.stitch_accumulated().tobytes() == b.stitch_accumulated().tobytes()


class Parity(unittest.TestCase):
    def test_native_rows_observations_and_channels_are_the_training_chart(self):
        for game in ('kuhn13', 'leduc'):
            net = network(game)
            info = ns.game_info(game)
            np.testing.assert_array_equal(info['groups'][:, 0], net.game.row_obs)
            np.testing.assert_array_equal(info['groups'][:, 1], net.game.row_rank)
            s = ns.Search(game, 'procedural', 'd2', 'profile')
            for b in s.info()['boundary']:
                C = np.zeros((net.T, net.T))
                for h, c in enumerate(b['chance']):
                    C[b['channels0'][b['type0'][h]], b['channels1'][b['type1'][h]]] += c
                np.testing.assert_allclose(C, net.game.chance[b['observation']], rtol=0, atol=1e-15)

    def test_search_path_forward_equals_the_training_path(self):
        net = network('leduc')
        p = contiguous(net.run.snapshot_policy())
        reach = net.game.inputs(p)*net.type_mask
        full = net.forward_all(reach)
        for level in net.game.levels:
            sub = net.forward(level, reach[level])
            np.testing.assert_allclose(sub['values'].numpy(), full['values'].numpy()[level], rtol=0, atol=1e-14)
            np.testing.assert_allclose(sub['policy'].numpy(), full['policy'].numpy()[level], rtol=0, atol=1e-14)

    def test_boundary_units_match_the_procedural_targets(self):
        net = network('leduc')
        p = contiguous(net.run.snapshot_policy())
        t = net.game.targets(p)
        typed = ns.Search('leduc', 'procedural', 'round', 'typed-profile', blueprint=p)
        boundary = {b['observation']: b for b in typed.info()['boundary']}
        for seat in (0, 1):
            for d in typed.boundary_values(p, seat):
                o = d['observation']
                for s in (0, 1):
                    ch = np.asarray(boundary[o][f'channels{s}'])
                    m = d[f'mass{s}'] > 0
                    np.testing.assert_allclose(d[f'values{s}'][m], net.scale*t.conditional[o, s, ch, 0][m],
                                               rtol=0, atol=1e-13)
        # and the evaluator returns scale x the value head at the channel ranges
        req = [dict(observation=o, range0=np.ones(len(b['channels0'])), range1=np.ones(len(b['channels1'])))
               for o, b in boundary.items()]
        vals = net.values(boundary, req)
        for k, r in enumerate(req):
            b = boundary[r['observation']]
            out = net.forward([r['observation']], net.channel_ranges(b, r['range0'], r['range1'])[None])
            for s in (0, 1):
                np.testing.assert_allclose(vals[k][s], net.scale*out['values'].numpy()[0, s, b[f'channels{s}']],
                                           rtol=0, atol=1e-14)


class Reconstruction(unittest.TestCase):
    def test_uniform_initialization_reproduces_a_fresh_solve_bitwise(self):
        # never-accept limit (tau = 0): every state is solved to the maximum; the warm start with uniform rows is the
        # fresh solve, so the run equals the S4 never-accept limit (= always-solve) bitwise
        a = search('leduc', 'round', provider=None, tolerance=0., reuse=False, forget=True)
        b = search('leduc', 'round', provider='uniform', tolerance=0., neural=True, neural_init=True, forget=True)
        a.advance(6)
        b.advance(6)
        self.assertTrue(same(a, b))
        self.assertEqual(b.work()['neural_accepted'], 0)

    def test_never_accept_limit_of_every_neural_mode(self):
        runs = {}
        for name, kw in (('candidate', dict(neural=True)), ('init', dict(neural=True, neural_init=True)),
                         ('values', dict(neural=True, neural_init=True, neural_values=True))):
            s = search('leduc', 'round', tolerance=0., forget=True, **kw)
            s.advance(5)
            w = s.work()
            self.assertEqual(w['neural_accepted'] + w['neural_candidates'] + w['early_accepted'] + w['neural_values_used'], 0)
            self.assertEqual(w['neural_calls'], 10)  # one provider call per seat update
            runs[name] = s
        cold = search('leduc', 'round', provider=None, tolerance=0., reuse=False, forget=True)
        cold.advance(5)
        self.assertTrue(same(runs['candidate'], cold))   # no warm start: the cold never-accept limit
        self.assertTrue(same(runs['init'], runs['values']))  # values are never used without acceptance

    def test_reconstruction_is_on_demand_without_a_continuation_cache(self):
        for kw in (dict(neural=True), dict(neural=True, neural_init=True), dict(neural=True, neural_values=True)):
            a = search('leduc', 'round', forget=True, **kw)
            b = search('leduc', 'round', forget=False, **kw)  # solvers keep their last solution: must not matter
            a.advance(12)
            b.advance(12)
            self.assertTrue(same(a, b))
            self.assertGreater(a.work()['neural_candidates'], 0)
        # a fresh network object (no state) gives the same trajectory
        c = search('leduc', 'round', provider=None, neural=True, forget=True)
        c.set_neural(Provider(FrozenNetwork(ROOT/CHECKPOINTS['leduc'][0]), c))
        c.advance(12)
        d = search('leduc', 'round', neural=True, forget=True)
        d.advance(12)
        self.assertTrue(same(c, d))

    def test_resume_parity(self):
        kw = dict(neural=True, neural_init=True, forget=True, commitments=True)
        a = search('leduc', 'd2', **kw)
        a.advance(10)
        b = search('leduc', 'd2', **kw)
        b.advance(4)
        st = b.state()
        c = search('leduc', 'd2', **kw)
        c.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                    evaluator=st['evaluator'], work=st['work'])
        c.advance(6)
        self.assertTrue(same(a, c))
        for x, y in zip(a.commitments(), c.commitments()):
            self.assertEqual(x['bound0'].tobytes(), y['bound0'].tobytes())
        self.assertEqual(a.work()['neural_accepted'], c.work()['neural_accepted'])


if __name__ == '__main__':
    unittest.main()
