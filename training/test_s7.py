# SPDX-License-Identifier: BSL-1.0
"""S7 invariants: dataset split integrity (no leakage), target residuals, training reproducibility, exactness limits
of the S7 local solver, warm starts (S7e) and the window corrector (S7d)."""

import gzip
import io
import unittest
from pathlib import Path

import numpy as np
import torch

from native_search import load
from neural_boundary import CHECKPOINTS, FrozenNetwork, Provider
from search_contexts import KINDS, SPLITS, TARGET_MAX, TARGET_TOLERANCE

ns = load()
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT/'results'/'native-search'/'s7'/'s7a'
FILES = sorted(DATA.glob('*.npz'))


def contexts(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


class Dataset(unittest.TestCase):
    def test_splits_are_trajectory_disjoint_and_never_contain_the_benchmark(self):
        self.assertTrue(FILES)
        for path in FILES:
            d = contexts(path)
            split, seed, kind = d['split'], d['seed'], d['kind']
            train = split == SPLITS.index('train')
            self.assertTrue(set(seed[train].tolist()) <= {-1, 1, 2})
            self.assertTrue(set(seed[split == SPLITS.index('heldout')].tolist()) <= {3, 4})
            self.assertTrue(set(seed[split == SPLITS.index('benchmark')].tolist()) == {0})
            test = split == SPLITS.index('test')
            self.assertTrue(set(KINDS[k] for k in kind[test]) <= {'perturbed', 'dirichlet'})
            self.assertFalse(np.any(np.isin(kind[~test], [KINDS.index('perturbed'), KINDS.index('dirichlet')])))
            # identical inputs across splits (degenerate ranges) are counted and excluded from every evaluation
            from search_evaluation import selection
            from search_training import duplicates
            dup = duplicates(d)
            self.assertLess(dup.sum(), 0.1*len(dup), path.name)   # LD6 d2: forced obs-2 contexts often equal the prior
            game, cut = path.stem.split('-')
            sel = selection(game, {cut: d})[cut]
            self.assertFalse(np.any(dup[sel]))

    def test_targets_reach_the_stated_residual_or_the_iteration_cap(self):
        for path in FILES:
            d = contexts(path)
            g, it = d['target_gap'], d['target_iterations']
            ok = ~np.isfinite(g) | (g <= TARGET_TOLERANCE) | (it == TARGET_MAX)
            self.assertTrue(np.all(ok), path.name)

    def test_typed_best_response_targets_bound_on_policy_targets(self):
        # S7f semantics: per type with positive counterfactual mass, the typed BR value against the other seat's
        # continuation is at least the on-policy value (exactly, not only at equilibrium); undefined values are 0
        for path in FILES:
            d = contexts(path)
            defined = d['mass'] > 0
            self.assertGreaterEqual((d['br'] - d['onpolicy'])[defined].min(), -1e-12, path.name)
            self.assertTrue(np.all(d['br'][~defined] == 0) and np.all(d['onpolicy'][~defined] == 0), path.name)

    def test_stored_targets_check_exactly(self):
        path = DATA/'leduc-d2.npz'
        d = contexts(path)
        local = ns.Local('leduc', 'd2')
        boundary = {b['observation']: b for b in ns.Search('leduc', 'procedural', 'd2', 'profile').info()['boundary']}
        rng = np.random.default_rng(0)
        for k in rng.choice(np.flatnonzero(np.isfinite(d['target_gap'])), 25, replace=False):
            o = int(d['observation'][k])
            r = [np.ascontiguousarray(d['range'][k, s, np.asarray(boundary[o][f'channels{s}'])]) for s in (0, 1)]
            pol = d['policy'][d['policy_offset'][k]:d['policy_offset'][k + 1]].astype(float)
            chk = local.check(o, r[0], r[1], np.ascontiguousarray(pol))
            self.assertLess(abs(chk['gap'] - d['target_gap'][k]), 1e-5)   # float32 storage of the policy


class Training(unittest.TestCase):
    def test_tiny_training_run_is_reproducible(self):
        from search_training import Trainer, load_contexts
        data = load_contexts('leduc', ['d2'])
        states = []
        for _ in range(2):
            t = Trainer('leduc', 0, 'weighted', data=data, recipe=dict(fits=2, steps=4, batch=16))
            t.fit(0)
            t.fit(1)
            buf = io.BytesIO()
            torch.save(t.net.state_dict(), buf)
            states.append({k: v.clone() for k, v in t.net.state_dict().items()})
        for k in states[0]:
            self.assertTrue(torch.equal(states[0][k], states[1][k]), k)


class Exactness(unittest.TestCase):
    def test_local_solve_equals_the_nested_solver(self):
        b = ns.Search('leduc', 'procedural', 'round', 'profile').info()['boundary'][3]
        o = b['observation']
        r0, r1 = np.linspace(.1, 1, b['types'][0]), np.linspace(1, .2, b['types'][1])
        a = ns.nested_solve('leduc', 'round', o, r0, r1, 48)
        loc = ns.Local('leduc', 'round').solve(o, r0, r1, 48)
        self.assertEqual(a['gap'], loc['gap'])
        np.testing.assert_array_equal(a['values0'], loc['values0'])

    def test_window_without_an_inner_cut_is_the_exact_corrective_solve(self):
        for game, cut in (('leduc', 'round'), ('ld6', 'd2')):
            b = ns.Search(game, 'procedural', cut, 'profile').info()['boundary'][0]
            o = b['observation']
            r0, r1 = np.linspace(.2, 1, b['types'][0]), np.linspace(1, .3, b['types'][1])
            full = ns.local_solve(game, cut, o, r0, r1, 24)
            win = ns.window_correct(game, cut, o, r0, r1, 'full', 24, lambda q: [])
            self.assertTrue(np.array_equal(win['policy'], full['policy']))
            self.assertEqual(win['inner'], [])

    def test_warm_start_limits(self):
        b = ns.Search('leduc', 'procedural', 'round', 'profile').info()['boundary'][2]
        o = b['observation']
        r0, r1 = np.linspace(.3, 1, b['types'][0]), np.linspace(1, .5, b['types'][1])
        loc = ns.Local('leduc', 'round')
        cold = loc.solve(o, r0, r1, 64)
        zero = np.zeros_like(cold['policy'])
        self.assertTrue(np.array_equal(loc.solve(o, r0, r1, 64, init_policy=zero)['policy'], cold['policy']))
        # never-accept limit of every warm start: tolerance 0 runs to the maximum
        for kw in (dict(init_policy=cold['policy']), dict(init_policy=cold['policy'], regret_scale=16., clock=16)):
            s = loc.solve(o, r0, r1, 64, 0., 16, **kw)
            self.assertEqual(s['iterations'], 64)
            self.assertFalse(s['accepted_early'])

    def test_search_warm_start_modes_reduce_to_s6(self):
        net = FrozenNetwork(ROOT/CHECKPOINTS['leduc'][0])
        runs = []
        for extra in (dict(), dict(regret_scale=0., clock=0)):
            s = ns.Search('leduc', 'materialized', 'round', 'nested', nested_iterations=64,
                          adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2, neural=True, neural_init=True, forget=True,
                                        **extra))
            s.set_neural(Provider(net, s))
            s.advance(6)
            runs.append(s.stitch_accumulated())
        self.assertTrue(np.array_equal(runs[0], runs[1]))
        # never-accept limit with compatible regrets: nothing accepted, all solves at the maximum
        s = ns.Search('leduc', 'materialized', 'round', 'nested', nested_iterations=32,
                      adaptive=dict(rule=0, low=16, check=16, tolerance=0., neural=True, neural_init=True, forget=True,
                                    regret_scale=16., clock=16))
        s.set_neural(Provider(net, s))
        s.advance(4)
        w = s.work()
        self.assertEqual(w['neural_accepted'] + w['early_accepted'], 0)
        self.assertEqual(w['nested_iterations'], 32*w['nested_solves'])


if __name__ == '__main__':
    unittest.main()
