# SPDX-License-Identifier: BSL-1.0
"""Minimal regression fixtures for native S0: changing beliefs, zero reach, asymmetric expansion, information-set
closure. Deterministic, under a second. Golden numbers live in results/native-s0/fixtures.json; regenerate them
(only after an intended semantic change) with `python training/test_s0_fixtures.py --regenerate`.

Exact properties checked besides the golden numbers (continuation fixed, Local.check):
  * beliefs: typed conditional values of seat s are invariant to rescaling either seat's range and to changing
    seat s's own range at all (they condition on the type and depend on the opponent's range only); the gap is
    invariant to rescaling;
  * zero reach: a type with zero own range but positive counterfactual mass keeps the value it has with a positive
    range; a type with zero mass reports 0; zero joint mass makes the gap undefined (NaN);
  * asymmetric expansion: one boundary state deepened, the rest kept: boundary depths differ, prefix + continuation
    rows still partition the game's rows;
  * information-set closure: for every tested horizon (balanced, round, deepened, random explicit cut sets) the
    prefix rows and the rows of each boundary state's continuation are disjoint and cover all rows, so no
    information set is split across the frontier.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

from native_search import load

ns = load()
FIXTURES = Path(__file__).resolve().parent.parent/'results'/'native-s0'/'fixtures.json'
CASES = (('kuhn13', 'd1'), ('leduc', 'd2'), ('leduc', 'round'))


def uniform_rows(name, rows):
    c = np.asarray(ns.game_info(name)['counts'])[rows]
    w = int(ns.game_info(name)['width'])
    p = np.zeros((len(rows), w))
    for i, k in enumerate(c):
        p[i, :k] = 1./k
    return p


def boundary(name, horizon):
    s = ns.Search(name, 'procedural', horizon, 'profile', blueprint=uniform_rows(name, np.arange(len(ns.game_info(name)['counts']))))
    return s, s.info()['boundary']


def belief_values(name, horizon):
    """Golden: per boundary state, values/gap of the uniform continuation at three deterministic range pairs."""
    loc = ns.Local(name, horizon)
    rows = {r['observation']: np.asarray(r['rows']) for r in loc.rows()}
    _, states = boundary(name, horizon)
    out = []
    g = np.random.default_rng(3)
    for b in states:
        o = int(b['observation'])
        p = uniform_rows(name, rows[o])
        for k in range(3):
            r0 = g.random(b['types'][0]) if k else np.ones(b['types'][0])
            r1 = g.random(b['types'][1]) if k else np.ones(b['types'][1])
            c = loc.check(o, r0, r1, p)
            out.append(dict(observation=o, values0=c['values0'].tolist(), values1=c['values1'].tolist(),
                            onpolicy0=c['onpolicy0'].tolist(), onpolicy1=c['onpolicy1'].tolist(),
                            gap=None if not np.isfinite(c['gap']) else float(c['gap'])))
    return out


def partition(name, horizon):
    search = ns.Search(name, 'procedural', horizon, 'profile',
                       blueprint=uniform_rows(name, np.arange(len(ns.game_info(name)['counts']))))
    n = len(ns.game_info(name)['counts'])
    seen = np.zeros(n, int)
    seen[np.asarray(search.info()['active'], bool)] += 1
    for r in ns.Local(name, horizon).rows():   # one continuation forest per boundary state
        seen[np.asarray(r['rows'])] += 1
    return seen


def golden():
    return {f'{n}/{h}': belief_values(n, h) for n, h in CASES}


class Beliefs(unittest.TestCase):
    def test_golden_values(self):
        stored = json.loads(FIXTURES.read_text())
        for key, rows in golden().items():
            for a, b in zip(rows, stored['beliefs'][key], strict=True):
                for k in ('values0', 'values1', 'onpolicy0', 'onpolicy1'):
                    np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-12, err_msg=f'{key} {k}')
                self.assertEqual(a['gap'] is None, b['gap'] is None)
                if a['gap'] is not None:
                    self.assertAlmostEqual(a['gap'], b['gap'], delta=1e-12)

    def test_invariances_and_zero_reach(self):
        g = np.random.default_rng(9)
        for name, horizon in CASES:
            loc = ns.Local(name, horizon)
            rows = {r['observation']: np.asarray(r['rows']) for r in loc.rows()}
            for b in boundary(name, horizon)[1]:
                o = int(b['observation'])
                p = uniform_rows(name, rows[o])
                r0, r1 = g.random(b['types'][0]) + .1, g.random(b['types'][1]) + .1
                base = loc.check(o, r0, r1, p)
                scaled = loc.check(o, 7.*r0, .3*r1, p)
                own = loc.check(o, g.random(b['types'][0]) + .1, r1, p)          # seat 0's own range changed
                for k in ('values0', 'values1'):
                    np.testing.assert_allclose(scaled[k], base[k], rtol=0, atol=1e-12)
                np.testing.assert_allclose(own['values0'], base['values0'], rtol=0, atol=1e-12)
                np.testing.assert_allclose(own['onpolicy0'], base['onpolicy0'], rtol=0, atol=1e-12)
                self.assertAlmostEqual(scaled['gap'], base['gap'], delta=1e-12)
                # zero own reach on one type: its value is unchanged (its mass depends on the opponent only)
                z = r0.copy()
                z[0] = 0.
                zero = loc.check(o, z, r1, p)
                self.assertGreater(zero['mass0'][0], 0.)
                self.assertAlmostEqual(zero['values0'][0], base['values0'][0], delta=1e-12)
                # zero mass: an opponent range of zero makes every value 0 and the gap undefined
                none = loc.check(o, r0, np.zeros_like(r1), p)
                self.assertTrue(np.all(none['mass0'] == 0) and np.all(none['values0'] == 0))
                self.assertTrue(np.isnan(none['gap']))


class Expansion(unittest.TestCase):
    def test_asymmetric_expansion_and_information_set_closure(self):
        horizons = [('kuhn13', 'd1'), ('kuhn13', 'd2'), ('leduc', 'd1'), ('leduc', 'd2'), ('leduc', 'round'),
                    ('ld6', 'd2')]
        for name, h in list(horizons[:5]):
            _, states = boundary(name, h)
            cut = [int(b['observation']) for b in states]
            deeper = list(ns.deepen_at(name, cut, cut[-1]))
            horizons.append((name, deeper))
            after = [int(b['observation']) for b in boundary(name, deeper)[1]]
            self.assertNotIn(cut[-1], after)                              # the deepened state is expanded ...
            self.assertTrue(set(cut[:-1]) <= set(after), (name, h))        # ... and only it (asymmetric)
        g = np.random.default_rng(4)
        for name in ('kuhn13', 'leduc'):
            labels = np.arange(ns.game_info(name)['observations'])
            for _ in range(5):                                           # random explicit cut sets
                horizons.append((name, sorted(g.choice(labels, size=max(1, len(labels)//4), replace=False).tolist())))
        for name, h in horizons:
            seen = partition(name, h)
            self.assertTrue(np.all(seen == 1), (name, h, np.unique(seen)))


if __name__ == '__main__':
    if '--regenerate' in sys.argv:
        FIXTURES.parent.mkdir(parents=True, exist_ok=True)
        FIXTURES.write_text(json.dumps(dict(beliefs=golden()), indent=1) + '\n')
    else:
        unittest.main()
