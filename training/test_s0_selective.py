# SPDX-License-Identifier: BSL-1.0
"""Exactness of the deterministic depth-first selective expansion / re-search interface (no performance claims).
Kuhn13 and Leduc, a few seconds."""

import unittest

import numpy as np

from native_search import load
from selective_expansion import SelectiveSearch

ns = load()


class Selective(unittest.TestCase):
    def test_depth_first_order_is_a_preorder(self):
        s = SelectiveSearch('leduc', 'd1')
        obs = list(range(ns.game_info('leduc')['observations']))
        order = s.order(obs[::-1])
        position = {o: k for k, o in enumerate(order)}
        for o in obs:                    # every public ancestor (path prefix) precedes its descendants
            for a in obs:
                if len(s.paths[a]) < len(s.paths[o]) and s.paths[o][:len(s.paths[a])] == s.paths[a]:
                    self.assertLess(position[a], position[o])
        self.assertEqual(order, s.order(obs))

    def test_no_uncertified_pruning_and_independent_certificates(self):
        s = SelectiveSearch('leduc', 'd2', tau=1e-2)
        record = s.run(rounds=8, max_expansions=3)
        for step in record['steps']:
            gaps = {o: g for o, (_, g) in step['certificate'].items()}
            self.assertEqual(sorted(gaps), sorted(step['frontier']))          # every frontier state is checked
            if step['expanded'] is not None:                                  # only an uncertified state is expanded
                self.assertGreater(gaps[step['expanded']], s.tau)
                bad = [o for o, g in gaps.items() if np.isfinite(g) and g > s.tau]
                self.assertEqual(step['expanded'], s.order(bad)[0])          # dfs rule
        # the final certificate, recomputed with a fresh Local and ranges
        local = ns.Local('leduc', s.horizon)
        rows = {r['observation']: np.asarray(r['rows']) for r in local.rows()}
        p = record['profile']
        for b in s.search.boundary_values(p, 0):
            o = int(b['observation'])
            gap = local.check(o, b['range0'], b['range1'], np.ascontiguousarray(p[rows[o]]))['gap']
            status = record['steps'][-1]['certificate'][o][0]
            self.assertEqual(status == 'certified', bool(np.isfinite(gap) and gap <= s.tau))
        self.assertEqual(record['certified'], not record['uncertified'])

    def test_expansion_to_the_full_game_and_determinism(self):
        runs = []
        for _ in range(2):
            s = SelectiveSearch('kuhn13', 'd1', tau=0.)                     # nothing certifies: expand to the end
            runs.append((s.run(rounds=4, max_expansions=50), s))
        (a, sa), (b, _) = runs
        self.assertEqual(sa.horizon, [])                                    # empty frontier = full game
        self.assertTrue(a['certified'])                                     # vacuous, by an empty frontier only
        self.assertEqual(a['expanded'], b['expanded'])
        self.assertTrue(np.array_equal(a['profile'], b['profile']))
        self.assertEqual(len(a['expanded']), len(set(a['expanded'])))

    def test_full_horizon_is_plain_search(self):
        s = SelectiveSearch('kuhn13', 'full')
        record = s.run(rounds=16, max_expansions=0)
        ref = ns.Search('kuhn13', 'materialized', 'full', 'nested', nested_iterations=256,
                        adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2, commitments=True))
        ref.advance(16)
        self.assertTrue(np.array_equal(record['profile'], ref.stitch_accumulated()))
        self.assertEqual(record['steps'][-1]['certificate'], {})

    def test_largest_gap_rule_is_deterministic(self):
        s = SelectiveSearch('leduc', 'd2', tau=1e-2, select='largest-gap')
        record = s.run(rounds=8, max_expansions=2)
        for step in record['steps']:
            if step['expanded'] is not None:
                gaps = [g for st, g in step['certificate'].values() if st == 'uncertified']
                self.assertEqual(step['certificate'][step['expanded']][1], max(gaps))


if __name__ == '__main__':
    unittest.main()
