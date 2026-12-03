# SPDX-License-Identifier: BSL-1.0
"""Independent exact-oracle tests for native S0: growing trees, frontier replacement, optimizer-state reuse.

Small games (Kuhn 3/13, Leduc), deterministic, seconds. Oracles are independent of the search code:
  * brute force: `brute_counterfactual_values` enumerates histories of the full game (no forest, no horizon);
  * LP: the sequence-form LP value and its equilibrium (`pinned_root_oracle`, HiGHS) and the stored references.
"""

import unittest

import numpy as np

from native_search import load

ns = load()
GAMES = ('kuhn', 'kuhn13', 'leduc')


def counts(name):
    return np.asarray(ns.game_info(name)['counts'])


def dirichlet(name, seed):
    c = counts(name)
    g = np.random.default_rng(seed)
    p = np.zeros((len(c), int(ns.game_info(name)['width'])))
    for i, k in enumerate(c):
        p[i, :k] = g.dirichlet(np.ones(k))
    return p


def cut_of(search):
    return [int(b['observation']) for b in search.info()['boundary']]


def growth(name, start='d1'):
    """Horizons grown one public boundary state at a time (the first cut state deepened) until the full game."""
    horizon = cut_of(ns.Search(name, 'procedural', start, 'profile', blueprint=dirichlet(name, 0)))
    out = [horizon]
    while horizon:
        horizon = list(ns.deepen_at(name, horizon, horizon[0]))
        out.append(horizon)
    return out


def reference(name):
    with np.load(f'../results/native-search/reference/{name}.npz') as r:
        return r['policy'], float(r['exploit'])


def lp_value(name):
    from four_quadrant_cfr import materialized
    from pinned_root_oracle import PinnedOracle
    return float(PinnedOracle(materialized(name)).equilibrium.value)


class GrowingTree(unittest.TestCase):
    def test_frontier_replacement_preserves_prefix_counterfactual_values(self):
        """Under a fixed continuation profile, every grown (unbalanced) horizon gives the prefix rows exactly the
        full game's counterfactual values (brute force), and the root value of the full game."""
        for name in GAMES:
            p = dirichlet(name, 1)
            brute = [ns.brute_counterfactual_values(name, p, s) for s in (0, 1)]
            roots = [ns.counterfactual_values(name, p, s)[0] for s in (0, 1)]
            steps = growth(name)
            self.assertGreater(len(steps), 2, name)
            for h in steps:
                search = ns.Search(name, 'procedural', h if h else 'full', 'profile', blueprint=p)
                active = np.asarray(search.info()['active'], bool)
                for s in (0, 1):
                    root, q = search.seat_backup(p, s)
                    self.assertLess(np.abs(q[active] - brute[s][active]).max(), 1e-12, (name, h, s))
                    self.assertAlmostEqual(root, roots[s], delta=1e-12)

    def test_equilibrium_frontier_makes_the_prefix_an_equilibrium(self):
        """Frontier replaced by an (LP-verified) equilibrium continuation: at every third grown horizon the prefix root
        values of both seat backups (seat-0 units) are the LP game value, within the reference's exploitability."""
        for name in ('kuhn13', 'leduc'):
            p, eps = reference(name)
            value = lp_value(name)
            for h in growth(name)[::3]:
                search = ns.Search(name, 'procedural', h if h else 'full', 'profile', blueprint=p)
                root0, q0 = search.seat_backup(p, 0)
                self.assertAlmostEqual(root0, value, delta=2*eps + 1e-9)
                root1, _ = search.seat_backup(p, 1)
                self.assertAlmostEqual(root1, value, delta=2*eps + 1e-9)   # both backups report the root in seat-0 units


class StateReuse(unittest.TestCase):
    """Optimizer-state TRANSPORT parity only: bitwise carry under tree expansion and bitwise export/resume. Transport
    parity does not imply convergence: nothing here shows that PDCFR+ still converges (or how fast) after the tree
    changed under carried regrets, averages and clocks. Correctness rests on exact checks of the deployed result
    (brackets, exploitability), which hold for any profile."""

    def search(self, name, horizon='d1'):
        return ns.Search(name, 'procedural', horizon, 'nested', nested_iterations=64)

    def test_resume_from_exported_state_is_bitwise_identical(self):
        for name, horizon in (('kuhn', 'd1'), ('leduc', 'round')):
            a = self.search(name, horizon)
            a.advance(6)
            b = self.search(name, horizon)
            b.advance(3)
            st = b.state()
            c = self.search(name, horizon)
            c.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                        st['evaluator'], st['work'])
            c.advance(3)
            sa, sc = a.state(), c.state()
            for k in ('current', 'regret', 'average', 'innovation', 'clock'):
                self.assertTrue(np.array_equal(sa[k], sc[k]), (name, k))
            self.assertEqual(sa['rounds'], sc['rounds'])
            self.assertTrue(np.array_equal(a.stitch(), c.stitch()))

    def test_transfer_under_growth_carries_exactly_the_compatible_rows(self):
        # Kuhn13 d2 has compatible rows (subtrees without a cut); in Leduc every prefix row reaches the cut
        for name, horizon in (('kuhn13', 'd2'), ('leduc', 'd1')):
            old = self.search(name, horizon)
            old.advance(4)
            st = old.state()
            grown = list(ns.deepen_at(name, cut_of(old), cut_of(old)[0]))
            for mode in ('cold', 'compatible', 'all'):
                new = self.search(name, grown)
                carried = np.asarray(new.transfer(old, mode))
                after = new.state()
                compatible = np.asarray(old.info()['compatible'], bool)
                if mode == 'cold':
                    self.assertEqual(len(carried), 0)
                elif mode == 'compatible':
                    self.assertEqual(len(carried) > 0, name == 'kuhn13')
                    self.assertTrue(np.all(compatible[carried]))
                else:
                    self.assertGreater(len(carried), 0)
                for k in ('regret', 'average', 'innovation'):
                    self.assertTrue(np.array_equal(after[k][carried], st[k][carried]), (name, mode, k))
                self.assertTrue(np.array_equal(after['clock'][carried], st['clock'][carried]))
                active = np.asarray(new.info()['active'], bool)
                fresh = np.setdiff1d(np.flatnonzero(active), carried)
                self.assertTrue(np.all(after['regret'][fresh] == 0) and np.all(after['average'][fresh] == 0))

    def test_grown_search_converges_to_the_lp_value(self):
        """Exact nested frontier, grown once with compatible reuse: the deployed profile's BR bracket contains the
        LP value (exact, holds for any profile). The observed decrease of exploitability is a sanity check of this
        instance, not a convergence guarantee under expansion."""
        value = lp_value('kuhn13')
        old = self.search('kuhn13')
        old.advance(32)
        new = self.search('kuhn13', list(ns.deepen_at('kuhn13', cut_of(old), cut_of(old)[0])))
        new.transfer(old, 'compatible')
        ex = []
        for _ in range(2):
            new.advance(64)
            p = new.stitch_accumulated()
            b0, b1 = ns.best_responses('kuhn13', p)
            self.assertLessEqual(-b1, value + 1e-12)
            self.assertGreaterEqual(b0, value - 1e-12)
            ex.append(ns.exploit('kuhn13', p))
        self.assertLess(ex[1], ex[0])
        self.assertLess(ex[1], 2e-2)


if __name__ == '__main__':
    unittest.main()
