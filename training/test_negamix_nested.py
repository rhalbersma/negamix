"""Structural tests for compositional nested search. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_negamix import cached_profile, prefix, proposal
from generic_neural_tree import best_responses, policy
import negamix_nested as nn
from nested_fixtures import (aggregate_counterexample, guessing_counterexample, random_game,
                             random_perfect, sibling_counterexample)

TOL = 1e-12


def random_policy(game, seed):
    return policy(np.random.default_rng(seed).random((len(game.counts), game.data[-1])), game.counts)


def walk(game, topo, region, depth, out):
    layout = nn.region_layout(game, topo, region, depth)
    out.append(layout)
    for kid in layout.children:
        walk(game, topo, kid, depth, out)
    return out


def infoset(game, observation, channel=0):
    return int(np.flatnonzero((game.groups[:, 0] == observation) & (game.groups[:, 1] == channel))[0])


def games():
    yield from ((name, load_game(name)) for name in GAMES_ORDER)
    for seed in range(6):
        yield f'random{seed}', random_game(seed, hidden=.4, depth=4)


class Structure(unittest.TestCase):
    def test_regions_partition_histories(self):
        for name, game in games():
            topo = nn.Topology.of(game)
            root = nn.close_region(game, topo, [0])
            for depth in (1, 2, 3):
                layouts = walk(game, topo, root, depth, [])
                owner = np.zeros(len(game.data[1]), dtype=int)
                for lay in layouts:
                    owner[lay.nodes[lay.kinds != -3]] += 1
                    inside = lay.region.mask
                    for i in lay.region.infos:
                        self.assertTrue(np.all(inside[topo.members[i]]), (name, depth))
                np.testing.assert_array_equal(owner, 1, err_msg=f'{name} depth {depth}')

    def test_composed_maps_match_explicit(self):
        for name, game in games():
            topo = nn.Topology.of(game)
            root = nn.close_region(game, topo, [0])
            p = random_policy(game, 3)
            for depth in (1, 2):
                session = nn.Session(game, topo, depth)
                for lay in walk(game, topo, root, depth, []):
                    session.layouts[lay.region.key] = lay
                for lay in walk(game, topo, root, depth, []):
                    for hero in (0, 1):
                        kids = [nn.collapsed_of(session, k, p, hero) for k in lay.children]
                        composed = nn.prefix_map(game, topo, lay, p, hero, kids)
                        explicit = nn.explicit_map(game, topo, lay.region,
                                                   *nn.full_region_nodes(game, lay.region),
                                                   lay.live, p, hero)
                        self.assertLess(np.abs((composed.matrix - explicit.matrix).toarray()).max(), 1e-15,
                                        (name, depth))
                        folded = nn.collapse(game, topo, lay.region, composed, p)
                        frozen = nn.explicit_map(game, topo, lay.region,
                                                 *nn.full_region_nodes(game, lay.region),
                                                 np.empty(0, dtype=np.int64), p, hero)
                        self.assertLess(np.abs((folded.matrix - frozen.matrix).toarray()).max(), 1e-15)

    def test_root_local_response_is_best_response(self):
        for name, game in games():
            topo = nn.Topology.of(game)
            root = nn.close_region(game, topo, [0])
            p = random_policy(game, 5)
            br = best_responses(p, game.data)
            for hero in (0, 1):
                msg = nn.root_message(game, topo, root, p, hero)
                np.testing.assert_allclose(msg.window, [br[1-hero]], atol=1e-13)

    def test_windows_compose(self):
        for name, game in games():
            topo = nn.Topology.of(game)
            root = nn.close_region(game, topo, [0])
            p = random_policy(game, 7)
            for depth in (1, 2):
                session = nn.Session(game, topo, depth)
                lay = session.layout(root)
                for hero in (0, 1):
                    msg = nn.root_message(game, topo, root, p, hero)
                    terms = nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, hero)
                    kids = [nn.collapsed_of(session, k, p, hero) for k in lay.children]
                    for mode in ('tight', 'gap'):
                        msgs = nn.child_messages(game, lay, msg, p, terms, kids, mode)
                        x = nn.realization(p, game.seats, game.data[7], game.counts, game.data[-1], hero)
                        total = terms.matrix @ x
                        for m in msgs:
                            plug = np.zeros_like(total)
                            plug[m.opponents] = m.window
                            total = total + plug
                        pre = lay.live[game.seats[lay.live] != hero]
                        agg, _ = nn._aggregate(total, np.zeros_like(total), np.sort(pre)[::-1].copy(),
                                               game.data[7], game.counts, game.data[-1])
                        self.assertLessEqual(agg[0], msg.window[0] + 1e-12, (name, depth, mode))


class Counterexamples(unittest.TestCase):
    def test_aggregate_security_is_insufficient(self):
        game = aggregate_counterexample()
        topo = nn.Topology.of(game)
        h, o = infoset(game, 1), infoset(game, 0)
        p = np.zeros((2, 2))
        p[o] = [.5, .5]
        p[h] = [1., 0.]
        candidate = p.copy()
        candidate[h] = [0., 1.]
        self.assertAlmostEqual(best_responses(p, game.data)[1], 2.)
        root = nn.close_region(game, topo, [0])
        lay = nn.region_layout(game, topo, root, 1)
        kid = lay.children[0]
        msg = nn.root_message(game, topo, root, p, 0)
        terms = nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0)
        session = nn.Session(game, topo, 1)
        kids = [nn.collapsed_of(session, kid, p, 0)]
        model = nn.prefix_map(game, topo, nn.region_layout(game, topo, kid, None), p, 0, [])
        local = lambda q: nn.local_values(game, kid, 0, model.matrix @ nn.realization(
            q, game.seats, game.data[7], game.counts, game.data[-1], 0))[0][[1+o*2, 2+o*2]]
        # A summed (root-average style) local criterion accepts the replacement...
        self.assertLess(local(candidate).sum(), local(p).sum())
        # ...but the global best response rises from 2 to 2.5.
        self.assertAlmostEqual(best_responses(candidate, game.data)[1], 2.5)
        tight = nn.child_messages(game, lay, msg, p, terms, kids, 'tight')[0]
        out, cert = nn.certify_region(game, kid, model, tight, p, candidate, np.array([h]))
        self.assertFalse(cert.accepted)
        gap = nn.child_messages(game, lay, msg, p, terms, kids, 'gap')[0]
        out, cert = nn.certify_region(game, kid, model, gap, p, candidate, np.array([h]))
        self.assertTrue(cert.accepted)
        self.assertLessEqual(best_responses(out, game.data)[1], 2. + TOL)

    def _guessing(self):
        game = guessing_counterexample()
        topo = nn.Topology.of(game)
        e0, e1 = infoset(game, 0, 0), infoset(game, 0, 1)
        s0, s1 = infoset(game, 1, 0), infoset(game, 1, 1)
        p = np.full((len(game.counts), 2), .5)
        return game, topo, (e0, e1, s0, s1), p

    def test_changing_reach_invalidates_child_certificate(self):
        game, topo, (e0, e1, s0, s1), p = self._guessing()
        p[e0], p[e1] = [.9, .1], [0., 1.]
        p[s0], p[s1] = [1., 0.], [1., 0.]
        self.assertAlmostEqual(best_responses(p, game.data)[1], .5)
        root = nn.close_region(game, topo, [0])
        lay = nn.region_layout(game, topo, root, 1)
        kid = lay.children[0]
        session = nn.Session(game, topo, 1)
        stale = nn.collapsed_of(session, kid, p, 0)
        msg = nn.child_messages(game, lay, nn.root_message(game, topo, root, p, 0), p,
                                nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0),
                                [stale], 'tight')[0]
        kid_lay = nn.region_layout(game, topo, kid, None)
        child_model = nn.prefix_map(game, topo, kid_lay, p, 0, [])
        separate = p.copy()
        separate[s1] = [0., 1.]
        p1, cert = nn.certify_region(game, kid, child_model, msg, p, separate, np.array([s0, s1]))
        self.assertTrue(cert.accepted)
        self.assertLessEqual(best_responses(p1, game.data)[1], .075 + TOL)
        # Full separation is also inside the child's window at the issued reach.
        xs = nn.realization(separate, game.seats, game.data[7], game.counts, game.data[-1], 0)
        local = nn.local_values(game, kid, 0, child_model.matrix @ xs)[0][msg.opponents]
        self.assertTrue(np.all(local <= msg.window + TOL))
        p1 = separate
        after_child = best_responses(p1, game.data)[1]
        self.assertAlmostEqual(after_child, .075)
        moved = p1.copy()
        moved[e0], moved[e1] = [0., 1.], [.9, .1]
        # Reach changed: the child's message must not be reused.
        with self.assertRaises(nn.StaleCertificate):
            msg.check(game, moved)
        # The parent may not certify with the child's pre-replacement map.
        with self.assertRaises(nn.StaleCertificate):
            nn.prefix_map(game, topo, lay, p1, 0, [stale])
        # Forcing the stale map would accept a parent change that raises the best response.
        terms = nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p1, 0)
        forced = nn.ResponseMap(0, (terms.matrix + stale.matrix).tocsr(), np.array([s0, s1]),
                                nn.digest(p1[[s0, s1]]))
        xm = nn.realization(moved, game.seats, game.data[7], game.counts, game.data[-1], 0)
        claimed = nn.local_values(game, root, 0, forced.matrix @ xm)[0][0]
        self.assertLessEqual(claimed, .5 + TOL)                         # stale map: "no worse than .5"
        self.assertGreater(best_responses(moved, game.data)[1], .5 + 1e-3)   # actual: .5025
        # With the current composed child map the parent certificate is sound.
        current = nn.collapse(game, topo, kid, child_model.__class__(
            0, nn.prefix_map(game, topo, kid_lay, p1, 0, []).matrix, np.empty(0, dtype=np.int64),
            nn.digest(p1[np.empty(0, dtype=np.int64)])), p1)
        model = nn.prefix_map(game, topo, lay, p1, 0, [current])
        good, _ = nn.certify_region(game, root, model, nn.root_message(game, topo, root, p1, 0),
                                    p1, moved, np.array([e0, e1]))
        self.assertLessEqual(best_responses(good, game.data)[1], after_child + TOL)

    def test_zero_reach_certificate_is_vacuous(self):
        game, topo, (e0, e1, s0, s1), p = self._guessing()
        p[e0], p[e1] = [1., 0.], [0., 1.]
        p[s0], p[s1] = [1., 0.], [1., 0.]
        root = nn.close_region(game, topo, [0])
        lay = nn.region_layout(game, topo, root, 1)
        kid = lay.children[0]
        session = nn.Session(game, topo, 1)
        msg = nn.child_messages(game, lay, nn.root_message(game, topo, root, p, 0), p,
                                nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0),
                                [nn.collapsed_of(session, kid, p, 0)], 'gap')[0]
        model = nn.prefix_map(game, topo, nn.region_layout(game, topo, kid, None), p, 0, [])
        edit = p.copy()
        edit[s0] = [0., 1.]
        out, _ = nn.certify_region(game, kid, model, msg, p, edit, np.array([s0, s1]))
        np.testing.assert_array_equal(out[s0], p[s0])
        # The edit is invisible at zero reach but harmful once the branch activates.
        self.assertAlmostEqual(best_responses(edit, game.data)[1], best_responses(p, game.data)[1])
        on, edit_on = p.copy(), edit.copy()
        on[e0] = edit_on[e0] = [0., 1.]
        self.assertGreater(best_responses(edit_on, game.data)[1], best_responses(on, game.data)[1] + .02)
        with self.assertRaises(nn.StaleCertificate):
            msg.check(game, on)

    def test_sibling_slack_must_be_split(self):
        game = sibling_counterexample()
        topo = nn.Topology.of(game)
        o, k1, k2 = infoset(game, 0), infoset(game, 1), infoset(game, 2)
        p = np.zeros((3, 2))
        p[o] = [.5, .5]
        p[k1] = p[k2] = [1., 0.]
        self.assertAlmostEqual(best_responses(p, game.data)[1], 3.)
        root = nn.close_region(game, topo, [0])
        lay = nn.region_layout(game, topo, root, 1)
        session = nn.Session(game, topo, 1)
        kids = [nn.collapsed_of(session, k, p, 0) for k in lay.children]
        msgs = nn.child_messages(game, lay, nn.root_message(game, topo, root, p, 0), p,
                                 nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0),
                                 kids, 'gap')
        np.testing.assert_allclose([m.window[0] for m in msgs], [1.5, 1.5])

        def at_window(window):
            # Local response of each kid is .5*(1+4t) for Y-probability t.
            t = min(1., (window/.5 - 1.)/4.)
            q = p.copy()
            q[k1] = q[k2] = [1.-t, t]
            return best_responses(q, game.data)[1]
        self.assertLessEqual(at_window(msgs[0].window[0]), 3. + TOL)
        self.assertGreater(at_window(.5 + 2.), 3. + 1.)   # each kid given the full slack

    def test_stale_detection(self):
        game, topo, (e0, e1, s0, s1), p = self._guessing()
        p[e0], p[e1] = [.5, .5], [0., 1.]
        root = nn.close_region(game, topo, [0])
        lay = nn.region_layout(game, topo, root, 1)
        kid = lay.children[0]
        session = nn.Session(game, topo, 1)
        cmap = nn.collapsed_of(session, kid, p, 0)
        msg = nn.child_messages(game, lay, nn.root_message(game, topo, root, p, 0), p,
                                nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0),
                                [cmap], 'gap')[0]
        changed = p.copy()
        changed[e0] = [.4, .6]                          # ancestor action probabilities
        self.assertRaises(nn.StaleCertificate, msg.check, game, changed)
        activated = p.copy()
        activated[e1] = [.5, .5]
        p[e1] = [1., 0.]
        zero_msg = nn.child_messages(game, lay, nn.root_message(game, topo, root, p, 0), p,
                                     nn.explicit_map(game, topo, root, lay.nodes, lay.kinds, lay.live, p, 0),
                                     [nn.collapsed_of(session, kid, p, 0)], 'gap')[0]
        self.assertRaises(nn.StaleCertificate, zero_msg.check, game, activated)   # unreachable -> reachable
        covered = p.copy()
        covered[s0] = [.2, .8]                          # covered continuation
        self.assertRaises(nn.StaleCertificate, cmap.check, covered)
        tampered = nn.Message(**{k: getattr(msg, k) for k in
                                 ('region', 'hero', 'entries', 'reach', 'opponents', 'window', 'weight',
                                  'version')})
        tampered.window = tampered.window + 1.          # inherited cap
        p[e1] = [0., 1.]
        self.assertRaises(nn.StaleCertificate, tampered.check, game, p)
        self.assertRaises(nn.StaleCertificate, nn.prefix_map, game, topo, lay, covered, 0, [cmap])


class Search(unittest.TestCase):
    def test_child_order_is_irrelevant_with_tight_windows(self):
        for seed in range(4):
            game = random_game(seed, hidden=.4, depth=4)
            p = random_policy(game, seed)
            outs = []
            for reverse in (False, True):
                topo = nn.Topology.of(game)
                session = nn.Session(game, topo, 1)
                if reverse:
                    original = nn.region_layout

                    def flipped(*args, **kw):
                        lay = original(*args, **kw)
                        lay.children = lay.children[::-1]
                        return lay
                    nn.region_layout = flipped
                try:
                    outs.append(nn.run_nested(game, p, 1, 4, mode='tight', session=session)[0])
                finally:
                    if reverse:
                        nn.region_layout = original
            np.testing.assert_allclose(outs[0], outs[1], atol=1e-14)

    def test_safety_invariants(self):
        cases = [(f'random{s}', random_game(s, hidden=.4, depth=4)) for s in range(8)]
        cases += [(n, load_game(n)) for n in ('rps', 'kuhn')]
        for name, game in cases:
            p = random_policy(game, 11)
            for optimizer in ('cfr+', 'dcfr'):
                for order in ('bottom-up', 'top-down'):
                    for mode in ('tight', 'gap'):
                        for sweep in range(2):
                            anchor = best_responses(p, game.data)

                            def audit(a, b, where):
                                ref = best_responses(a, game.data) if mode == 'tight' else anchor
                                self.assertTrue(np.all(best_responses(b, game.data) <= ref + TOL),
                                                (name, optimizer, order, mode, where))
                            p, _ = nn.run_nested(game, p, 1, 4, optimizer, True, mode, order, audit=audit)

    def test_scout_persistence_deepening_and_focus_are_safe(self):
        cases = [(f'random{s}', random_game(s, hidden=.4, depth=4)) for s in range(6)]
        cases += [('kuhn', load_game('kuhn'))]
        for name, game in cases:
            p0 = random_policy(game, 13)
            for mode in ('tight', 'gap'):
                for kw in (dict(scout=True), dict(transfer='keep', sweeps=3),
                           dict(transfer='discount', sweeps=3), dict(schedule=[1, 2, None], transfer='keep'),
                           dict(focus=len(game.data[1])-1, sweeps=2), dict(reduced=1, sweeps=2),
                           dict(ceiling=True, sweeps=2)):
                    anchors = []

                    def trace(sweep, p, session):
                        anchors.append(best_responses(p, game.data))

                    def audit(a, b, where):
                        ref = best_responses(a, game.data) if mode == 'tight' else (
                            anchors[-1] if anchors else best_responses(p0, game.data))
                        self.assertTrue(np.all(best_responses(b, game.data) <= ref + TOL),
                                        (name, mode, kw, where))
                    out, session = nn.run_nested(game, p0, 1, 4, mode=mode, audit=audit, trace=trace, **kw)
                    if kw.get('scout'):
                        s = session.stats
                        self.assertEqual(s.accepted + s.rejected,
                                         s.scout_accept + s.scout_reject + s.scout_inconclusive)
                    self.assertTrue(all(np.all(b <= a + TOL) for a, b in zip(anchors, anchors[1:])))

    def test_approximate_messages_conservative_and_ledger(self):
        for seed in range(8):
            game = random_game(seed, hidden=.4, depth=4)
            p = random_policy(game, seed)
            base = best_responses(p, game.data)
            for floor in (1e-3, 1e-2, 1e-1):
                safe, _ = nn.run_nested(game, p, 1, 8, mode='tight', approximate=(floor, False))
                self.assertTrue(np.all(best_responses(safe, game.data) <= base + TOL))
                loose, session = nn.run_nested(game, p, 1, 8, mode='tight', approximate=(floor, True))
                rise = best_responses(loose, game.data) - base
                self.assertTrue(np.all(rise <= session.stats.ledger + TOL), (seed, floor, rise))

    def test_nash_preserved(self):
        from run_generic_negamix import assumptions
        for name in GAMES_ORDER:
            game = load_game(name)
            for tag, p in assumptions(game, name):
                for mode in ('tight', 'gap'):
                    for depth in (1, 2):
                        out, _ = nn.run_nested(game, p, depth, 2, mode=mode)
                        self.assertLess(max(0., best_responses(out, game.data).sum()), 2e-12,
                                        (name, tag, mode, depth))

    def test_perfect_information_reduces_to_negamax(self):
        for seed in range(10):
            game = random_perfect(seed)
            p = random_policy(game, seed)
            raw, _ = nn.run_nested(game, p, 1, 1, certify=False)
            full = proposal(game, prefix(game, None), p, cached_profile(game, p), 1, 'cfr+', False)[0]
            np.testing.assert_allclose(nn.full_values(game, raw)[0], nn.full_values(game, full)[0],
                                       atol=1e-12)
            safe, _ = nn.run_nested(game, p, 1, 1)
            self.assertTrue(np.all(best_responses(safe, game.data) <= best_responses(p, game.data) + TOL))

    def test_full_depth_matches_canonical_kernel(self):
        for name in GAMES_ORDER:
            game = load_game(name)
            p = random_policy(game, 2)
            topo = nn.Topology.of(game)
            lay = nn.region_layout(game, topo, nn.close_region(game, topo, [0]), None)
            fixed = nn.full_values(game, p)
            for optimizer in ('cfr+', 'dcfr'):
                for warm in (True, False):
                    cur, avg, _ = nn.local_optimize(game, lay, p, fixed, 12, optimizer == 'dcfr', warm)
                    ref_cur, ref_avg, _ = proposal(game, prefix(game, None), p, cached_profile(game, p),
                                                   12, optimizer, warm)
                    np.testing.assert_allclose(cur, ref_cur, atol=1e-12)
                    np.testing.assert_allclose(avg, ref_avg, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
