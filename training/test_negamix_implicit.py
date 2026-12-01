"""Differential checks against the independent explicit rules. BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses, evaluate, forward, policy
from negamix_boundary import PublicForests, local_map
from negamix_implicit import ImplicitGame
from negamix_implicit_search import ImplicitSearch
from negamix_nested import NestedSearch
from negamix_rules import State
from run_generic_negamix import assumptions
from test_generic_negamix import perfect, signaling


class Perfect:
    units = 1.
    root = State(0)
    # This fixture has a repeated outcome shape but full public recall.
    actor = {(): 0, (0,): 1, (1,): 1, (0, 1): 0, (1, 0): 0}
    payoff = {(0, 0): -2., (1, 1): 1., (0, 1, 0): 3., (0, 1, 1): 1.,
              (1, 0, 0): 3., (1, 0, 1): 1.}

    def observation(self, state):
        return ((), (0,), (1,), (0, 1), (1, 0)).index(state.public)

    def edges(self, state, public_only=False):
        for a in range(2):
            path = state.public + (a,)
            yield 1., State(self.actor.get(path, -1), path, payoff=self.payoff.get(path, 0.))


class Signaling:
    units = 1.
    root = State(-2)

    def edges(self, state, public_only=False):
        if state.actor == -2:
            for rank in ((0,) if public_only else (0, 1)):
                yield (.35, .65)[rank], State(0, cards=(rank, 0))
        elif state.actor == 0:
            for signal in range(2):
                yield 1., State(1, (signal,), state.cards)
        elif state.actor == 1:
            rank = state.cards[0]
            signal = state.public[0]
            for guess in range(2):
                payoff = (1. if guess != rank else -1.) - .2 * (signal != rank)
                yield 1., State(-1, (signal, guess), state.cards, payoff=payoff)


def random_policy(game, seed):
    p = np.random.default_rng(seed).random((len(game.counts), game.data[-1]))
    p[::7, 0] = 0.   # Exercise zero realization reach at reachable public states.
    return policy(p, game.counts)


class ImplicitTests(unittest.TestCase):
    def assert_close(self, a, b, atol=2e-14):
        np.testing.assert_allclose(a, b, atol=atol, rtol=0.)

    def test_exact_backups_and_map_coordinates(self):
        for name in GAMES_ORDER:
            with self.subTest(game=name):
                game, implicit = load_game(name), ImplicitGame(name)
                explicit = PublicForests(game)
                for x, y in ((implicit.groups, game.groups), (implicit.counts, game.counts),
                             (implicit.seats, game.seats), (implicit.parent_seq, game.data[7]),
                             (implicit.occurrences, explicit.occurrences)):
                    np.testing.assert_array_equal(x, y)
                p = random_policy(game, 42)
                q = np.zeros_like(p)
                value = implicit.value(implicit.root, p, q)
                reach = forward(p, game.data)
                self.assert_close(implicit.best_responses(p), best_responses(p, game.data))
                for seat in (0, 1):
                    target, expected = evaluate(p, reach, game.data, seat)
                    self.assert_close(value, expected)
                    self.assert_close(q[game.seats == seat], target[game.seats == seat])
                for observation in (-1, *range(len(implicit.paths))):
                    direct, reference = implicit.forest(observation), explicit.forest(observation)
                    np.testing.assert_array_equal(direct.infos, reference.infos)
                    np.testing.assert_array_equal(implicit.entry_sequences(direct),
                                                  explicit.seq[:, reference.roots])
                    depth = 2 if observation % 2 else 1
                    layout = implicit.layout(direct, depth)
                    live = explicit.prefix(reference, depth)[3]
                    np.testing.assert_array_equal(layout.live, live)
                    for hero in (0, 1):
                        a = implicit.model(direct, live, p, hero)
                        b = local_map(explicit, reference, live, p, hero)
                        self.assert_close(a.payoff.toarray(), b.payoff.toarray())
                        self.assert_close(a.hero_flow, b.hero_flow)
                        self.assert_close(a.rival_flow, b.rival_flow)

    def test_nash_and_composition(self):
        for name in GAMES_ORDER:
            g, x = load_game(name), ImplicitGame(name)
            for tag, blueprint in assumptions(g, name):
                if not tag.startswith('nash'):
                    continue
                br = best_responses(blueprint, g.data)
                for algo in ('cfr+', 'dcfr'):
                    s = ImplicitSearch(x, blueprint, optimizer=algo, scouting=True)
                    for depth, iters in ((1, 1), (2, 4), (2, 4)):
                        p = s.run(depth, iters, selective=True)
                        score = best_responses(p, g.data)
                        self.assert_close(score, x.best_responses(p))
                        self.assertTrue(np.all(score <= br + s.ledger + 2e-13))
                        self.assertLess(float(sum(score)) * 5e5, 1.)
                    self.assertIsNone(s._layout)
                    self.assertFalse(s.maps)
                    self.assertFalse(s.leaves)

    def test_perfect_and_signaling(self):
        for source, g in ((Perfect(), perfect()[1]), (Signaling(), signaling())):
            x = ImplicitGame(source)
            np.testing.assert_array_equal(x.groups, g.groups)
            p = random_policy(g, 43)
            modes = ((False, False), (True, False), (False, True), (True, True))
            for directions, incremental in modes:
                for depth in (1, 2, None):
                    a = NestedSearch(g, p).run(depth, 4)
                    s = ImplicitSearch(x, p, directions=directions, incremental=incremental)
                    b = s.run(depth, 4)
                    self.assert_close(best_responses(b, g.data), x.best_responses(b))
                    if not directions:
                        self.assert_close(a, b)
                    if isinstance(source, Perfect):
                        self.assertTrue(s.perfect)
                        self.assertTrue(all(r['updates'] == 0 for r in s.log if 'updates' in r))

    def test_implicit_block_rebuild(self):
        g, x = load_game('leduc'), ImplicitGame('leduc')
        p = random_policy(g, 42)
        s = ImplicitSearch(x, p, incremental=True)
        for observation in (-1, 0, 1, 5):
            forest = x.forest(observation)
            m = s.model(forest, 1, 0)[0]
            s.incumbent[m.fixed_infos] = random_policy(g, 43)[m.fixed_infos]
            new, hit, _, _ = s.model(forest, 1, 0)
            self.assert_close(new.payoff.toarray(),
                              x.model(forest, s.layout(forest, 1).live,
                                      s.incumbent, 0).payoff.toarray())
            if not np.array_equal(new.version, m.version):
                self.assertFalse(hit)
            adapter = s.books[(observation, 1, 0)][1].adapter
            self.assertIsNone(adapter.forest)
            self.assertIsNone(adapter.layout)


if __name__ == '__main__':
    unittest.main()

