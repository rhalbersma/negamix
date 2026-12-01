"""Independent exact differential across frozen adapters. BSL-1.0."""

import argparse
import gzip

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses, evaluate, forward
from negamix_boundary import local_map
from negamix_implicit import ImplicitGame
from negamix_implicit_search import ImplicitSearch
from negamix_nested import NestedSearch
from run_negamix_implicit import write
from test_generic_negamix import perfect, signaling
from test_negamix_implicit import Perfect, Signaling, random_policy


def error(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.))


def probe(name, explicit, implicit, seed, output):
    p = random_policy(explicit, seed)
    q = np.zeros_like(p)
    value = implicit.value(implicit.root, p, q)
    reach = forward(p, explicit.data)
    differences = [evaluate(p, reach, explicit.data, seat) for seat in (0, 1)]
    write(output, dict(game=name, seed=seed, section='backup',
                       cfv=max(error(q[explicit.seats==seat], each[0][explicit.seats==seat])
                               for seat, each in enumerate(differences)),
                       profile=error(value, differences[0][1]),
                       br=error(implicit.best_responses(p), best_responses(p, explicit.data))))
    a = NestedSearch(explicit, p)
    b = ImplicitSearch(implicit, p)
    for observation in (-1, *range(len(implicit.paths))):
        x, y = a.public.forest(observation), implicit.forest(observation)
        for depth in (1, 2):
            for hero in (0, 1):
                u, v = a.inherit(x, depth, hero)[0], b.inherit(y, depth, hero)[0]
                left = local_map(a.public, x, a.layout(x, depth)[3], p, hero)
                right = b.model(y, depth, hero)[0]
                write(output, dict(game=name, seed=seed, section='boundary',
                                   observation=observation, depth=depth, hero=hero,
                                   map=error(left.payoff.toarray(), right.payoff.toarray()),
                                   reach=error(u.reach, v.reach), caps=error(u.caps, v.caps),
                                   roots=len(y.roots)))
    for optimizer in ('cfr+', 'dcfr'):
        a = NestedSearch(explicit, p, optimizer)
        b = ImplicitSearch(implicit, p, optimizer=optimizer)
        for phase in (1, 2):
            u, v = a.run(2, 4), b.run(2, 4)
            l = [r for r in a.log if 'hero' in r]
            r = [r for r in b.log if 'hero' in r]
            map_errors = dict()
            for field in ('entry_reach', 'caps', 'certified'):
                map_errors[field] = max(error(x[field], y[field])
                                        for x, y in zip(l, r, strict=True))
            write(output, dict(game=name, seed=seed, section='composition',
                               optimizer=optimizer, phase=phase, policy=error(u, v),
                               br=error(best_responses(u, explicit.data),
                                        implicit.best_responses(v)),
                               certificates=len(l), **map_errors))
            a.log.clear()
            b.log.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    arg = parser.parse_args()
    with gzip.open(arg.output, 'wt') as stream:
        games = [(name, load_game(name), ImplicitGame(name)) for name in GAMES_ORDER]
        games += [('perfect', perfect()[1], ImplicitGame(Perfect())),
                  ('signaling', signaling(), ImplicitGame(Signaling()))]
        for name, reference, game in games:
            for seed in (0, 42, 43):
                probe(name, reference, game, seed, stream)


if __name__ == '__main__':
    main()

