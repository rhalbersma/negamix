"""Archived benchmark game adapters. SPDX-License-Identifier: BSL-1.0."""

from itertools import product

from recursive_cfr import History


def matrix(payoffs):
    return History(tuple(
        History(tuple(History(payoff=float(v)) for v in row), seat=1, information=0)
        for row in payoffs), seat=0, information=0)


def kuhn():
    from kuhn_ladder import DEALS, NEXT, OWNERS

    def visit(node, ranks):
        if node >= len(OWNERS):
            show = 1 if ranks[0] > ranks[1] else -1
            return History(payoff=(show, 1., 2. * show, -1., 2. * show)[node - 4])
        seat = int(OWNERS[node])
        return History(tuple(visit(child, ranks) for child in NEXT[node]),
                       seat=seat, information=(node, ranks[seat]))

    return History(tuple(visit(0, ranks) for ranks in DEALS), (1. / len(DEALS),) * len(DEALS))


def leduc(game):
    from neural_only import chance

    def visit(node, ranks, deal_probability):
        actor = game.owner[node]
        board = game.pub[node]
        if actor == -1:
            probability = chance(board)[ranks]
            return History(payoff=float(game.term[node][ranks] / probability / 2.))
        if actor == -2:
            children, probabilities = [], []
            for child, public in zip(game.ch[node], range(3)):
                probability = chance(public)[ranks]
                if probability:
                    children.append(visit(child, ranks, deal_probability))
                    probabilities.append(probability / deal_probability)
            return History(tuple(children), tuple(probabilities))
        return History(tuple(visit(child, ranks, deal_probability) for child in game.ch[node]),
                       seat=actor, information=(node, ranks[actor]))

    deals = tuple(product(range(3), repeat=2))
    prior = tuple(chance(-1)[ranks] for ranks in deals)
    return History(tuple(visit(0, ranks, p) for ranks, p in zip(deals, prior)), prior)


def fixture(name):
    if name == 'kuhn':
        return kuhn(), 'chip/hand'
    if name == 'leduc':
        from standard_leduc_spectral import standard
        return leduc(standard()), 'BB/hand'
    from matrix_ladder import GAMES
    return matrix(GAMES[name]), 'payoff unit'
