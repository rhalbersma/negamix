"""Game adapters for the neural regression ladder. SPDX-License-Identifier: BSL-1.0."""

import itertools
import numpy as np

from generic_neural_tree import Node, compile_tree
from kuhn_ladder import NEXT, OWNERS
from matrix_ladder import GAMES
from neural_only import chance
from standard_leduc_spectral import standard
from standard_neural_capacity import Features


def matrix(name):
    payoff = GAMES[name]
    rows = []
    for a in range(len(payoff)):
        options = tuple((1., Node(-1, payoff=v)) for v in payoff[a])
        rows.append((1., Node(1, options, info='column', observation=1)))
    root = Node(0, tuple(rows), info='row', observation=0)
    return compile_tree(root, np.eye(2), 1.)


def kuhn():
    def descend(h, cards):
        show = 1. if cards[0] > cards[1] else -1.
        if h >= 4:
            return Node(-1, payoff=(show, 1., 2.*show, -1., 2.*show)[h-4])
        seat = int(OWNERS[h])
        rank = cards[seat]
        options = tuple((1., descend(c, cards)) for c in NEXT[h])
        return Node(seat, options, info=(h,rank), observation=h, channel=rank)

    root = Node(-2, tuple((1./6,descend(0,cards)) for cards in itertools.permutations(range(3),2)))
    return compile_tree(root, np.eye(4), 1.)


LEDUC_RANKS = {'leduc': 3, 'lp3': 3, 'lp13': 13}


def leduc(rank_count=3):
    game = standard(rank_count)
    chart_features = Features.encode_public(game, rank_count)[0][game.ids]
    public = {h:i for i,h in enumerate(game.ids)}
    mass_by_board = {board: chance(board, rank_count) for board in range(-1, rank_count)}
    deals = mass_by_board[-1]

    def descend(h, cards):
        seat = game.owner[h]
        if seat == -1:
            mass = mass_by_board[game.pub[h]][cards]
            return Node(-1, payoff=game.term[h][cards] / mass)
        if seat == -2:
            branches = []
            for child in game.ch[h]:
                mass = mass_by_board[game.pub[child]][cards]
                if mass > 0.:
                    branches.append((mass/deals[cards],descend(child,cards)))
            return Node(-2, tuple(branches))
        rank = cards[seat]
        options = tuple((1.,descend(c,cards)) for c in game.ch[h])
        return Node(seat, options, info=(h,rank), observation=public[h], channel=rank)

    root = Node(-2,tuple((deals[cards],descend(0,cards)) for cards in np.ndindex(rank_count, rank_count)))
    return compile_tree(root, chart_features, 2.)


GAMES_ORDER = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')


def load_game(name):
    if name == 'kuhn':
        return kuhn()
    if name in LEDUC_RANKS:
        return leduc(LEDUC_RANKS[name])
    return matrix(name)
