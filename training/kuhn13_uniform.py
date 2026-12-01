"""Uniform full-suit Kuhn from Negamix PR #37. SPDX-License-Identifier: BSL-1.0."""

from itertools import permutations

import numpy as np

from generic_neural_tree import Node, compile_tree
from kuhn_ladder import NEXT, OWNERS


def kuhn13():
    """The uniform branch of PR #37's kuhn_n, fixed at thirteen ranks."""
    cards = 13

    def descend(h, deal):
        show = 1. if deal[0] > deal[1] else -1.
        if h >= 4:
            return Node(-1, payoff=(show, 1., 2.*show, -1., 2.*show)[h-4])
        seat = int(OWNERS[h])
        rank = deal[seat]
        options = tuple((1., descend(c, deal)) for c in NEXT[h])
        return Node(seat, options, info=(h, rank), observation=h, channel=rank)

    deals = list(permutations(range(cards), 2))
    masses = np.full(len(deals), 1. / len(deals))
    masses[0] += 1. - masses.sum()
    root = Node(-2, tuple((float(m), descend(0, d)) for m,d in zip(masses, deals)))
    return compile_tree(root, np.eye(4), 1.)
