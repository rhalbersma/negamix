"""Parameterized extensive-form scaling controls. SPDX-License-Identifier: BSL-1.0."""

from functools import lru_cache

import numpy as np

from generic_neural_tree import Node, compile_tree
from negamix_rules import Leduc, State


class RankLeduc(Leduc):
    """Two copies per rank, standard betting sizes, configurable raise cap."""

    def __init__(self, ranks=3, raises=2):
        if not 3 <= ranks <= 6 or not 1 <= raises <= 3:
            raise ValueError('unsupported rank count or raise cap')
        self.ranks, self.raises = ranks, raises
        self.root = State(-2)

    def edges(self, state, public_only=False):
        if state.actor == -1:
            return
        if not state.data:
            for a in ((-1,) if public_only else range(self.ranks)):
                yield 1. / self.ranks, State(-2, cards=(a,), data=('second deal',))
            return
        if len(state.data) == 1:
            a = state.cards[0]
            for b in ((-1,) if public_only else range(self.ranks)):
                mass = (2 - (a == b)) / (2 * self.ranks - 1)
                yield mass, State(0, cards=(a, b), data=(0, (1, 1), 0, False, -1))
            return
        round_, chips, raises, checked, board = state.data
        if state.actor == -2:
            for rank in range(self.ranks):
                weight = 1. if public_only else (
                    (2 - state.cards.count(rank)) / (2 * self.ranks - 2))
                if weight > 0.:
                    yield weight, State(0, state.public + (rank,), state.cards,
                                        (1, chips, 0, False, rank))
            return
        actor = state.actor
        other = 1 - actor
        owing = chips[other] - chips[actor]
        paid = list(chips)
        paid[actor] += owing
        moves = []
        if owing:
            moves.append((-1, chips, raises, False, min(chips) * (1 if other == 0 else -1)))
        if owing or checked:
            if round_ == 0:
                moves.append((-2, tuple(paid), 0, False, 0.))
            else:
                x, y = [(rank == board, rank) for rank in state.cards]
                moves.append((-1, tuple(paid), 0, False, paid[0] * ((x > y) - (x < y))))
        else:
            moves.append((other, chips, raises, True, 0.))
        if raises < self.raises:
            paid[actor] += 2 if round_ == 0 else 4
            moves.append((other, tuple(paid), raises + 1, False, 0.))
        for a, (owner, contribution, raises_next, check, payoff) in enumerate(moves):
            yield 1., State(owner, state.public + (a,), state.cards,
                           (round_, contribution, raises_next, check, board), payoff)


class Dice:
    """One private die per seat, increasing bids, exact challenge resolution.

    Bids are lexicographic in (quantity, face); there are no wild faces.
    The public bid cap truncates the allowed bid list.
    """

    units = 1.
    root = State(-2)

    def __init__(self, faces, bids):
        if not 2 <= faces <= 5 or not 2 <= bids <= min(10, 2 * faces):
            raise ValueError('unsupported face count or bid cap')
        self.faces, self.bids = faces, bids

    def edges(self, state, public_only=False):
        if state.actor == -1:
            return
        if state.actor == -2:
            values = (0,) if public_only else range(self.faces)
            if state.cards is None:
                for x in values:
                    yield 1. / self.faces, State(-2, cards=(x,))
            else:
                for y in values:
                    yield 1. / self.faces, State(0, cards=(state.cards[0], y), data=(-1,))
            return
        previous = state.data[0]
        if previous >= 0:
            quantity, face = divmod(previous, self.faces)
            challenge_wins = state.cards.count(face) < quantity + 1
            winner = state.actor if challenge_wins else 1 - state.actor
            yield 1., State(-1, state.public + (0,), state.cards,
                            payoff=1. if winner == 0 else -1.)
        for bid in range(previous + 1, self.bids):
            action = bid - previous - (previous < 0)
            yield 1., State(1 - state.actor, state.public + (action,), state.cards, (bid,))


class Targets:
    """Public mark placement on a strip with private target squares.

    Order stays in the strategic public history. Physical successors can be
    reused when the two ownership masks agree after different move orders.
    """

    units = 1.

    def __init__(self, squares, depth, types, memoize=False, merge=True):
        if not 1 <= depth <= squares <= 7 or not 0 <= types <= squares:
            raise ValueError('invalid board dimensions')
        self.squares, self.depth, self.types, self.merge = squares, depth, types, merge
        self.root = State(-2 if types else 0, data=(0, 0))
        self.templates = lru_cache(maxsize=256 if memoize else 0)(self.compute)

    def compute(self, masks, actor, identity):
        used = masks[0] | masks[1]
        moves = []
        for a in range(self.squares):
            bit = 1 << a
            if used & bit:
                continue
            new = (masks[0] | bit, masks[1]) if actor == 0 else (masks[0], masks[1] | bit)
            moves.append((a, new))
        return tuple(moves)

    def edges(self, state, public_only=False):
        if state.actor == -2:
            values = (0,) if public_only else range(self.types)
            if state.cards is None:
                for x in values:
                    yield 1. / self.types, State(-2, cards=(x,), data=(0, 0))
            else:
                for y in values:
                    yield 1. / self.types, State(0, cards=(state.cards[0], y), data=(0, 0))
            return
        if state.actor == -1:
            return
        identity = () if self.merge else state.public
        for square, masks in self.templates(state.data, state.actor, identity):
            path = state.public + (square,)
            if len(path) == self.depth:
                target = state.cards if self.types else (0, 0)
                other = self.squares - 1
                score = [int(bool(mask & (1 << rank))) + .25 * int(bool(mask & (1 << other)))
                         for mask, rank in zip(masks, target)]
                yield 1., State(-1, path, state.cards, masks, score[0] - score[1])
            else:
                yield 1., State(1 - state.actor, path, state.cards, masks)


def explicit_reference(rules):
    """Whole-tree differential on the same larger-game rules."""
    public = {}

    def catalog(s):
        if s.actor >= 0:
            public.setdefault(s.public, len(public))
        for _, child in rules.edges(s, public_only=True):
            catalog(child)

    catalog(rules.root)

    def convert(s):
        if s.actor == -1:
            return Node(-1, payoff=s.payoff)
        edges = tuple((prob, convert(child)) for prob, child in rules.edges(s))
        if s.actor == -2:
            return Node(-2, edges)
        obs = public[s.public]
        rank = 0 if s.cards is None else s.cards[s.actor]
        return Node(s.actor, edges, info=(obs, rank), observation=obs, channel=rank)

    return compile_tree(convert(rules.root), np.zeros((len(public), 1)), rules.units)


CASES = {
    'leduc-r3-cap2': lambda: RankLeduc(3, 2),
    'leduc-r4-cap2': lambda: RankLeduc(4, 2),
    'leduc-r5-cap2': lambda: RankLeduc(5, 2),
    'leduc-r3-cap3': lambda: RankLeduc(3, 3),
    'dice-f2-b4': lambda: Dice(2, 4),
    'dice-f3-b4': lambda: Dice(3, 4),
    'dice-f3-b6': lambda: Dice(3, 6),
    'dice-f4-b8': lambda: Dice(4, 8),
    'board-s4-d3-h2': lambda: Targets(4, 3, 2),
    'board-s5-d3-h2': lambda: Targets(5, 3, 2),
    'board-s5-d4-h2': lambda: Targets(5, 4, 2),
    'board-s5-d4-h3': lambda: Targets(5, 4, 3),
    'board-s5-d4-perfect': lambda: Targets(5, 4, 0),
}

