"""Reversible rule states for the Negamix ladder. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from kuhn_ladder import NEXT, OWNERS
from matrix_ladder import GAMES
from neural_only import chance


@dataclass(frozen=True, slots=True)
class State:
    actor: int
    public: tuple = ()
    cards: tuple | None = None
    data: tuple = ()
    payoff: float = 0.


class Matrix:
    units = 1.

    def __init__(self, name):
        self.payoff = GAMES[name]
        self.root = State(0)

    def edges(self, state, public_only=False):
        if state.actor == 0:
            # Both rows and columns are simultaneous, though the adapter moves
            # one seat at a time. The chosen row is never a public observation.
            options = range(len(self.payoff)) if not public_only else (0,)
            for a in options:
                yield 1., State(1, (0,), data=(a,))
        elif state.actor == 1:
            for a, payoff in enumerate(self.payoff[state.data[0]]):
                yield 1., State(-1, (0, a), payoff=float(payoff))


class Kuhn:
    units = 1.
    root = State(-2)
    def __init__(self, ranks=3):
        self.deals = tuple(permutations(range(ranks), 2))
        self.mass = np.full(len(self.deals), 1. / len(self.deals))
        if ranks != 3:
            # Match the full-suit reference's normalized deal vector.
            self.mass[0] += 1. - self.mass.sum()

    def observation(self, state):
        return state.data[0]

    def edges(self, state, public_only=False):
        if state.actor == -2:
            deals = ((None, self.mass[0]),) if public_only else zip(self.deals, self.mass)
            for cards, weight in deals:
                yield float(weight), State(0, cards=cards, data=(0,))
        elif state.actor >= 0:
            for a, h in enumerate(NEXT[state.data[0]]):
                public = state.public + (a,)
                if h < len(OWNERS):
                    yield 1., State(int(OWNERS[h]), public, state.cards, (h,))
                else:
                    show = 0. if state.cards is None else (
                        1. if state.cards[0] > state.cards[1] else -1.)
                    payoff = (show, 1., 2. * show, -1., 2. * show)[h - len(OWNERS)]
                    yield 1., State(-1, public, state.cards, payoff=payoff)


class Leduc:
    units = 2.
    root = State(-2)
    def __init__(self, rank_count=3):
        if rank_count not in (3, 13):
            raise ValueError('supported Leduc variants are LP3 and LP13')
        self.rank_count = rank_count
        self.masses = {board: chance(board, rank_count) for board in range(-1, rank_count)}

    def edges(self, state, public_only=False):
        if state.actor == -1:
            return
        if not state.data:
            deals = ((None, 1.),) if public_only else (
                ((a, b), float(self.masses[-1][a, b]))
                for a in range(self.rank_count) for b in range(self.rank_count))
            for cards, weight in deals:
                yield weight, State(0, cards=cards, data=(0, (1, 1), 0, False, -1))
            return
        round_, chips, raises, checked, board = state.data
        if state.actor == -2:
            for rank in range(self.rank_count):
                weight = 1. if public_only else (
                    self.masses[rank][state.cards] / self.masses[-1][state.cards])
                if weight > 0.:
                    yield float(weight), State(0, state.public + (rank,), state.cards,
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
                strength = [] if state.cards is None else [
                    rank + self.rank_count * (rank == board) for rank in state.cards]
                sign = (int(strength[0] > strength[1]) -
                        int(strength[0] < strength[1])) if strength else 0
                moves.append((-1, tuple(paid), 0, False, paid[0] * sign))
        else:
            moves.append((other, chips, raises, True, 0.))
        if raises < 2:
            paid[actor] += 2 if round_ == 0 else 4
            moves.append((other, tuple(paid), raises + 1, False, 0.))
        for a, (owner, contribution, raises_next, check, payoff) in enumerate(moves):
            yield 1., State(owner, state.public + (a,), state.cards,
                           (round_, contribution, raises_next, check, board), payoff)


def rules(name):
    if name == 'kuhn':
        return Kuhn()
    if name == 'kuhn13':
        return Kuhn(13)
    if name in ('leduc', 'lp3'):
        return Leduc()
    if name == 'lp13':
        return Leduc(13)
    return Matrix(name)
