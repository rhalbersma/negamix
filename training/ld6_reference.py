"""Independent LD6 enumeration, sequence-form LP and best response. SPDX-License-Identifier: BSL-1.0.

This module re-derives LD6 from the rules in docs/ld6-perfect-recall.md without
the repository's tree adapters or CFR arrays. Information-set keys are
(seat, phase, claim tuple, own roll tuple), with phase 'claim' or 'respond'.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, field
import json
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack


SIDES = 6
TOLERANCE = 1e-9


@dataclass
class Seat:
    """Sequence 0 is empty; an information set's sequences are contiguous."""
    keys: dict = field(default_factory=dict)
    parent: list = field(default_factory=list)
    first: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    sequences: int = 1

    def register(self, key, parent, labels):
        if key not in self.keys:
            self.keys[key] = len(self.parent)
            self.parent.append(parent)
            self.first.append(self.sequences)
            self.labels.append(tuple(labels))
            self.sequences += len(labels)
        i = self.keys[key]
        if self.parent[i] != parent or self.labels[i] != tuple(labels):
            raise AssertionError(f'imperfect recall at {key}')
        return i


@dataclass
class Game:
    seats: tuple
    terminals: list
    nodes: dict


def enumerate_game():
    seats = (Seat(), Seat())
    terminals = []          # (sequence of seat 0, sequence of seat 1, chance, utility of seat 0)
    nodes = dict(roll=0, claim=0, response=0, terminal=0)

    def chance(claims, rolls, sequence):
        nodes['roll'] += 1
        for die in range(1, SIDES + 1):
            claim(claims, rolls + (die,), sequence)

    def claim(claims, rolls, sequence):
        nodes['claim'] += 1
        actor = len(claims) % 2
        assert len(rolls) == len(claims) + 1
        lower = claims[-1] if claims else 0
        options = list(range(lower + 1, SIDES + 1))
        i = seats[actor].register((actor, 'claim', claims, rolls[actor::2]),
                                  sequence[actor], options)
        for a, value in enumerate(options):
            following = list(sequence)
            following[actor] = seats[actor].first[i] + a
            respond(claims + (value,), rolls, tuple(following))

    def respond(claims, rolls, sequence):
        nodes['response'] += 1
        actor = len(claims) % 2
        claimant = 1 - actor
        options = ['doubt'] + (['accept'] if claims[-1] < SIDES else [])
        i = seats[actor].register((actor, 'respond', claims, rolls[actor::2]),
                                  sequence[actor], options)
        first = seats[actor].first[i]
        nodes['terminal'] += 1
        winner = claimant if rolls[-1] >= claims[-1] else actor
        following = list(sequence)
        following[actor] = first
        terminals.append((*following, (1. / SIDES) ** len(rolls), 1. if winner == 0 else -1.))
        if len(options) == 2:
            following[actor] = first + 1
            chance(claims, rolls, tuple(following))

    chance((), (), (0, 0))
    return Game(seats, terminals, nodes)


def flows(seat):
    """Realization constraints Ex = e: x(empty) = 1, children sum to parent."""
    rows, cols, vals = [0], [0], [1.]
    for i, (parent, first, labels) in enumerate(zip(seat.parent, seat.first, seat.labels)):
        rows += [i + 1] * (len(labels) + 1)
        cols += [parent, *range(first, first + len(labels))]
        vals += [-1.] + [1.] * len(labels)
    matrix = csr_matrix(coo_matrix((vals, (rows, cols)), shape=(len(seat.parent) + 1, seat.sequences)))
    rhs = np.zeros(matrix.shape[0])
    rhs[0] = 1.
    return matrix, rhs


def payoff(game):
    s0, s1, mass, utility = zip(*game.terminals)
    shape = (game.seats[0].sequences, game.seats[1].sequences)
    return csr_matrix(coo_matrix((np.multiply(mass, utility), (s0, s1)), shape=shape))


def solve(matrix, own, other):
    """max f^T v s.t. Ex = e, x >= 0, F^T v <= matrix^T x, v free."""
    (E, e), (F, f) = own, other
    n, m = E.shape[1], F.shape[0]
    equality = hstack([E, csr_matrix((E.shape[0], m))]).tocsr()
    inequality = hstack([-matrix.T, F.T]).tocsr()
    cost = np.concatenate([np.zeros(n), -f])
    bounds = [(0., None)] * n + [(None, None)] * m
    result = linprog(cost, A_ub=inequality, b_ub=np.zeros(inequality.shape[0]), A_eq=equality,
                     b_eq=e, bounds=bounds, method='highs',
                     options=dict(primal_feasibility_tolerance=TOLERANCE,
                                  dual_feasibility_tolerance=TOLERANCE))
    if result.status != 0:
        raise RuntimeError(result.message)
    x = np.maximum(result.x[:n], 0.)
    return -result.fun, x, float(np.max(np.abs(E @ x - e)))


def best_response(seat, q):
    """Reverse allocation order visits children before their parent sequence."""
    q = np.array(q, dtype=float)
    for i in range(len(seat.parent) - 1, -1, -1):
        first, k = seat.first[i], len(seat.labels[i])
        q[seat.parent[i]] += np.max(q[first:first + k])
    return float(q[0])


def security(game, A, x, y):
    br0 = best_response(game.seats[0], A @ y)
    br1 = best_response(game.seats[1], -(A.T @ x))
    return br0, br1, (br0 + br1) / 2.


def behavioural(seat, x):
    """Child/parent realization ratios; zero-parent rows are uniform."""
    rows = []
    for parent, first, labels in zip(seat.parent, seat.first, seat.labels):
        k = len(labels)
        rows.append(x[first:first + k] / x[parent] if x[parent] > 0. else np.full(k, 1. / k))
    return rows


def realization(seat, rows):
    x = np.zeros(seat.sequences)
    x[0] = 1.
    for parent, first, row in zip(seat.parent, seat.first, rows):
        x[first:first + len(row)] = x[parent] * np.asarray(row)
    return x


def reference():
    started = perf_counter()
    game = enumerate_game()
    A = payoff(game)
    E, F = flows(game.seats[0]), flows(game.seats[1])
    value0, x, residual0 = solve(A, E, F)
    value1, y, residual1 = solve(-A.T.tocsr(), F, E)
    br0, br1, half = security(game, A, x, y)
    return game, A, x, y, dict(
        nodes=game.nodes, histories=sum(game.nodes.values()),
        infosets=[len(s.parent) for s in game.seats],
        sequences=[s.sequences for s in game.seats], payoff_nonzeros=int(A.nnz),
        lp_values=[value0, value1], best_responses=[br0, br1], half_nashconv=half,
        flow_residuals=[residual0, residual1], seconds=perf_counter() - started)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    args = parser.parse_args()
    *_, summary = reference()
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        with open(args.output, 'w') as stream:
            stream.write(text + '\n')


if __name__ == '__main__':
    main()
