# SPDX-License-Identifier: BSL-1.0
"""S9 procedural games and depth-first CFR+/PDCFR+ with frozen information sets.

The protocol is matrix-free and traversed depth first. A game object provides

* ``root()``; ``is_terminal(s)``; ``utility(s)``: player 0's payoff in the game's units;
* ``player(s)``: 0 or 1 at a decision, ``CHANCE`` at a chance node;
* ``chance_outcomes(s)``: the exact list of ``(probability, child)``; never sampled;
* ``infoset(s)``: the acting player's information key (its own information only);
* ``actions(s)`` and ``child(s, a)``;
* optionally ``observe(s, p)``: player p's information key at any history (needed by the
  re-solving gadgets for the opponent's root types) and ``public(s)``: the public state.

``expand(game, s)`` reduces these calls to one per visited node.

The optimizer is the repository's: ``cfr_optimizer.SCHEDULES`` and ``cfr_optimizer.apply_seat`` (CFR+ and
PDCFR+ with the engine's alpha 2.3, beta 0, gamma 5), alternating seats exactly as
``four_quadrant_cfr.procedural_round``. Frozen information sets keep a fixed policy for either player: they are
excluded from the regret update (``apply_seat`` skips rows whose seat does not match) and their deployed rows
are the fixed policy. Current (``state[0]``) and average (``state[2]``) strategies are kept separately.

Two engines run the same recurrence:

* ``depth-first``: a recursive traversal of the protocol per seat update (the reference);
* ``compiled``: the protocol expanded once through ``generic_neural_tree.compile_tree`` (which also validates
  perfect recall and chance distributions) and iterated by ``cfr_optimizer.advance``.
  ``test_s9_resolve`` checks that both agree per iterate.

Work counters count the depth-first equivalent work in either engine: history visits (every node visit of a
traversal), regret-row updates, chance outcomes enumerated and best-response traversals.
"""

from dataclasses import dataclass, field, asdict
import sys

import numpy as np

from cfr_optimizer import SCHEDULES, advance, apply_seat, state_from
from generic_neural_tree import Node, best_responses, compile_tree, policy

CHANCE = -2
TERMINAL = -1


# --------------------------------------------------------------------------- protocol helpers

def expand(game, s):
    """(kind, payload): (TERMINAL, utility), (CHANCE, [(prob, child)]), (seat, (key, [children]))."""
    fast = getattr(game, 'expand', None)
    if fast is not None:
        return fast(s)
    if game.is_terminal(s):
        return TERMINAL, game.utility(s)
    p = game.player(s)
    if p == CHANCE:
        return CHANCE, game.chance_outcomes(s)
    return p, (game.infoset(s), [game.child(s, a) for a in game.actions(s)])


class RulesGame:
    """Protocol adapter over ``negamix_rules.rules(name)``: MP ('pennies'), RPS ('rps'), RPS* ('perturbed'),
    KP3 ('kuhn'), KP13 ('kuhn13'), Leduc ('leduc'). Utilities are divided by the rules' units, as in
    ``four_quadrant_cfr.procedural_round`` and the compiled trees.

    Information keys are (player, public path, private channel): the private channel is the player's card for
    Kuhn and Leduc; in the matrix games player 0's hidden row is its private information once chosen."""

    def __init__(self, name):
        from negamix_rules import Matrix, rules
        self.name = name
        self.rules = rules(name)
        self.units = float(self.rules.units)
        self.matrix = isinstance(self.rules, Matrix)

    def root(self):
        return self.rules.root

    def is_terminal(self, s):
        return s.actor == TERMINAL

    def utility(self, s):
        return s.payoff / self.units

    def player(self, s):
        return s.actor

    def chance_outcomes(self, s):
        return [(w, c) for w, c in self.rules.edges(s)]

    def private(self, s, p):
        if self.matrix:
            return s.data[0] if (p == 0 and s.data) else None
        return None if s.cards is None else s.cards[p]

    def observe(self, s, p):
        return (p, s.public, self.private(s, p))

    def infoset(self, s):
        return self.observe(s, s.actor)

    def public(self, s):
        return s.public

    def actions(self, s):
        return list(range(sum(1 for _ in self.rules.edges(s))))

    def child(self, s, a):
        return list(self.rules.edges(s))[a][1]

    def expand(self, s):
        actor = s.actor
        if actor == TERMINAL:
            return TERMINAL, s.payoff / self.units
        edges = list(self.rules.edges(s))
        if actor == CHANCE:
            return CHANCE, edges
        return actor, ((actor, s.public, self.private(s, actor)), [c for _, c in edges])


class TreeGame:
    """Protocol adapter over a compiled materialized tree (``generic_leduc_games.load_game`` or
    ``four_quadrant_cfr.materialized``). States are history ids; information keys are the tree's rows."""

    def __init__(self, tree):
        self.tree = tree
        children, owners, info, chance, payoff = tree.data[:5]
        self.children_, self.owners, self.info, self.chance_abs, self.payoff = children, owners, info, chance, payoff

    def root(self):
        return 0

    def is_terminal(self, h):
        return self.owners[h] == TERMINAL

    def utility(self, h):
        return float(self.payoff[h])

    def player(self, h):
        return int(self.owners[h])

    def _kids(self, h):
        return [int(c) for c in self.children_[h] if c >= 0]

    def chance_outcomes(self, h):
        return [(float(self.chance_abs[c] / self.chance_abs[h]), c) for c in self._kids(h)]

    def infoset(self, h):
        return int(self.info[h])

    def actions(self, h):
        return list(range(len(self._kids(h))))

    def child(self, h, a):
        return self._kids(h)[a]


# --------------------------------------------------------------------------- index and counters

@dataclass
class Work:
    """Depth-first equivalent work of one solve or evaluation."""
    iterations: int = 0
    history_visits: int = 0
    regret_row_updates: int = 0
    chance_outcomes: int = 0
    br_traversals_input: int = 0
    br_traversals_eval: int = 0

    def add(self, other):
        for k, v in asdict(other).items():
            setattr(self, k, getattr(self, k) + v)
        return self

    def as_dict(self):
        return asdict(self)


class Index:
    """Information sets in depth-first preorder (the same order as ``compile_tree``), with perfect-recall
    parent sequences, action counts and seats; plus the size of one full traversal."""

    def __init__(self, game):
        self.game = game
        self.rows, self.keys = {}, []
        seats, counts, parents = [], [], []
        self.histories = self.terminals = self.chance_edges = 0
        stack = [(game.root(), ((-1, -1), (-1, -1)))]
        # Explicit stack in reverse child order: the same preorder as a recursive visit.
        while stack:
            s, seq = stack.pop()
            self.histories += 1
            kind, payload = expand(game, s)
            if kind == TERMINAL:
                self.terminals += 1
                continue
            if kind == CHANCE:
                self.chance_edges += len(payload)
                for prob, c in reversed(payload):
                    if not prob > 0.:
                        raise ValueError('chance outcomes must have positive probability')
                    stack.append((c, seq))
                continue
            key, kids = payload
            if key not in self.rows:
                self.rows[key] = len(self.keys)
                self.keys.append(key)
                seats.append(kind)
                counts.append(len(kids))
                parents.append(seq[kind])
            i = self.rows[key]
            if seats[i] != kind or counts[i] != len(kids) or parents[i] != seq[kind]:
                raise ValueError(f'imperfect recall or inconsistent actions at {key}')
            for a in range(len(kids) - 1, -1, -1):
                nseq = list(seq)
                nseq[kind] = (i, a)
                stack.append((kids[a], tuple(nseq)))
        self.seats = np.asarray(seats, np.int64)
        self.counts = np.asarray(counts, np.int64)
        self.parents = parents                       # (parent row, action) or (-1, -1)
        self.width = int(self.counts.max())
        self.n = len(self.keys)

    def uniform(self):
        return policy(np.zeros((self.n, self.width)), self.counts)

    def own_reach(self, p):
        own = np.ones(self.n)
        for i, (j, a) in enumerate(self.parents):
            if j >= 0:
                own[i] = own[j] * p[j, a]
        return own

    def rows_of(self, keys):
        return np.asarray([self.rows[k] for k in keys], np.int64)


# --------------------------------------------------------------------------- traversals

def _traverse(game, index_rows, p, seat, q, work):
    """One depth-first CFV pass for ``seat`` (as four_quadrant_cfr.procedural_round): q[i, a] accumulates
    (1 - 2 seat) * chance * opponent reach * child value; returns the root value (player 0)."""
    def visit(s, chance, reach):
        work.history_visits += 1
        kind, payload = expand(game, s)
        if kind == TERMINAL:
            return payload
        if kind == CHANCE:
            work.chance_outcomes += len(payload)
            contributions = [0.] * len(payload)
            for k in range(len(payload) - 1, -1, -1):
                prob, c = payload[k]
                child_chance = chance * prob
                contributions[k] = (child_chance / chance) * visit(c, child_chance, reach)
            total = 0.
            for x in contributions:
                total += x
            return total
        key, kids = payload
        i = index_rows[key]
        contributions = [0.] * len(kids)
        for a in range(len(kids) - 1, -1, -1):
            prob = p[i, a]
            mass = reach[kind] * prob
            nreach = (mass, reach[1]) if kind == 0 else (reach[0], mass)
            value = visit(kids[a], chance, nreach)
            if kind == seat:
                q[i, a] += (1 - 2 * seat) * chance * reach[1 - seat] * value
            contributions[a] = prob * value
        total = 0.
        for x in contributions:
            total += x
        return total

    return visit(game.root(), 1., (1., 1.))


def _recursion_guard():
    if sys.getrecursionlimit() < 10000:
        sys.setrecursionlimit(10000)


def best_response(game, index, p, seat, frozen=None, work=None):
    """Exact best response of ``seat`` against ``p`` by one depth-first traversal and a bottom-up max-sum
    over seat's information sets (perfect recall). Rows of ``seat`` in ``frozen`` (boolean mask) follow ``p``
    instead of maximizing (a constrained best response).

    Returns dict(value: seat's best-response value (seat's sign), W: per (row, action) counterfactual
    best-response values (chance x other reach; children added), V: per-row values, choice: argmax rows)."""
    _recursion_guard()
    work = Work() if work is None else work
    W = np.zeros((index.n, index.width))
    root = [0.]
    sign = 1 - 2 * seat
    rows = index.rows

    def visit(s, chance, other, last):
        work.history_visits += 1
        kind, payload = expand(game, s)
        if kind == TERMINAL:
            v = sign * chance * other * payload
            if last is None:
                root[0] += v
            else:
                W[last] += v
            return
        if kind == CHANCE:
            work.chance_outcomes += len(payload)
            for prob, c in payload:
                visit(c, chance * prob, other, last)
            return
        key, kids = payload
        i = rows[key]
        for a, c in enumerate(kids):
            if kind == seat:
                visit(c, chance, other, (i, a))
            else:
                visit(c, chance, other * p[i, a], last)

    visit(game.root(), 1., 1., None)
    work.br_traversals_eval += 1
    V = np.zeros(index.n)
    choice = np.full(index.n, -1)
    for i in range(index.n - 1, -1, -1):
        if index.seats[i] != seat:
            continue
        n = index.counts[i]
        if frozen is not None and frozen[i]:
            V[i] = float(p[i, :n] @ W[i, :n])
        else:
            choice[i] = int(np.argmax(W[i, :n]))
            V[i] = W[i, choice[i]]
        j, a = index.parents[i]
        if j < 0:
            root[0] += V[i]
        else:
            W[j, a] += V[i]
    return dict(value=root[0], W=W, V=V, choice=choice)


def nashconv(game, index, p, work=None):
    """(NashConv, [BR value of seat 0, BR value of seat 1]) of the profile p (seat values in own signs)."""
    v = [best_response(game, index, p, s, work=work)['value'] for s in (0, 1)]
    return v[0] + v[1], v


def expected_value(game, index, p):
    """Player 0's expected utility of the profile p (one traversal)."""
    _recursion_guard()
    rows = index.rows

    def visit(s):
        kind, payload = expand(game, s)
        if kind == TERMINAL:
            return payload
        if kind == CHANCE:
            return sum(prob * visit(c) for prob, c in payload)
        key, kids = payload
        i = rows[key]
        return sum(p[i, a] * visit(c) for a, c in enumerate(kids))

    return visit(game.root())


# --------------------------------------------------------------------------- compiled form

def compile_game(game, index):
    """The protocol expanded once into ``generic_neural_tree`` form; rows coincide with ``index``."""
    _recursion_guard()

    def build(s):
        kind, payload = expand(game, s)
        if kind == TERMINAL:
            return Node(-1, payoff=float(payload))
        if kind == CHANCE:
            return Node(-2, tuple((float(prob), build(c)) for prob, c in payload))
        key, kids = payload
        i = index.rows[key]
        return Node(kind, tuple((1., build(c)) for c in kids), info=i, observation=i, channel=0)

    tree = compile_tree(build(game.root()), np.zeros((index.n, 1)), 1.)
    if not np.array_equal(tree.groups[:, 0], np.arange(index.n)):
        raise AssertionError('compiled rows differ from the depth-first index')
    if not (np.array_equal(tree.counts, index.counts) and np.array_equal(tree.seats, index.seats)):
        raise AssertionError('compiled counts or seats differ')
    return tree


# --------------------------------------------------------------------------- solver

class Solver:
    """Depth-first (or compiled) CFR+/PDCFR+ over a protocol game with frozen information sets.

    frozen: dict {row: probability vector} for rows of either player that keep a fixed policy.
    init: optional initial current strategy (rows x width); default uniform with zero regret mass, as
    ``four_quadrant_cfr.initial``.
    """

    def __init__(self, game, index=None, method='pdcfr+', frozen=None, engine='compiled', init=None,
                 tree=None):
        self.game = game
        self.index = Index(game) if index is None else index
        self.schedule = SCHEDULES[method]
        self.method = method
        self.engine = engine
        ix = self.index
        p = ix.uniform() if init is None else np.array(init, float)
        self.frozen = np.zeros(ix.n, bool)
        self.fixed = np.zeros((ix.n, ix.width))
        for row, vec in (frozen or {}).items():
            vec = np.asarray(vec, float)
            self.frozen[row] = True
            self.fixed[row, :len(vec)] = vec
            p[row] = self.fixed[row]
        self.state = state_from(p, regret_mass=0.)
        self.seats_eff = np.where(self.frozen, -1, ix.seats).astype(ix.seats.dtype)
        self.t = 0
        self.work = Work()
        if engine == 'compiled':
            self.tree = compile_game(game, ix) if tree is None else tree
            data = list(self.tree.data)
            data[-2] = self.seats_eff              # (..., counts, seats, width): apply_seat skips frozen rows
            self.data = tuple(data)
        elif engine != 'depth-first':
            raise ValueError(engine)
        self.free_rows = [int(np.sum((ix.seats == s) & ~self.frozen)) for s in (0, 1)]

    def _round_depth_first(self):
        ix, game, sch = self.index, self.game, self.schedule
        _recursion_guard()
        p = self.state[0]
        self.t += 1
        for seat in (0, 1):
            q = np.zeros_like(p)
            _traverse(game, ix.rows, p, seat, q, self.work)
            weighted = p * ix.own_reach(p)[:, None]
            apply_seat(*self.state, q, weighted, ix.counts, self.seats_eff, seat, sch.kind, sch.alpha, sch.beta,
                       sch.gamma, sch.damping, self.t, self.t)

    def run(self, iterations):
        if self.engine == 'depth-first':
            for _ in range(iterations):
                self._round_depth_first()
        else:
            advance(self.state, self.data, self.schedule, self.t, self.t + iterations)
            self.t += iterations
            self.work.history_visits += 2 * iterations * self.index.histories
            self.work.chance_outcomes += 2 * iterations * self.index.chance_edges
        self.work.iterations += iterations
        self.work.regret_row_updates += iterations * sum(self.free_rows)
        return self

    def average(self):
        """Deployed average strategy; frozen rows are their fixed policy."""
        avg = policy(self.state[2], self.index.counts)
        avg[self.frozen] = self.fixed[self.frozen]
        return avg

    def current(self):
        cur = self.state[0].copy()
        cur[self.frozen] = self.fixed[self.frozen]
        return cur

    def nashconv(self, which='average'):
        """Exact (constrained) NashConv of the average or current strategy: each seat's best response with its
        own frozen rows held fixed. Seat values are returned in their own signs."""
        p = self.average() if which == 'average' else self.current()
        if self.engine == 'compiled' and not self.frozen.any():
            v = best_responses(p, self.tree.data)
            self.work.br_traversals_eval += 2
            self.work.history_visits += 2 * self.index.histories
            return float(v.sum()), [float(v[0]), float(v[1])]
        v = [best_response(self.game, self.index, p, s, frozen=self.frozen, work=self.work)['value']
             for s in (0, 1)]
        return v[0] + v[1], v

    def solve(self, tol=1e-10, max_iterations=1 << 16, check=None):
        """Iterate until the constrained NashConv of the average is <= tol (checked at powers of two, then
        every ``check`` iterations) or until max_iterations. Returns the last NashConv."""
        nc = None
        nxt = 1
        while self.t < max_iterations:
            step = min(nxt, max_iterations) - self.t
            if step > 0:
                self.run(step)
            nc, _ = self.nashconv()
            if nc <= tol:
                break
            nxt = nxt * 2 if check is None or nxt < check else nxt + check
        return nc


# --------------------------------------------------------------------------- native rows

def native_rows(name, index):
    """perm such that native_policy = p[perm]: native ``game_info`` rows (observation index of the public
    path, private rank) matched to RulesGame keys (player, public path, card)."""
    from native_provider import load_module
    info = load_module().game_info(name)
    paths = [tuple(x) for x in info['paths']]
    groups = np.asarray(info['groups'])
    seats = np.asarray(info['seats'])
    perm = np.empty(len(groups), np.int64)
    for row, (obs, rank) in enumerate(groups):
        key = (int(seats[row]), paths[obs], int(rank))
        perm[row] = index.rows[key]
    if len(groups) != index.n or not np.array_equal(np.asarray(info['counts']), index.counts[perm]):
        raise AssertionError('native rows do not match the protocol index')
    return perm


def native_exploit(name, index, p, perm=None):
    """Native ``exploit`` (NashConv / 2) of the profile p given in protocol rows."""
    from native_provider import load_module
    module = load_module()
    perm = native_rows(name, index) if perm is None else perm
    width = int(module.game_info(name)['width'])
    return float(module.exploit(name, np.ascontiguousarray(p[perm, :width])))


def tree_rows(name, index):
    """perm such that materialized_policy = p[perm] for ``four_quadrant_cfr.materialized(name)``, matching
    (observation, channel) groups through ``negamix_implicit.ImplicitGame``'s public-path labels."""
    from four_quadrant_cfr import materialized, procedural
    tree = materialized(name)
    implicit = procedural(name)
    lookup = {}
    for key, row in index.rows.items():
        p, public, priv = key
        lookup[(implicit.public_paths[public], 0 if priv is None else int(priv))] = row
    perm = np.asarray([lookup[tuple(int(x) for x in g)] for g in tree.groups], np.int64)
    if not (np.array_equal(tree.counts, index.counts[perm]) and np.array_equal(tree.seats, index.seats[perm])):
        raise AssertionError('materialized rows do not match the protocol index')
    return tree, perm
