"""Exact streaming public forests and strategic backups. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix

from negamix_boundary import digest, make_local_map
from negamix_rules import rules


EMPTY = ((-1, -1), (-1, -1))
ROOT = -1


@dataclass(frozen=True, slots=True)
class Context:
    state: object
    path: int = 0
    chance: float = 1.
    sequence: tuple = EMPTY


@dataclass(frozen=True, slots=True)
class Forest:
    observation: int
    roots: tuple
    infos: np.ndarray

    @property
    def identity(self):
        return np.array([root.path for root in self.roots], dtype=np.int64)


@dataclass
class Layout:
    tree: tuple
    roots: np.ndarray
    kinds: np.ndarray
    live: np.ndarray
    cutoffs: tuple

    @property
    def nodes(self):
        return np.arange(len(self.kinds))


class ImplicitGame:
    """Only rules, public decision labels and policy coordinates persist."""

    path_radix = 16
    wide_deal_root = False

    def __init__(self, source):
        self.rules = rules(source) if isinstance(source, str) else source
        self.root = Context(self.rules.root)
        self.successor_calls = 0
        self.generated_edges = 0
        self.public_paths = {}

        label = getattr(self.rules, "observation", None)
        def public_visit(state):
            if state.actor >= 0:
                index = len(self.public_paths) if label is None else label(state)
                self.public_paths.setdefault(state.public, index)
            if state.actor != -1:
                for _, child in self.rules.edges(state, public_only=True):
                    self.generated_edges += 1
                    public_visit(child)

        public_visit(self.root.state)
        self.paths = tuple(sorted(self.public_paths, key=self.public_paths.get))
        if [self.public_paths[path] for path in self.paths] != list(range(len(self.paths))):
            raise ValueError("public observation labels must be unique and dense")
        self.indices = {}
        groups, parents, counts, seats, occurrences = [], [], [], [], []

        def discover(ctx):
            actor = ctx.state.actor
            if actor == -1:
                return
            edges = self.edges(ctx)
            if actor >= 0:
                key = self.info_key(ctx.state)
                parent = ctx.sequence[actor]
                if key not in self.indices:
                    self.indices[key] = len(counts)
                    groups.append(key)
                    parents.append(parent)
                    counts.append(len(edges))
                    seats.append(actor)
                    occurrences.append(0)
                i = self.indices[key]
                if parents[i] != parent or counts[i] != len(edges) or seats[i] != actor:
                    raise ValueError('inconsistent action set or perfect recall')
                occurrences[i] += 1
            for a, edge in enumerate(edges):
                discover(self.child(ctx, a, edge))

        discover(self.root)
        self.groups = np.asarray(groups)
        self.parent_seq = np.asarray(parents)
        self.counts = np.asarray(counts)
        self.seats = np.asarray(seats)
        self.occurrences = np.asarray(occurrences)
        self.width = int(max(counts))

    def info_key(self, state):
        rank = 0 if state.cards is None else state.cards[state.actor]
        return self.public_paths[state.public], rank

    def info(self, ctx):
        return self.indices[self.info_key(ctx.state)]

    def edges(self, ctx):
        self.successor_calls += 1
        edges = tuple(self.rules.edges(ctx.state))
        self.generated_edges += len(edges)
        return edges

    def child(self, ctx, a, edge):
        probability, state = edge
        actor = ctx.state.actor
        seq = ctx.sequence
        if actor >= 0:
            action = (self.info(ctx), a)
            seq = (action, seq[1]) if actor == 0 else (seq[0], action)
        if self.wide_deal_root and ctx.path == 0:
            # Reserve digit zero as a delimiter for the wide initial private deal.
            path = (a + 1) * self.path_radix
        else:
            if a >= self.path_radix - 1:
                raise ValueError(f'path encoding allows a maximum of {self.path_radix - 1} actions')
            path = ctx.path * self.path_radix + a + 1
        if path >= 2**63:
            raise ValueError('path encoding exhausted signed 64-bit identity')
        return Context(state, path, ctx.chance * probability, seq)

    def decode(self, path):
        moves = []
        while path:
            path, action = divmod(int(path), self.path_radix)
            if self.wide_deal_root and action == 0:
                moves.append(path - 1)
                break
            moves.append(action - 1)
        ctx = self.root
        for a in reversed(moves):
            ctx = self.child(ctx, a, self.edges(ctx)[a])
        return ctx

    def children(self, ctx):
        for a, edge in enumerate(self.edges(ctx)):
            yield self.child(ctx, a, edge)

    def forest(self, observation):
        if observation == ROOT:
            return Forest(ROOT, (self.root,), np.arange(len(self.counts)))
        if not 0 <= observation < len(self.paths):
            raise ValueError('unknown public boundary')
        target = self.paths[observation]
        roots = []

        def replay(ctx):
            path = ctx.state.public
            if path != target[:len(path)] or ctx.state.actor == -1:
                return
            if path == target and ctx.state.actor >= 0:
                roots.append(ctx)
                return
            for child in self.children(ctx):
                replay(child)

        replay(self.root)
        if not roots:
            raise ValueError('public boundary is empty')
        inside = [i for i, (obs, _) in enumerate(self.groups)
                  if self.paths[obs][:len(target)] == target]
        return Forest(observation, tuple(roots), np.asarray(inside, dtype=np.int64))

    def successors(self, forest, lookup=None):
        lookup = self.forest if lookup is None else lookup
        observations = set()

        def feed(ctx):
            if ctx.state.actor == -1:
                return
            if ctx.state.actor >= 0:
                observations.add(self.info_key(ctx.state)[0])
            else:
                for child in self.children(ctx):
                    feed(child)

        for root in forest.roots:
            if root.state.actor == -2:
                feed(root)
            else:
                for child in self.children(root):
                    feed(child)
        for observation in sorted(observations - {forest.observation}):
            yield lookup(observation)

    def entry_sequences(self, forest):
        return np.asarray([root.sequence for root in forest.roots]).transpose(1, 0, 2)

    def ancestor_reach(self, policy, keys):
        reach = np.ones(len(keys))
        for k, (i, a) in enumerate(keys):
            while i >= 0:
                reach[k] *= policy[i, a]
                i, a = self.parent_seq[i]
        return reach

    def layout(self, forest, depth):
        """Compile only the requested local prefix, with streaming cutoffs."""
        records, cutoffs, roots = [], [], []
        live = set()

        branch_depths = depth if isinstance(depth, tuple) else None
        if branch_depths is not None and (not branch_depths or min(branch_depths) < 1):
            raise ValueError('branch depths must be positive')
        limit = 1 if branch_depths is not None else -1 if depth is None else depth

        def walk(ctx, remaining, branch_pending):
            actor = ctx.state.actor
            i = self.info(ctx) if actor >= 0 else -1
            index = len(records)
            cut = actor >= 0 and remaining == 0
            kind = -3 if cut else actor
            records.append(None)
            edges = []
            if cut:
                cutoffs.append((index, ctx))
            elif actor != -1:
                if i >= 0:
                    live.add(i)
                for a, child in enumerate(self.children(ctx)):
                    first = branch_pending and actor >= 0
                    if first and len(branch_depths) != self.counts[i]:
                        raise ValueError('branch depths must cover all first-decision actions')
                    next_depth = branch_depths[a]-1 if first else remaining-(actor >= 0)
                    edges.append(walk(child, next_depth, branch_pending and not first))
            records[index] = (edges, kind, i, ctx.chance, ctx.state.payoff / self.rules.units)
            return index

        for root in forest.roots:
            roots.append(walk(root, limit, branch_depths is not None))
        edges, kinds, info, chance, payoff = zip(*records)
        children = np.full((len(edges), max(1, max(map(len, edges)))), -1, dtype=np.int64)
        for i, edge in enumerate(edges):
            children[i, :len(edge)] = edge
        kinds = np.asarray(kinds)
        # Within these rules each information-set member has the same public
        # action depth. Count nevertheless, and reject unsupported rule adapters.
        active = np.bincount(np.asarray(info)[kinds >= 0], minlength=len(self.counts))
        live = np.asarray(sorted(live), dtype=np.int64)
        if np.any(active[live] != self.occurrences[live]):
            raise ValueError('depth would split an information set')
        tree = (children, kinds, np.asarray(info), np.asarray(chance), np.asarray(payoff),
                np.empty((2, 0, 2), dtype=np.int64), np.empty(0, dtype=np.int64),
                self.parent_seq, self.counts, self.seats, self.width)
        return Layout(tree, np.asarray(roots), kinds, live, tuple(cutoffs))

    def value(self, ctx, policy, q=None, reach=(1., 1.)):
        actor = ctx.state.actor
        if actor == -1:
            return ctx.state.payoff / self.rules.units
        weighted = 0.
        i = self.info(ctx) if actor >= 0 else -1
        for a, edge in enumerate(self.edges(ctx)):
            probability = edge[0] if actor == -2 else policy[i, a]
            other = reach
            if q is not None and actor >= 0:
                mass = reach[actor] * probability
                other = (mass, reach[1]) if actor == 0 else (reach[0], mass)
            value = self.value(self.child(ctx, a, edge), policy, q, other)
            if q is not None and actor >= 0:
                q[i, a] += (1 - 2 * actor) * ctx.chance * reach[1 - actor] * value
            weighted += probability * value
        return weighted

    def best_responses(self, policy):
        """Pool exact terminal coefficients by last own sequence, then maximize."""
        rewards = np.zeros_like(policy)
        values = np.zeros(2)

        def visit(ctx, reach):
            actor = ctx.state.actor
            if actor == -1:
                payoff = ctx.chance * ctx.state.payoff / self.rules.units
                for seat, (i, a) in enumerate(ctx.sequence):
                    v = (1 - 2 * seat) * payoff * reach[1 - seat]
                    if i < 0:
                        values[seat] += v
                    else:
                        rewards[i, a] += v
                return
            for a, child in enumerate(self.children(ctx)):
                if actor >= 0:
                    next_reach = list(reach)
                    next_reach[actor] *= policy[self.info(ctx), a]
                else:
                    next_reach = reach
                visit(child, next_reach)

        visit(self.root, (1., 1.))
        for i in range(len(self.counts) - 1, -1, -1):
            value = max(rewards[i, :self.counts[i]])
            parent, a = self.parent_seq[i]
            if parent < 0:
                values[self.seats[i]] += value
            else:
                rewards[parent, a] += value
        return values

    def contribution(self, ctx, policy, hero, offsets, rival, x, y, factor,
                     rows, cols, coeff, dependencies):
        actor = ctx.state.actor
        if actor == -1:
            i, a = ctx.sequence[1 - hero]
            rows.append(rival[i] + a if i >= 0 and rival[i] >= 0 else y)
            cols.append(x)
            coeff.append((2 * hero - 1) * ctx.chance * ctx.state.payoff
                         / self.rules.units * factor)
            return
        i = self.info(ctx) if actor == hero else -1
        for a, child in enumerate(self.children(ctx)):
            col, weight = x, factor
            if i >= 0:
                if offsets is not None and offsets[i] >= 0:
                    col = offsets[i] + a
                else:
                    weight *= policy[i, a]
                    dependencies.add(i)
            self.contribution(child, policy, hero, offsets, rival, col, y, weight,
                              rows, cols, coeff, dependencies)

    def model(self, forest, live, policy, hero, assemble=None):
        def streaming(shape, hs, os, offsets, rival, _fixed):
            rows, cols, values = [], [], []
            dependencies = set()
            for root, x, y in zip(forest.roots, hs, os):
                self.contribution(root, policy, hero, offsets, rival, x, y, 1.,
                                  rows, cols, values, dependencies)
            payoff = coo_matrix((values, (rows, cols)), shape=shape).tocsr()
            payoff.eliminate_zeros()
            return payoff

        return make_local_map(self, forest.observation, forest.identity, forest.infos,
                              self.entry_sequences(forest), live, policy, hero,
                              streaming if assemble is None else assemble)
