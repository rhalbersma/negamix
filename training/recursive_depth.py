"""Balanced recursive predictive DCFR+ with explicit leaf semantics. SPDX-License-Identifier: BSL-1.0."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from cfr_optimizer import SCHEDULES, apply_seat, state_from
from four_quadrant_cfr import Kuhn13Procedural
from generic_neural_tree import policy
from negamix_implicit import ImplicitGame
from recursive_leaf_oracle import ContinuationLP, PublicEntries


class PokerAdapter:
    """Adapters expose opaque public, private-type and history keys."""

    def __init__(self, name):
        self.game = Kuhn13Procedural(name) if name == 'kuhn13' else ImplicitGame(name)
        self.root = self.game.root
        self.counts, self.seats = self.game.counts, self.game.seats
        self.parents = self.game.parent_seq
        self.width = self.game.width
        self.edges, self.child, self.info = self.game.edges, self.game.child, self.game.info
        self.occurrences = self.game.occurrences

    @staticmethod
    def actor(ctx):
        return ctx.state.actor

    @staticmethod
    def public_key(ctx):
        return ctx.state.public

    @staticmethod
    def history_key(ctx):
        return ctx.path

    @staticmethod
    def chance(ctx):
        return ctx.chance

    @staticmethod
    def sequences(ctx):
        return ctx.sequence

    @staticmethod
    def entry_type(ctx, seat):
        return ctx.state.cards[seat], ctx.sequence[seat]

    def payoff(self, ctx):
        return ctx.state.payoff / self.game.rules.units


@dataclass
class Work:
    prefix: int = 0
    continuation: int = 0
    neural_unsupported: int = 0
    solves: int = 0
    cache_hits: int = 0
    messages: int = 0
    cap_slack: float = 0.


class DepthProblem:
    def __init__(self, adapter, horizon=None, *, cut=None):
        self.adapter = adapter
        self.horizon = horizon
        self.cut = cut if cut is not None else lambda ctx, depth: horizon is not None and depth >= horizon
        self.roots = defaultdict(list)
        count = np.zeros_like(adapter.counts)
        changed = np.zeros_like(count, dtype=bool)
        self.setup_visits = 0
        public_cuts = {}

        def discover(ctx, depth):
            self.setup_visits += 1
            seat = adapter.actor(ctx)
            if seat == -1:
                return False
            if seat >= 0:
                public = adapter.public_key(ctx)
                stop = bool(self.cut(ctx, depth))
                if public_cuts.setdefault(public, stop) != stop:
                    raise ValueError('horizon splits a public observation')
                if stop:
                    self.roots[public].append(ctx)
                    return True
            results = [discover(adapter.child(ctx, a, edge), depth+(seat >= 0))
                       for a, edge in enumerate(adapter.edges(ctx))]
            below = any(results)
            if seat >= 0:
                row = adapter.info(ctx)
                count[row] += 1
                changed[row] |= below
            return below

        if horizon is None and cut is None:
            self.active = np.ones_like(count, dtype=bool)
            self.compatible = self.active.copy()
        else:
            discover(adapter.root, 0)
            self.active = count > 0
            self.compatible = self.active & ~changed
            if np.any((count != 0) & (count != adapter.occurrences)):
                raise ValueError('horizon splits an information set')
        self.positions = {adapter.history_key(ctx): (public, k)
                          for public, roots in self.roots.items() for k, ctx in enumerate(roots)}
        if len(self.positions) != sum(map(len, self.roots.values())):
            raise ValueError('boundary history keys are not unique')


class Boundary:
    def __init__(self, problem, mode, blueprint, selector=0, neural=None, entry_caps=False):
        self.problem, self.mode, self.selector = problem, mode, selector
        self.blueprint = blueprint
        self.entry_caps = entry_caps
        self.neural = neural
        self.cache, self.profile = {}, {}
        self.setup_visits = 0
        self.models = {}
        self.fallback = {}
        if mode not in ('profile', 'equilibrium', 'neural'):
            raise ValueError('invalid boundary semantics')
        if mode == 'neural' and neural is None:
            raise ValueError('neural boundary needs a frozen value checkpoint')
        if mode == 'profile':
            for key, roots in problem.roots.items():
                self.profile[key] = np.asarray([self.profile_value(ctx) for ctx in roots])
        elif mode == 'neural':
            self.models = {key: PublicEntries(problem.adapter, roots)
                           for key, roots in problem.roots.items()}
        else:
            self.models = {key: ContinuationLP(problem.adapter, roots)
                           for key, roots in problem.roots.items()}
            self.setup_visits = sum(model.visits for model in self.models.values())
            covered = set()
            for model in self.models.values():
                for rows in model.rows:
                    if covered.intersection(rows):
                        raise ValueError('an information set spans continuation forests')
                    covered.update(rows)

    def profile_value(self, ctx):
        self.setup_visits += 1
        g = self.problem.adapter
        actor = g.actor(ctx)
        if actor == -1:
            return g.payoff(ctx)
        total = 0.
        for a, edge in enumerate(g.edges(ctx)):
            child = g.child(ctx, a, edge)
            prob = g.chance(child)/g.chance(ctx) if actor == -2 else self.blueprint[g.info(ctx), a]
            total += prob*self.profile_value(child)
        return total

    def entries(self, strategy):
        # Reconstruct each entry's own realization from its strategic sequence.
        g = self.problem.adapter
        own = own_reach(g, strategy)
        return {key: np.asarray([[1. if i < 0 else own[i]*strategy[i, a]
                                  for i, a in g.sequences(ctx)] for ctx in roots])
                for key, roots in self.problem.roots.items()}

    def solution(self, key, reach, work):
        data = self.cache.get(key)
        if data is not None and np.array_equal(data[0], reach):
            work.cache_hits += 1
            return data[1]
        model = self.models[key]
        if self.mode == 'neural':
            if key not in self.fallback:
                self.fallback[key] = ContinuationLP(model.adapter, model.roots)
                work.continuation += self.fallback[key].visits
            model = self.fallback[key]
        answer = model.solve(reach, self.selector, self.blueprint if self.entry_caps else None)
        work.solves += answer.lp_calls
        work.cap_slack = max(work.cap_slack, answer.cap_slack)
        self.cache[key] = reach, answer
        return answer

    def messages(self, strategy, seat, work):
        if self.mode == 'profile':
            return self.profile
        messages = {}
        for key, reach in self.entries(strategy).items():
            model = self.models[key]
            v = None if self.mode == 'equilibrium' else self.neural(model, reach, seat)
            if v is None:
                work.neural_unsupported += self.mode == 'neural'
                result = self.solution(key, reach, work)
                vector, mass = result.deviation[seat], result.mass[seat]
                v = np.divide(vector, mass, out=np.zeros_like(vector), where=mass > 0)
            messages[key] = (1-2*seat)*v[model.entry[:, seat]]
            work.messages += 1
        return messages

    def stitch(self, strategy, work):
        # There is no neural policy in a value-only boundary. Use the same
        # frozen suffix used by the profile control when materializing it.
        if self.mode != 'equilibrium':
            return strategy.copy()
        result = strategy.copy()
        for key, reach in self.entries(strategy).items():
            for i, row in self.solution(key, reach, work).policy:
                result[i, :len(row)] = row
        return result

    @property
    def array_bytes(self):
        return (sum(x.nbytes for x in self.profile.values())
                + sum(model.array_bytes for model in (*self.models.values(), *self.fallback.values())))


def own_reach(g, p):
    own = np.ones(len(g.counts))
    for i, (parent, action) in enumerate(g.parents):
        if parent >= 0:
            own[i] = own[parent]*p[parent, action]
    return own


class RecursiveCFR:
    def __init__(self, problem, boundary, start):
        self.problem, self.boundary = problem, boundary
        self.state = state_from(start, regret_mass=0.)
        self.clock = np.zeros(len(start), dtype=np.int64)
        self.rounds = 0
        self.work = Work()

    def seat_backup(self, seat, strategy):
        problem, g = self.problem, self.problem.adapter
        messages = self.boundary.messages(strategy, seat, self.work)
        q = np.zeros_like(strategy)

        def visit(ctx, reach):
            self.work.prefix += 1
            actor = g.actor(ctx)
            if actor == -1:
                return g.payoff(ctx)
            cut = problem.positions.get(g.history_key(ctx))
            if cut is not None:
                key, pos = cut
                return messages[key][pos]
            info = g.info(ctx) if actor >= 0 else -1
            edges = g.edges(ctx)
            terms = [0.] * len(edges)
            for a in range(len(edges)-1, -1, -1):
                child = g.child(ctx, a, edges[a])
                if actor == -2:
                    probability = g.chance(child)/g.chance(ctx)
                    value = visit(child, reach)
                else:
                    probability = strategy[info, a]
                    mass = reach[actor]*probability
                    value = visit(child, (mass, reach[1]) if actor == 0 else (reach[0], mass))
                    if actor == seat:
                        q[info, a] += (1-2*seat)*g.chance(ctx)*reach[1-seat]*value
                terms[a] = probability*value
            total = 0.
            for term in terms:
                total += term
            return total

        value = visit(g.root, (1., 1.))
        return value, q

    def step(self):
        g = self.problem.adapter
        p = self.state[0]
        self.clock[self.problem.active] += 1
        active_clocks = np.unique(self.clock[self.problem.active])
        schedule = SCHEDULES['pdcfr+']
        # All rows for a seat use the same frozen traversal. Separate clocks
        # only affect the discounts of compatible rows carried across depths.
        for seat in (0, 1):
            _, q = self.seat_backup(seat, p)
            weighted = p*own_reach(g, p)[:, None]
            for t in active_clocks:
                seats = np.where(self.problem.active & (self.clock == t), g.seats, -1)
                apply_seat(*self.state, q, weighted, g.counts, seats, seat, schedule.kind,
                           schedule.alpha, schedule.beta, schedule.gamma, schedule.damping, t, t)
        self.rounds += 1

    def strategy(self, average=True):
        candidate = self.state[0].copy()
        if average:
            active = self.problem.active
            observed = active & (self.state[2].sum(axis=1) > 0.)
            candidate[observed] = policy(self.state[2][observed], self.problem.adapter.counts[observed])
            # Match the established full game convention at unobserved own
            # sequences. For inactive rows retain the frozen blueprint.
            unused = active & ~observed
            candidate[unused] = policy(np.zeros_like(candidate[unused]), self.problem.adapter.counts[unused])
        return self.boundary.stitch(candidate, self.work)

    def deepen(self, problem, boundary, blueprint, reuse):
        if problem.adapter is not self.problem.adapter or np.any(self.problem.active & ~problem.active):
            raise ValueError('new depth does not extend the same public game')
        if reuse not in ('cold', 'policy', 'compatible'):
            raise ValueError('unknown horizon transition')
        start = blueprint.copy()
        if reuse != 'cold':
            start[self.problem.active] = self.state[0][self.problem.active]
        new = RecursiveCFR(problem, boundary, start)
        if reuse == 'compatible':
            keep = self.problem.compatible
            for old, dest in zip(self.state[1:], new.state[1:]):
                dest[keep] = old[keep]
            new.clock[keep] = self.clock[keep]
        return new
