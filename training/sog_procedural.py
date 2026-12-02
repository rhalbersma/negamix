"""Procedural GT-CFR traversal with frozen allocation semantics. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from cfr_optimizer import discount
from negamix_implicit import ImplicitGame
from published_poker_tree import average_rows
from published_sog_leduc import PREDICTIVE, follow_reach, update_gadget
from sog_value_inference import decode, normalized_factors
from four_quadrant_cfr import initial


@dataclass
class Work:
    history_visits: int = 0
    boundary_queries: int = 0
    expansion_visits: int = 0
    resolves: int = 0
    action_updates: int = 0
    backup_passes: int = 0


class ProceduralLeduc:
    def __init__(self):
        self.game = g = ImplicitGame('leduc')
        self.rows = np.array([np.flatnonzero(g.groups[:, 0] == o) for o in range(len(g.paths))])
        self.rows = np.array([rows[np.argsort(g.groups[rows, 1])] for rows in self.rows])
        self.counts, self.seats = g.counts, g.seats
        self.uniform = initial(self.counts, g.width)[0]
        self.public_seats = g.seats[self.rows[:, 0]]
        self.first = g.public_paths[()]
        self.following = [[] for _ in g.paths]
        for o, path in enumerate(g.paths):
            if path:
                parent = next(g.public_paths[path[:n]] for n in range(len(path)-1, -1, -1)
                              if path[:n] in g.public_paths)
                self.following[parent].append(o)
        self.breadth_first = [self.first]
        for o in self.breadth_first:
            self.breadth_first.extend(self.following[o])
        self.roots = g.forest(self.first).roots

    def obs(self, ctx):
        return self.game.public_paths[ctx.state.public]

    @property
    def static_history_bytes(self):
        # The adapter's public paths, own sequence and info coordinates are
        # retained. There are no persistent hidden-history topology arrays.
        return 0


@dataclass
class SearchResult:
    policy: np.ndarray
    reached: dict
    cap_terms: dict
    values: dict
    expanded: np.ndarray
    work: Work
    query: tuple | None = None


@dataclass
class FrontierQuery:
    random: np.random.RandomState
    seen: int = 0
    chosen: tuple | None = None

    def observe(self, observation, factors):
        self.seen += 1
        if self.random.random_sample()*self.seen < 1.:
            self.chosen = (observation, factors.copy())


def _sample(random, probabilities, total):
    z = random.random_sample()*total
    j = 0
    while j+1 < len(probabilities) and z >= probabilities[j]:
        z -= probabilities[j]
        j += 1
    return j


class ProceduralSoG:
    """Same PUCT and PDCFR+ choices, with only transient private histories."""

    def __init__(self, chart, model, *, mix=.5, exploration=1.25, predictor=None):
        self.chart = chart
        self.model = model
        self.predictor = predictor
        self.mix = mix
        self.exploration = exploration

    def _prefix(self, roots, entry, flags, p):
        c, g = self.chart, self.chart.game
        found = {}

        def visit(ctx, reach):
            found[ctx.path] = ctx, reach
            actor = ctx.state.actor
            if actor == -1 or (actor >= 0 and not flags[c.obs(ctx)]):
                return
            row = g.info(ctx) if actor >= 0 else -1
            for action, edge in enumerate(g.edges(ctx)):
                child = g.child(ctx, action, edge)
                if actor >= 0:
                    nxt = list(reach)
                    nxt[actor] *= p[row, action]
                else:
                    nxt = reach
                visit(child, nxt)

        for root, values in zip(roots, entry, strict=True):
            visit(root, values)
        return found

    def _neural(self, found, flags, prior, root_obs, query=None):
        c = self.chart
        factors = {}
        for ctx, reach in found.values():
            if ctx.state.actor < 0:
                continue
            o = c.obs(ctx)
            if o == root_obs or not flags[o]:
                ranks = ctx.state.cards
                pair = factors.setdefault(o, np.zeros((2, 3)))
                pair[0, ranks[0]], pair[1, ranks[1]] = reach
        return self._boundary(factors, prior, root_obs, query)

    def _predict(self, observations, factors):
        if self.predictor is not None:
            return self.predictor.infer_batch(observations, factors)
        c = self.chart
        values, policies = zip(*(decode(self.model, o, r, c.counts[c.rows[o, 0]])
                                 for o, r in zip(observations, factors, strict=True)), strict=True)
        return values, policies

    def _boundary(self, factors, prior, root_obs, query=None):
        observations = np.asarray(sorted(factors), dtype=np.int64)
        normal = np.asarray([normalized_factors(factors[o]) for o in observations])
        if query is not None:
            for o, r in zip(observations, normal, strict=True):
                if o != root_obs:
                    query.observe(o, r)
        values, policies = self._predict(observations, normal)
        messages = {}
        for o, v, p in zip(observations, values, policies, strict=True):
            pair = factors[o]
            prior[self.chart.rows[o]] = p
            if o != root_obs:
                if pair[1].sum() <= 0.:
                    v[0] = 0.
                if pair[0].sum() <= 0.:
                    v[1] = 0.
                messages[o] = v
        return messages

    def _backup(self, roots, found, flags, p, messages):
        c, g = self.chart, self.chart.game
        q, mass = np.zeros_like(p), np.zeros(len(p))
        out = {}
        def visit(ctx):
            actor = ctx.state.actor
            if actor == -1:
                payoff = ctx.state.payoff/g.rules.units
                v = np.array([payoff, -payoff])
            elif actor >= 0 and not flags[c.obs(ctx)]:
                x, y = ctx.state.cards
                leaf = messages[c.obs(ctx)]
                v = np.array([leaf[0, x], leaf[1, y]])
            else:
                edges = g.edges(ctx)
                children = [None]*len(edges)
                for a in range(len(edges)-1, -1, -1):
                    child = g.child(ctx, a, edges[a])
                    children[a] = child, visit(child)
                v = np.zeros(2)
                if actor >= 0:
                    row = g.info(ctx)
                    factor = ctx.chance*found[ctx.path][1][1-actor]
                    mass[row] += factor
                for a, (child, term) in enumerate(children):
                    if actor == -2:
                        probability = child.chance/ctx.chance
                    else:
                        probability = p[row, a]
                        q[row, a] += factor*term[actor]
                    for s in (0, 1):
                        v[s] += probability*term[s]
            out[ctx.path] = v
            return v

        for root in reversed(roots):
            visit(root)
        return q, mass, out

    def _grow(self, random, roots, entry, flags, p, prior, q, mass, visits):
        c, g = self.chart, self.chart.game
        joint = np.asarray([root.chance*reach[0]*reach[1] for root, reach in zip(roots, entry, strict=True)])
        if joint.sum() <= 0.:
            return 0, -1
        ctx = roots[_sample(random, joint, joint.sum())]
        work = 1
        while ctx.state.actor != -1:
            actor = ctx.state.actor
            if actor >= 0:
                o = c.obs(ctx)
                if not flags[o]:
                    flags[o] = True
                    return work, o
            edges = g.edges(ctx)
            n = len(edges)
            if actor == -2:
                chances = [g.child(ctx, a, edge).chance for a, edge in enumerate(edges)]
                a = _sample(random, chances, ctx.chance)
            else:
                row = g.info(ctx)
                if random.random_sample() < .5:
                    best, a = -np.inf, 0
                    scale = self.exploration*sqrt(visits[row, :n].sum()+1.)
                    for k in range(n):
                        v = q[row, k]/mass[row] if mass[row] > 0. else 0.
                        offer = v+scale*prior[row, k]/(1.+visits[row, k])
                        if offer > best:
                            best, a = offer, k
                else:
                    a = _sample(random, p[row, :n], 1.)
                visits[row, a] += 1
            ctx = g.child(ctx, a, edges[a])
            work += 1
        return work, -1

    def _prepare(self, roots):
        pass

    def _phase(self, roots, entry, active, p, prior, root_obs, seat, hero, cap_weight, work, query):
        c = self.chart
        found = self._prefix(roots, entry, active, p)
        messages = self._neural(found, active, prior, root_obs, query)
        q, mass, values = self._backup(roots, found, active, p, messages)
        work.history_visits += 2*len(found)
        work.boundary_queries += len(messages)
        terms, representatives = [], {}
        for key, (state, reach) in found.items():
            actor = state.state.actor
            if cap_weight and actor >= 0:
                terms.append((key, cap_weight*state.chance*reach[hero]*values[key][seat]))
            if actor == seat and active[c.obs(state)]:
                representatives[c.game.info(state)] = reach[seat]
        return q, mass, representatives, np.column_stack([values[root.path] for root in roots]), terms

    def _advance(self, seat, retain, prediction, w, q, p, regret, average, representatives):
        c = self.chart
        updated = 0
        for row, x in representatives.items():
            n = c.counts[row]
            updated += int(n)
            baseline = np.sum(p[row, :n]*q[row, :n])
            average[row, :n] += w*x*p[row, :n]
            gain = q[row, :n]-baseline
            regret[row, :n] = np.maximum(0., retain*regret[row, :n]+gain)
            scores = np.maximum(0., prediction*regret[row, :n]+gain)
            total = scores.sum()
            p[row, :n] = scores/total if total > 0. else 1./n
        return updated

    def solve(self, roots, base, cap, hero, budget, seed, *, record=False):
        c = self.chart
        p = c.uniform.copy()
        prior = p.copy()
        regret, average, visits = (np.zeros_like(p) for _ in range(3))
        cap_terms, samples = {}, []
        follow = np.full((3, 2), .5)
        gadget, average_follow = np.zeros_like(follow), np.zeros_like(follow)
        hands = np.array([r.state.cards for r in roots])
        chance = np.array([r.chance for r in roots])
        indices = np.arange(len(roots))
        active = np.zeros(len(c.rows), dtype=bool)
        o = c.obs(roots[0])
        active[o] = True
        random, work = np.random.RandomState(seed), Work(resolves=1)
        query = FrontierQuery(random) if record else None
        total_weight = 0.
        self._prepare(roots)
        for t in range(1, budget+1):
            w = float(t)**PREDICTIVE.gamma
            total_weight += w
            for seat in (0, 1):
                entry = follow_reach(base, indices, hands, hero if cap is not None else -1, follow, self.mix)
                if seat == 0:
                    expansion_entry = entry
                q, mass, representatives, v, terms = self._phase(
                    roots, entry, active, p, prior, o, seat, hero, w if seat == 1-hero else 0., work, query)
                work.backup_passes += 1
                if seat == 0:
                    combined, combined_mass = q, mass
                else:
                    rows = c.seats == 1
                    combined[rows], combined_mass[rows] = q[rows], mass[rows]
                retain, prediction = discount(t-1, PREDICTIVE.alpha, PREDICTIVE.damping), discount(t, PREDICTIVE.alpha, PREDICTIVE.damping)
                if seat == 1-hero:
                    if cap is not None:
                        work.action_updates += 2*len(cap)
                        average_follow += w*follow
                        follow = update_gadget(gadget, follow, indices, hands, base, chance,
                                               v, hero, cap, True, retain, prediction)
                    for key, term in terms:
                        cap_terms[key] = cap_terms.get(key, 0.)+term
                work.action_updates += self._advance(
                    seat, retain, prediction, w, q, p, regret, average, representatives)
            avg = average_rows(average, p, c.counts)
            if t == budget:
                readout = active.copy()
            explored, expanded = self._grow(random, roots, expansion_entry, active, avg, prior,
                                              combined, combined_mass, visits)
            work.expansion_visits += explored
            samples.append(expanded)
        if cap is not None:
            follow = average_rows(average_follow, follow, np.full(3, 2))
        entry = follow_reach(base, indices, hands, hero if cap is not None else -1, follow, self.mix)
        found = self._prefix(roots, entry, readout, avg)
        work.history_visits += 2*len(found)
        messages = self._neural(found, readout, prior, o)
        work.boundary_queries += len(messages)
        _, _, final = self._backup(roots, found, readout, avg, messages)
        return SearchResult(avg, found, {h: v/total_weight for h, v in cap_terms.items()},
                            final, np.asarray(samples), work, None if query is None else query.chosen)

    def direct(self):
        c = self.chart
        result = c.uniform.copy()
        work = Work()
        pending = {c.first: (c.roots, np.ones((len(c.roots), 2)))}
        for o in c.breadth_first:
            roots, entry = pending.pop(o)
            factors = np.zeros((2, 3))
            for k, root in enumerate(roots):
                x, y = root.state.cards
                factors[0, x], factors[1, y] = entry[k]
            _, prior = self._predict(np.array([o], dtype=np.int64), normalized_factors(factors)[None])
            result[c.rows[o]] = prior[0]
            flags = np.zeros(len(c.rows), dtype=bool)
            flags[o] = True
            reached = self._prefix(roots, entry, flags, result)
            work.history_visits += len(reached)
            work.boundary_queries += 1
            children = {child: [] for child in c.following[o]}
            for ctx, reach in reached.values():
                if ctx.state.actor >= 0 and c.obs(ctx) in children:
                    children[c.obs(ctx)].append((ctx, reach))
            for child, items in children.items():
                roots, entry = zip(*items, strict=True)
                pending[child] = (roots, np.asarray(entry))
        return result, work

    def _handoff_terms(self, result, children, hero):
        return [result.cap_terms[ctx.path] for ctx in children]

    def evaluate(self, budget, seed):
        if budget == 0:
            return self.direct()
        c = self.chart
        final = c.uniform.copy()
        work = Work()
        for hero in (0, 1):
            rng = np.random.default_rng(np.random.SeedSequence((seed, hero)))
            pending = {c.first: (c.roots, np.ones((len(c.roots), 2)), None)}
            for o in c.breadth_first:
                if o not in pending:
                    continue
                roots, base, cap = pending.pop(o)
                if np.all(base[:, hero] == 0.):
                    continue
                s = int(rng.integers(2**30))
                out = self.solve(roots, base, cap, hero, budget, s)
                for label in vars(work):
                    setattr(work, label, getattr(work, label)+getattr(out.work, label))
                if c.public_seats[o] == hero:
                    final[c.rows[o]] = out.policy[c.rows[o]]
                foe = 1-hero
                children = {child: [] for child in c.following[o]}
                for ctx, reach in out.reached.values():
                    if ctx.state.actor >= 0 and c.obs(ctx) in children:
                        children[c.obs(ctx)].append((ctx, reach))
                for child, items in children.items():
                    roots, reach = zip(*items, strict=True)
                    cap = np.bincount([r.state.cards[foe] for r in roots],
                                      weights=self._handoff_terms(out, roots, hero), minlength=3)
                    pending[child] = (roots, np.asarray(reach), cap)
        return final, work
