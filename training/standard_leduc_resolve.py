"""One-seat safe resolving in standard fixed-limit Leduc. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from standard_leduc_search import cfv, kernel_pass, layouts, reach_pass


TOLERANCE = 2e-12


class NumericalSolveError(RuntimeError):
    """No usable LP candidate despite the independently feasible blueprint."""


@dataclass
class Boundary:
    """Absolute resolving-seat action reach and opponent CBV caps, by rank."""

    reach: np.ndarray
    cap: np.ndarray


@njit
def opponent_values(policy, children, counts, owners, terms, nodes, hero, entry):
    """Opponent BR support function at the supplied resolving-seat reach."""
    reach = np.empty((len(policy), 3))
    reach[nodes[0]] = entry
    for h in nodes:
        for a in range(counts[h]):
            child = children[h, a]
            reach[child] = reach[h]
            if owners[h] == hero:
                reach[child] *= policy[h, :, a]
    values = np.empty((len(policy), 3))
    for h in nodes[::-1]:
        actor = owners[h]
        if actor == -1:
            for rank in range(3):
                values[h, rank] = cfv(terms[h], reach[h], 1 - hero, rank)
        elif actor == 1 - hero:
            for rank in range(3):
                value = values[children[h, 0], rank]
                for a in range(1, counts[h]):
                    value = max(value, values[children[h, a], rank])
                values[h, rank] = value
        else:
            values[h] = 0.
            for a in range(counts[h]):
                values[h] += values[children[h, a]]
    return reach, values


@njit
def update(row, regrets, scores, count):
    mean = 0.
    for a in range(count):
        mean += row[a] * scores[a]
    total = 0.
    for a in range(count):
        regrets[a] = max(0., regrets[a] + scores[a] - mean)
        total += regrets[a]
    for a in range(count):
        row[a] = regrets[a] / total if total > 0. else 1. / count


@njit
def gadget(blueprint, neutral, children, counts, owners, terms, nodes, hero,
           entry, cap, editable, budget, warm):
    """Alternating CFR+ with an opponent follow/terminate decision per rank."""
    root = nodes[0]
    policy, values = blueprint.copy(), terms.copy()
    regret = np.zeros_like(policy)
    mass = np.zeros_like(policy)
    take = np.full((3, 2), 0.5)
    take_regret = np.zeros_like(take)
    reach = np.empty((len(policy), 2, 3))
    reach[root, hero] = entry
    scores = np.zeros(policy.shape[-1])
    for h in nodes:
        if editable[h] or owners[h] == 1 - hero:
            if warm:
                regret[h] = .25 * policy[h]
            else:
                policy[h] = neutral[h]

    local_owners = owners[nodes]
    for it in range(1, budget + 1):
        for seat in (hero, 1 - hero):
            reach[root, 1 - hero] = take[:, 0]
            reach_pass(policy, children, counts, nodes, local_owners, reach)
            kernel_pass(policy, children, counts, nodes, local_owners, values)
            if seat != hero:
                for rank in range(3):
                    scores[0] = cfv(values[root], entry, seat, rank)
                    scores[1] = cap[rank]
                    update(take[rank], take_regret[rank], scores, 2)
            for h in nodes:
                if owners[h] != seat or (seat == hero and not editable[h]):
                    continue
                actions = counts[h]
                opposite = reach[h, 1 - seat]
                for rank in range(3):
                    for a in range(actions):
                        scores[a] = cfv(values[children[h, a]], opposite, seat, rank)
                    update(policy[h, rank], regret[h, rank], scores, actions)
        # Realization average, including the hero's own action reach.
        reach_pass(policy, children, counts, nodes, local_owners, reach)
        for h in nodes:
            if editable[h]:
                for rank in range(3):
                    mass[h, rank] += it * reach[h, hero, rank] * policy[h, rank]
    out = blueprint.copy()
    for h in nodes:
        if editable[h]:
            for rank in range(3):
                total = mass[h, rank].sum()
                if total > 0.:
                    out[h, rank] = mass[h, rank] / total
    return out


class Resolver:
    def __init__(self, chart):
        self.chart = chart
        self.game = game = chart.game
        self.children, self.counts = chart.tree[:2]
        self.owners = np.asarray(game.owner)
        self.term = game.term
        self.subtrees = {}

        def visit(h):
            nodes = [h]
            for child in game.ch[h]:
                nodes.extend(visit(child))
            self.subtrees[h] = np.array(nodes, dtype=int)
            return nodes

        visit(0)
        self.root_rows = {h: i for i, h in enumerate(game.ids)}
        self.layouts = {d: layouts(game, d) for d in (1, 2)}

    def trace(self, policy, root, hero, entry):
        return opponent_values(policy, self.children, self.counts, self.owners,
                               self.term, self.subtrees[root], hero, entry)

    def boundary(self, policy, root, hero):
        reaches, values = self.trace(policy, 0, hero, np.ones(3))
        return Boundary(reaches[root].copy(), values[root].copy())

    def editable(self, root, hero, depth):
        selected = np.zeros(self.game.N, dtype=np.bool_)
        if depth is None:
            nodes = self.subtrees[root]
            selected[nodes] = self.owners[nodes] == hero
        else:
            nodes, kinds, length = self.layouts[depth]
            i = self.root_rows[root]
            selected[nodes[i, :length[i]]] = kinds[i, :length[i]] == hero
        return selected

    def exact(self, policy, root, hero, boundary, editable):
        """Local sequence-form realization LP with a CBV Bellman epigraph."""
        from scipy.optimize import linprog
        from scipy.sparse import lil_matrix

        nodes = self.subtrees[root]
        idx = {h: i for i, h in enumerate(nodes)}
        n = len(nodes)
        opponent = 1 - hero
        dim = 6 * n
        eq, inequality = [], []
        objective = np.zeros(dim)
        scale = boundary.reach.sum()

        def x(h, r):
            return 3 * idx[h] + r

        def v(h, r):
            return 3 * n + x(h, r)

        for r in range(3):
            eq.append(([(x(root, r), 1.)], boundary.reach[r] / scale))
            inequality.append(([(v(root, r), 1.)], boundary.cap[r] / scale))
            objective[v(root, r)] = 1.
        for h in nodes:
            actor = self.owners[h]
            children = self.game.ch[h]
            for r in range(3):
                if actor == hero and editable[h]:
                    eq.append(([(x(h, r), -1.), *[(x(c, r), 1.) for c in children]], 0.))
                else:
                    for a, child in enumerate(children):
                        p = policy[h, r, a] if actor == hero else 1.
                        eq.append(([(x(child, r), 1.), (x(h, r), -p)], 0.))
                if actor == -1:
                    coefficients = self.term[h, r, :] if opponent == 0 else -self.term[h, :, r]
                    eq.append(([(v(h, r), -1.), *[(x(h, s), coeff)
                               for s, coeff in enumerate(coefficients)]], 0.))
                elif actor == opponent:
                    for child in children:
                        inequality.append(([(v(child, r), 1.), (v(h, r), -1.)], 0.))
                else:
                    eq.append(([(v(h, r), -1.), *[(v(c, r), 1.) for c in children]], 0.))

        def sparse(rows):
            matrix = lil_matrix((len(rows), dim))
            bound = np.empty(len(rows))
            for i, (coeffs, limit) in enumerate(rows):
                bound[i] = limit
                for j, a in coeffs:
                    matrix[i, j] = a
            return matrix.tocsr(), bound

        a_eq, b_eq = sparse(eq)
        a_ub, b_ub = sparse(inequality)
        result = linprog(objective, A_eq=a_eq, b_eq=b_eq, A_ub=a_ub, b_ub=b_ub,
                         bounds=[(0., None)] * (3 * n) + [(None, None)] * (3 * n),
                         method='highs', options={'primal_feasibility_tolerance': 1e-10,
                                                 'dual_feasibility_tolerance': 1e-10})
        if not result.success:
            raise NumericalSolveError(result.message)
        candidate = policy.copy()
        for h in np.flatnonzero(editable):
            count = self.counts[h]
            realization = np.maximum(0., [[result.x[x(c, r)] for c in self.game.ch[h]]
                                          for r in range(3)])
            total = realization.sum(axis=1, keepdims=True)
            np.divide(realization, total, out=candidate[h, :, :count], where=total > 0.)
        return candidate

    def resolve(self, policy, root, hero, boundary, depth=None, budget=None, warm=False):
        editable = self.editable(root, hero, depth)
        nodes = self.subtrees[root]
        baseline = self.trace(policy, root, hero, boundary.reach)[1][root]
        if np.max(baseline - boundary.cap) > TOLERANCE:
            raise ValueError('incoming message lacks a feasible blueprint')
        status, visits = 'skipped', 2 * len(nodes)
        candidate = policy
        solver_failure = False
        if boundary.reach.sum() > 0. and editable.any():
            if budget is None:
                try:
                    candidate = self.exact(policy, root, hero, boundary, editable)
                except NumericalSolveError:
                    solver_failure = True
            else:
                candidate = gadget(policy, self.chart.neutral_tree, self.children,
                                   self.counts, self.owners, self.term, nodes, hero,
                                   boundary.reach, boundary.cap, editable, budget, warm)
                visits += 5 * len(nodes) * budget
            status = 'solver_failure' if solver_failure else 'accepted'
        reach, values = self.trace(candidate, root, hero, boundary.reach)
        visits += 2 * len(nodes)
        excess = float(np.max(values[root] - boundary.cap))
        changed = not np.array_equal(candidate, policy)
        if excess > TOLERANCE:
            status = 'fallback'
            candidate = policy
            reach, values = self.trace(policy, root, hero, boundary.reach)
            visits += 2 * len(nodes)
        return candidate, reach, values, dict(status=status, excess_chips=excess, visits=visits,
                                              candidate_changed=changed)

    def recursive(self, policy, hero, entry, depth, budget, warm):
        """Pass certified reaches and caps to descendants; leave the global root fixed."""
        reaches, values = self.trace(policy, 0, hero, entry.reach)
        if np.max(values[0] - entry.cap) > TOLERANCE:
            raise ValueError('initial messages lack a feasible blueprint')
        visits = 2 * self.game.N
        statistics = []

        def visit(h, reach, bound):
            nonlocal policy, visits
            if self.owners[h] >= 0:
                policy, child_reach, child_bound, info = self.resolve(
                    policy, h, hero, Boundary(reach[h], bound[h]), depth, budget, warm)
                statistics.append(dict(root=int(h), **info))
                visits += info['visits']
            else:
                child_reach, child_bound = reach, bound
            for child in self.game.ch[h]:
                visit(child, child_reach, child_bound)

        for child in self.game.ch[0]:
            visit(child, reaches, values)
        return policy, statistics, visits

@njit
def cutoff_upper_bound(policy, children, counts, terms, nodes, kinds, hero,
                       entry, leaf_coefficients):
    """Certify a prefix using precomputed leaf upper envelopes.

    Each leaf row is a linear upper bound over nonnegative absolute hero reach.
    The caller must guarantee that the represented hero suffix is still fixed.
    """
    reach = np.empty((len(policy), 3))
    reach[nodes[0]] = entry
    for i, h in enumerate(nodes):
        actor = kinds[i]
        if actor < -2:
            continue
        for a in range(counts[h]):
            child = children[h, a]
            reach[child] = reach[h]
            if actor == hero:
                reach[child] *= policy[h, :, a]
    bounds = np.empty((len(policy), 3))
    for i in range(len(nodes) - 1, -1, -1):
        h, actor = nodes[i], kinds[i]
        for rank in range(3):
            if actor == -3:
                value = np.dot(leaf_coefficients[h, rank], reach[h])
            elif actor == -1:
                value = cfv(terms[h], reach[h], 1 - hero, rank)
            elif actor == 1 - hero:
                value = bounds[children[h, 0], rank]
                for a in range(1, counts[h]):
                    value = max(value, bounds[children[h, a], rank])
            else:
                value = 0.
                for a in range(counts[h]):
                    value += bounds[children[h, a], rank]
            bounds[h, rank] = value
    return bounds[nodes[0]]
