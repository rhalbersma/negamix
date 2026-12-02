"""ReBeL CFR-D iteration sampling and CFR-AVG controls. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from generic_neural_tree import forward, realization
from published_poker_tree import average_rows, prefix_backup, reach_prefix
from recursive_depth import PokerAdapter
from recursive_leaf_oracle import ContinuationLP


@njit
def improve(p, cumulative, average, q, reach, reached, flags, obs, reps, counts, seats,
            seat, t, variant):
    for i, h in enumerate(reps):
        if seats[i] != seat or not reached[h] or not flags[obs[h]]:
            continue
        n = counts[i]
        gains = q[i, :n]-(p[i, :n]*q[i, :n]).sum()
        if variant == 2:
            fade = ((t-1.)**2.3)/(1.+(t-1.)**2.3)
            predict = (t**2.3)/(1.+t**2.3)
            average[i, :n] *= ((t-1.)/t)**5
            average[i, :n] += reach[h, seat]*p[i, :n]
            cumulative[i, :n] = np.maximum(0., fade*cumulative[i, :n]+gains)
            scores = np.maximum(0., predict*cumulative[i, :n]+gains)
        else:
            weight = 1. if variant == 0 else t
            average[i, :n] += weight*reach[h, seat]*p[i, :n]
            cumulative[i, :n] += weight*gains
            scores = np.maximum(1e-80, cumulative[i, :n])
        total = scores.sum()
        if total > 0.:
            p[i, :n] = scores/total
        else:
            p[i, :n] = 1./n


@njit
def inner_full(tree, obs, roots, all_nodes, entry, reps, uniform, iterations, variant):
    counts, seats = tree[-3], tree[-2]
    flags = np.ones(len(uniform)+1, dtype=np.bool_)
    p = uniform.copy()
    regret = np.zeros_like(p)
    average = np.zeros_like(p)
    leaves = np.zeros((2, len(obs)))
    for t in range(1, iterations+1):
        for seat in (0, 1):
            reach, reached = reach_prefix(p, roots, all_nodes, entry, flags, obs, tree)
            _, q, _ = prefix_backup(p, all_nodes, reach, reached, flags, obs, tree, leaves)
            improve(p, regret, average, q, reach, reached, flags, obs, reps, counts, seats,
                    seat, t, variant)
    return average_rows(average, p, counts)


@dataclass
class Work:
    history_visits: int = 0
    lp_calls: int = 0
    public_queries: int = 0
    zero_joint: int = 0
    child_solves: int = 0


class ReBeL:
    def __init__(self, chart, *, smoothing=1e-80, leaf='current', optimizer='linear'):
        self.chart = chart
        self.smoothing = smoothing
        self.leaf = leaf
        self.variant = {'vanilla': 0, 'linear': 1, 'predictive': 2}[optimizer]
        self.work = Work()
        self.graph = PokerAdapter('leduc')
        self.models = {}
        self.cache = {}
        self.boundaries = [o for o in chart.breadth_first if chart.second_round[o]
                           and not chart.second_round[chart.parent[o]]]
        for o in self.boundaries:
            roots = self.graph.game.forest(o).roots
            np.testing.assert_array_equal([r.state.cards for r in roots], chart.types[chart.roots[o]])
            np.testing.assert_array_equal([r.chance for r in roots], chart.chance[chart.roots[o]])
            self.models[o] = ContinuationLP(self.graph, roots)

    def inputs(self, o, reach):
        c = self.chart
        roots = c.roots[o]
        entry = reach[roots].copy()
        factors = np.zeros((2, 3))
        for seat in (0, 1):
            factors[seat, c.types[roots, seat]] = entry[:, seat]
        if not np.any(c.chance[roots]*entry[:, 0]*entry[:, 1]):
            self.work.zero_joint += 1
        factors += self.smoothing
        total = factors.sum(axis=1, keepdims=True)
        ranges = np.divide(factors, total, out=np.zeros_like(factors), where=total > 0.)
        for seat in (0, 1):
            entry[:, seat] = ranges[seat, c.types[roots, seat]]
        return entry

    def messages(self, reach, seat):
        c = self.chart
        output = np.zeros((2, len(c.types)))
        for o, model in self.models.items():
            entry = self.inputs(o, reach)
            self.work.public_queries += 1
            prev = self.cache.get(o)
            if prev is None or not np.array_equal(prev[0], entry):
                result = model.solve(entry)
                self.work.lp_calls += result.lp_calls
                self.cache[o] = entry, result
            else:
                result = prev[1]
            scores, mass = result.deviation[seat], result.mass[seat]
            value = np.divide(scores, mass, out=np.zeros_like(scores), where=mass > 0.)
            output[seat, c.roots[o]] = value[model.entry[:, seat]]
        return output

    def search(self, rounds):
        c = self.chart
        tree = c.game.data
        obs, reps = c.layout.observation, c.layout.representative
        flags = ~c.second_round
        roots = c.roots[c.first]
        nodes = c.descendants[c.first]
        entry = np.ones((len(roots), 2))
        p = c.uniform.copy()
        qsum = np.zeros_like(p)
        average = np.zeros_like(p)
        root_targets = np.zeros((2, 3))
        iterates = []
        active = flags[c.game.groups[:, 0]]
        for t in range(1, rounds+1):
            # One public seed samples the complete profile before its next
            # update. Each continuation is conditional on that same profile.
            at_sample = average_rows(average, p, c.game.counts) if self.leaf == 'average' else p
            iterates.append((p.copy(), at_sample.copy()))
            for seat in (0, 1):
                reach, reached = reach_prefix(p, roots, nodes, entry, flags, obs, tree)
                belief_p = average_rows(average, p, c.game.counts) if self.leaf == 'average' else p
                belief, _ = reach_prefix(belief_p, roots, nodes, entry, flags, obs, tree)
                leaves = self.messages(belief, seat)
                values, q, _ = prefix_backup(p, nodes, reach, reached, flags, obs, tree, leaves)
                pool = np.bincount(c.types[roots, seat], weights=c.chance[roots]*values[seat, roots],
                                   minlength=3)
                weight = 1 if self.variant == 0 else t
                root_targets[seat] += weight*pool
                self.work.history_visits += int(2*reached.sum())
                improve(p, qsum, average, q, reach, reached, flags, obs, reps,
                        c.game.counts, c.game.seats, seat, t, self.variant)
        p_average = average_rows(average, p, c.game.counts)
        total_weight = rounds if self.variant == 0 else rounds*(rounds+1)/2.
        return active, p_average, iterates, root_targets/total_weight

    def continue_profile(self, prefix, beliefs, rounds):
        c = self.chart
        strategy = prefix.copy()
        flags = ~c.second_round
        roots = c.roots[c.first]
        reach, _ = reach_prefix(beliefs, roots, c.descendants[c.first],
                                np.ones((len(roots), 2)), flags, c.layout.observation, c.game.data)
        for o in self.boundaries:
            entry = self.inputs(o, reach)
            descendant = inner_full(c.game.data, c.layout.observation, c.roots[o], c.descendants[o],
                                    entry, c.layout.representative, c.uniform, rounds, self.variant)
            h = c.descendants[o]
            rows = np.unique(c.game.data[2][h[c.game.data[1][h] >= 0]])
            strategy[rows] = descendant[rows]
            self.work.child_solves += 1
            self.work.history_visits += len(h)*rounds*4
        return strategy

    def evaluate(self, rounds):
        c = self.chart
        _, avg, iterates, target = self.search(rounds)
        stitched = self.continue_profile(avg, avg, rounds)
        plan = np.zeros_like(avg)
        branch = []
        for t, (prefix, beliefs) in enumerate(iterates, 1):
            complete = self.continue_profile(prefix, beliefs, rounds)
            w = 1 if self.variant == 0 else t
            plan += w*realization(complete, forward(complete, c.game.data), c.game.data)
            branch.append(c.score(complete))
        sampled = average_rows(plan, avg, c.game.counts)
        return sampled, stitched, target, np.asarray(branch), self.work
