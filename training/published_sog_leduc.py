"""Leduc GT-CFR and poker continual re-solving control. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from cfr_optimizer import SCHEDULES, discount
from generic_neural_tree import policy
from sog_value_inference import decode, frontier_queries, normalized_factors
from published_poker_tree import average_rows, prefix_backup, profile_values, reach_prefix


OPTIMIZERS = {'simultaneous-rm+': 0, 'alternating-rm+': 1, 'pdcfr+': 2}
PREDICTIVE = SCHEDULES['pdcfr+']


@njit
def follow_reach(base, roots, hands, hero, follow, mix):
    entry = base.copy()
    if hero >= 0:
        foe = 1-hero
        for k, h in enumerate(roots):
            entry[k, foe] = (1.-mix)*base[k, foe]+mix*follow[hands[h, foe], 0]
    return entry


@njit
def update_gadget(gadget, follow, roots, hands, base, chance, values, hero, cap,
                  predictive=False, retain=1., forecast=1.):
    foe = 1-hero
    scores = np.zeros(3)
    for k, h in enumerate(roots):
        scores[hands[h, foe]] += chance[h]*base[k, hero]*values[foe, h]
    if predictive:
        scores_predict = np.empty_like(gadget)
        for rank in range(len(cap)):
            diff = scores[rank]-cap[rank]
            for a in range(2):
                gain = follow[rank, 1]*diff if a == 0 else -follow[rank, 0]*diff
                gadget[rank, a] = max(0., retain*gadget[rank, a]+gain)
                scores_predict[rank, a] = max(0., forecast*gadget[rank, a]+gain)
        return policy(scores_predict, np.full(len(cap), 2))
    for rank in range(len(cap)):
        gain = scores[rank]-cap[rank]
        gadget[rank, 0] = max(0., gadget[rank, 0]+follow[rank, 1]*gain)
        gadget[rank, 1] = max(0., gadget[rank, 1]-follow[rank, 0]*gain)
    return policy(gadget, np.full(len(cap), 2))


@njit
def grow(p, prior, roots, entry, q, mass, obs, flags, counts, tree, exploration):
    children, actors, info, chance = tree[:4]
    joint = np.empty(len(roots))
    for k, h in enumerate(roots):
        joint[k] = chance[h]*entry[k, 0]*entry[k, 1]
    total = joint.sum()
    if total <= 0.:
        return 0
    z = np.random.random()*total
    j = 0
    while j+1 < len(roots) and z >= joint[j]:
        z -= joint[j]
        j += 1
    h = roots[j]
    work = 1
    while actors[h] != -1:
        actor = actors[h]
        n = 0
        while n < children.shape[1] and children[h, n] >= 0:
            n += 1
        if actor == -2:
            z = np.random.random()*chance[h]
            a = 0
            while a+1 < n and z >= chance[children[h, a]]:
                z -= chance[children[h, a]]
                a += 1
        else:
            if not flags[obs[h]]:
                flags[obs[h]] = True
                return work
            i = info[h]
            if np.random.random() < .5:
                a = 0
                best = -np.inf
                scale = exploration*np.sqrt(counts[i, :n].sum()+1.)
                for k in range(n):
                    value = q[i, k]/mass[i] if mass[i] > 0 else 0.
                    offer = value+scale*prior[i, k]/(1.+counts[i, k])
                    if offer > best:
                        a, best = k, offer
            else:
                z = np.random.random()
                a = 0
                while a+1 < n and z >= p[i, a]:
                    z -= p[i, a]
                    a += 1
            counts[i, a] += 1
        h = children[h, a]
        work += 1
    return work


@njit
def gt_solve(tree, observation, hands, representative, roots, nodes, base, flags,
             prior, uniform, leaves, root_is_gadget, hero, cap, mix, iterations,
             grow_tree, exploration, seed, public_counts, model, use_model, record, public_rows, local_rows,
             optimizer, average_exponent, regret_exponent, trace_allocation):
    np.random.seed(seed)
    children, actors, info, chance = tree[:4]
    n_actions, seats = tree[-3], tree[-2]
    p = uniform.copy()
    prior = prior.copy()
    root = observation[roots[0]]
    query_clock, query_chosen = 0, -1
    query_ranges = np.zeros((2, 3))
    regret = np.zeros_like(p)
    average = np.zeros_like(p)
    gadget = np.zeros((3, 2))
    follow = np.full((3, 2), .5)
    average_follow = np.zeros_like(follow)
    cap_sum = np.zeros(len(actors))
    avg = p.copy()
    local_counts = n_actions[local_rows]
    counts = np.zeros_like(p)
    boundary_queries = 0
    visits = 0
    scans = 0
    expansion_visits = 0
    readout_flags = flags.copy()
    total_weight = 0.
    action_updates = 0
    backup_passes = 0
    allocation = np.full(iterations if trace_allocation else 0, -1, dtype=np.int64)
    predictive = optimizer == 2
    phases = 1 if optimizer == 0 else 2
    for t in range(1, iterations+1):
        weight = float(t)**average_exponent
        total_weight += weight
        retain = discount(t-1, regret_exponent, 1.) if predictive else 1.
        forecast = discount(t, regret_exponent, 1.) if predictive else 1.
        for phase in range(phases):
            entry = follow_reach(base, roots, hands, hero if root_is_gadget else -1, follow, mix)
            if phase == 0:
                expansion_entry = entry
            reach, reached = reach_prefix(p, roots, nodes, entry, flags, observation, tree)
            evaluated, n_queries, query_clock, query_chosen, query_ranges = frontier_queries(
                p, prior, leaves, model, use_model, nodes, reached, reach, flags, tree,
                observation, hands, root, public_counts, query_clock, query_chosen, query_ranges, record, public_rows)
            boundary_queries += n_queries
            vals, q, mass = prefix_backup(p, nodes, reach, reached, flags, observation, tree, evaluated)
            backup_passes += 1
            if phase == 0:
                expansion_q, expansion_mass = q, mass
            else:
                for i in local_rows:
                    if seats[i] == 1:
                        expansion_q[i] = q[i]
                        expansion_mass[i] = mass[i]

            foe_snapshot = phases == 1 or phase == 1-hero
            if root_is_gadget and foe_snapshot:
                average_follow += weight*follow
                follow = update_gadget(gadget, follow, roots, hands, base, chance, vals, hero, cap,
                                       predictive, retain, forecast)
                action_updates += 2*len(cap)
            for h in nodes:
                if reached[h]:
                    visits += 2
                    if foe_snapshot and actors[h] >= 0:
                        cap_sum[h] += weight*chance[h]*reach[h, hero]*vals[1-hero, h]
            scans += 2*len(nodes)
            for i in local_rows:
                h = representative[i]
                if not reached[h] or not flags[observation[h]] or (phases == 2 and seats[i] != phase):
                    continue
                n = n_actions[i]
                baseline = (p[i, :n]*q[i, :n]).sum()
                average[i, :n] += weight*reach[h, seats[i]]*p[i, :n]
                action_updates += n
                if predictive:
                    gain = q[i, :n]-baseline
                    regret[i, :n] = np.maximum(0., retain*regret[i, :n]+gain)
                    scores = np.maximum(0., forecast*regret[i, :n]+gain)
                    total = scores.sum()
                    if total > 0.:
                        p[i, :n] = scores/total
                    else:
                        p[i, :n] = 1./n
                else:
                    regret[i, :n] = np.maximum(0., regret[i, :n]+q[i, :n]-baseline)
            if not predictive:
                proposed = policy(regret[local_rows], local_counts)
                for k, i in enumerate(local_rows):
                    h = representative[i]
                    if reached[h] and flags[observation[h]] and (phases == 1 or seats[i] == phase):
                        p[i] = proposed[k]
        avg[local_rows] = average_rows(average[local_rows], p[local_rows], local_counts)
        if t == iterations:
            readout_flags = flags.copy()
        if grow_tree:
            if trace_allocation:
                before = flags.copy()
            expansion_visits += grow(avg, prior, roots, expansion_entry, expansion_q,
                                     expansion_mass, observation, flags, counts, tree, exploration)
            if trace_allocation:
                for o in range(len(flags)):
                    if flags[o] and not before[o]:
                        allocation[t-1] = o
    if root_is_gadget:
        follow = average_rows(average_follow, follow, np.full(3, 2))
    entry = follow_reach(base, roots, hands, hero if root_is_gadget else -1, follow, mix)
    reach, reached = reach_prefix(avg, roots, nodes, entry, readout_flags, observation, tree)
    final_leaves, readout_queries, _, _, _ = frontier_queries(
        avg, prior, leaves, model, use_model, nodes, reached, reach, readout_flags, tree,
        observation, hands, root, public_counts, 0, -1, query_ranges, False, public_rows)
    final, _, _ = prefix_backup(avg, nodes, reach, reached, readout_flags, observation, tree, final_leaves)
    return (avg, final, reach, reached, visits+2*reached.sum(), scans+2*len(nodes),
            expansion_visits, boundary_queries+readout_queries, query_chosen, query_ranges,
            cap_sum/total_weight, action_updates, backup_passes, allocation)


@dataclass
class Work:
    visits: int = 0
    scanned: int = 0
    expansion: int = 0
    queries: int = 0
    resolves: int = 0
    unreachable: int = 0
    action_updates: int = 0
    backup_passes: int = 0

    def add(self, output):
        self.visits += output[4]
        self.scanned += output[5]
        self.expansion += output[6]
        self.queries += output[7]
        self.resolves += 1
        self.action_updates += output[11]
        self.backup_passes += output[12]


class StudentOfGames:
    """Published search/evaluation skeleton with a replaceable fixed leaf proxy."""

    def __init__(self, chart, prior, *, mix=.5, exploration=1.25, model=None, caps='iterate',
                 optimizer='simultaneous-rm+'):
        self.chart = chart
        self.prior = prior
        self.leaves = profile_values(prior, chart.game.data) if model is None else np.zeros((2, len(chart.types)))
        self.use_model = model is not None
        self.model = model if model is not None else tuple(np.empty((0, 0)) for _ in range(6))
        if model is None:
            self.model = (*self.model[:3], np.empty(0), self.model[4], np.empty(0))
        self.public_counts = chart.game.counts[chart.nodes[:, 0]]
        self.caps = caps
        self.mix = mix
        self.exploration = exploration
        self.optimizer = OPTIMIZERS[optimizer]
        self.average_exponent = PREDICTIVE.gamma if self.optimizer == 2 else 1

    def solve(self, observation, base, cap, hero, simulations, seed, *, growing=True, record=False, trace_allocation=False):
        c = self.chart
        public = np.zeros(len(c.nodes), dtype=bool)
        public[observation] = True
        if not growing:
            public[np.unique(c.layout.observation[c.descendants[observation]])[1:]] = True
        return gt_solve(c.game.data, c.layout.observation, c.types, c.layout.representative,
                        c.roots[observation], c.descendants[observation], base, public, self.prior,
                        c.uniform, self.leaves, cap is not None, hero,
                        np.zeros(3) if cap is None else cap, self.mix, simulations, growing,
                        self.exploration, seed, self.public_counts, self.model, self.use_model, record, c.nodes, c.local_rows[observation],
                        self.optimizer, self.average_exponent, PREDICTIVE.alpha, trace_allocation)

    def handoff(self, out, child, hero):
        chart, foe = self.chart, 1-hero
        roots = chart.roots[child]
        _, v, reach, seen = out[:4]
        if not seen[roots].all():
            raise ValueError('initial search tree must include the next public observation')
        terms = out[10][roots]
        if self.caps == 'profile':
            terms = chart.chance[roots]*reach[roots, hero]*v[foe, roots]
        cap = np.bincount(chart.types[roots, foe], weights=terms, minlength=3)
        return reach[roots], cap

    def direct(self):
        c = self.chart
        result = self.prior.copy()
        work = Work()
        if not self.use_model:
            return result, work
        pending = {c.first: np.ones((len(c.roots[c.first]), 2))}
        for o in c.breadth_first:
            entry = pending.pop(o)
            roots = c.roots[o]
            factors = np.zeros((2, 3))
            for s in (0, 1):
                factors[s, c.types[roots, s]] = entry[:, s]
            _, prior = decode(self.model, o, normalized_factors(factors), self.public_counts[o])
            result[c.nodes[o]] = prior
            work.queries += 1
            flags = np.zeros(len(c.nodes), dtype=bool)
            flags[o] = True
            reach, seen = reach_prefix(result, roots, c.descendants[o], entry, flags,
                                       c.layout.observation, c.game.data)
            work.visits += int(seen.sum())
            work.scanned += len(c.descendants[o])
            for child in c.following[o]:
                pending[child] = reach[c.roots[child]]
        return result, work

    def evaluate(self, simulations, seed):
        if simulations == 0:
            return self.direct()
        c = self.chart
        work = Work()
        result = self.prior.copy()
        for hero in (0, 1):
            rng = np.random.default_rng(np.random.SeedSequence((seed, hero)))
            pending = {c.first: (np.ones((len(c.roots[c.first]), 2)), None)}
            for o in c.breadth_first:
                if o not in pending:
                    continue
                base, cap = pending.pop(o)
                if np.all(base[:, hero] == 0.):
                    work.unreachable += 1
                    continue
                out = self.solve(o, base, cap, hero, simulations, int(rng.integers(2**30)))
                work.add(out)
                if c.public_seats[o] == hero:
                    result[c.nodes[o]] = out[0][c.nodes[o]]
                for child in c.following[o]:
                    pending[child] = self.handoff(out, child, hero)
        return result, work
