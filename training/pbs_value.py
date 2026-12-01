"""DeepStack-style range-conditioned counterfactual-value labels and network.

SPDX-License-Identifier: BSL-1.0.

Stays as close as practical to DeepStack (Moravcik et al. 2017), with the
public-belief-state view of ReBeL (Brown et al. 2020) and Student of Games
(Schmid et al. 2023):

* a *situation* is a public state at the start of a betting round plus both
  players' ranges (DeepStack's turn/flop network inputs; a PBS);
* the belief over deals is not learned: it is the exact Bayes posterior of
  the chance prior and the two ranges (card removal included);
* labels are the counterfactual values of both players' hands after solving
  the subgame rooted at the situation with CFR+ (DeepStack's data generation);
* ranges are sampled with DeepStack's recursive random range generator over
  hands sorted by strength against the public board;
* the network maps (public state, r0, r1) to per-hand conditional values of
  both players, followed by DeepStack's zero-sum correction.

This lifts the earlier exclusion of training-time search for label
generation only. Exact enumeration, no sampling inside the solver.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch

from selfplay_game import Chart


# ----------------------------------------------------------------- subgames
@dataclass
class Situation:
    obs: int                 # public observation at the subgame root
    roots: np.ndarray        # root histories (one per deal)
    deals: np.ndarray        # (n, 2) types of the root histories
    nodes: np.ndarray        # all subtree histories, ascending (topological)
    infosets: np.ndarray     # information sets inside the subtree


def parents_of(children):
    par = np.full(len(children), -1, dtype=np.int64)
    for h in range(len(children)):
        for c in children[h]:
            if c >= 0:
                par[c] = h
    return par


def round_roots(chart, round_index=1):
    """Public observations whose histories directly follow a non-root chance node (Leduc round 2)."""
    children, owners, info = chart.tree[:3]
    par = parents_of(children)
    found = {}
    for h in range(len(owners)):
        if owners[h] >= 0 and par[h] > 0 and owners[par[h]] == -2:
            o = int(chart.game.groups[info[h]][0])
            found.setdefault(o, []).append(h)
    out = []
    for o in sorted(found):
        roots = np.asarray(sorted(found[o]), dtype=np.int64)
        deal = {int(h): (int(a), int(b)) for h, obs, a, b in chart.histories if obs == o}
        nodes = []
        stack = list(roots)
        while stack:
            x = stack.pop()
            nodes.append(x)
            stack.extend(int(c) for c in children[x] if c >= 0)
        nodes = np.asarray(sorted(nodes), dtype=np.int64)
        infos = np.unique(info[nodes][owners[nodes] >= 0])
        out.append(Situation(o, roots, np.asarray([deal[int(h)] for h in roots]), nodes, infos))
    return out


@njit
def _solve(nodes, roots, root_scale, children, owners, info, chance, payoff, counts, seats, iterations):
    """Alternating CFR+ (regret matching+, linear averaging) on one subtree.

    Effective chance of a history is its absolute chance times the root's
    range factor r0(a) r1(b), so in-subtree chance ratios are unchanged.
    Returns the average strategy rows for the subtree information sets.
    """
    n = len(owners)
    ninfo = len(counts)
    width = children.shape[1]
    scale = np.zeros(n)
    inside = np.zeros(n, dtype=np.bool_)
    for k in range(len(roots)):
        scale[roots[k]] = root_scale[k]
    for h in nodes:
        inside[h] = True
    for h in nodes:                       # ascending order: parents first
        for a in range(width):
            c = children[h, a]
            if c < 0:
                break
            scale[c] = scale[h]
    regret = np.zeros((ninfo, width))
    avg = np.zeros((ninfo, width))
    p = np.zeros((ninfo, width))
    for i in range(ninfo):
        p[i, :counts[i]] = 1./counts[i]
    reach = np.zeros((n, 2))
    value = np.zeros(n)
    for t in range(1, iterations + 1):
        for seat in range(2):
            for k in range(len(roots)):
                reach[roots[k], 0] = 1.
                reach[roots[k], 1] = 1.
            for h in nodes:
                actor = owners[h]
                for a in range(width):
                    c = children[h, a]
                    if c < 0:
                        break
                    reach[c, 0] = reach[h, 0]
                    reach[c, 1] = reach[h, 1]
                    if actor >= 0:
                        reach[c, actor] *= p[info[h], a]
            q = np.zeros((ninfo, width))
            for j in range(len(nodes) - 1, -1, -1):
                h = nodes[j]
                actor = owners[h]
                if actor == -1:
                    value[h] = payoff[h]
                    continue
                total = 0.
                for a in range(width):
                    c = children[h, a]
                    if c < 0:
                        break
                    if actor == -2:
                        total += chance[c]/chance[h]*value[c]
                    else:
                        total += p[info[h], a]*value[c]
                        if actor == seat:
                            q[info[h], a] += (1 - 2*seat)*scale[h]*chance[h]*reach[h, 1 - seat]*value[c]
                value[h] = total
            for i in range(ninfo):
                if seats[i] != seat:
                    continue
                m = 0.
                touched = False
                for a in range(counts[i]):
                    m += p[i, a]*q[i, a]
                    if q[i, a] != 0.:
                        touched = True
                if not touched:
                    continue
                total = 0.
                for a in range(counts[i]):
                    regret[i, a] = max(0., regret[i, a] + q[i, a] - m)
                    total += regret[i, a]
                for a in range(counts[i]):
                    p[i, a] = regret[i, a]/total if total > 0. else 1./counts[i]
            # linear averaging weighted by own reach (realisation weights)
            for h in nodes:
                if owners[h] == seat:
                    i = info[h]
                    w = t*reach[h, seat]
                    for a in range(counts[i]):
                        avg[i, a] += 0. if w == 0. else w*p[i, a]/1.
        # (avg accumulates per history; information sets pool their histories' own reach)
    return avg, scale


@njit
def _values(nodes, roots, scale, children, owners, info, chance, payoff, p, width):
    """History values (seat-0 payoff) and own reaches under profile p in the subtree."""
    n = len(owners)
    reach = np.zeros((n, 2))
    value = np.zeros(n)
    for k in range(len(roots)):
        reach[roots[k], 0] = 1.
        reach[roots[k], 1] = 1.
    for h in nodes:
        actor = owners[h]
        for a in range(width):
            c = children[h, a]
            if c < 0:
                break
            reach[c, 0] = reach[h, 0]
            reach[c, 1] = reach[h, 1]
            if actor >= 0:
                reach[c, actor] *= p[info[h], a]
    for j in range(len(nodes) - 1, -1, -1):
        h = nodes[j]
        actor = owners[h]
        if actor == -1:
            value[h] = payoff[h]
            continue
        total = 0.
        for a in range(width):
            c = children[h, a]
            if c < 0:
                break
            total += (chance[c]/chance[h] if actor == -2 else p[info[h], a])*value[c]
        value[h] = total
    return value, reach


@njit
def _best_response(nodes, scale, children, owners, info, chance, payoff, p, seq, parents, counts, seats, inside_info,
                   seat, width):
    """Per-root-history best-response value of `seat` (seat's own payoff sign), BR over the subtree only."""
    n = len(owners)
    reach_opp = np.zeros(n)
    for h in nodes:
        if scale[h] > 0. and reach_opp[h] == 0.:
            pass
    # opponent reach inside the subtree
    first = nodes[0]
    reach = np.zeros(n)
    for h in nodes:
        reach[h] = -1.
    for h in nodes:
        if reach[h] < 0.:
            reach[h] = 1.
        actor = owners[h]
        for a in range(width):
            c = children[h, a]
            if c < 0:
                break
            reach[c] = reach[h]*(p[info[h], a] if actor == 1 - seat else 1.)
    ninfo = len(counts)
    weighted = np.zeros((ninfo, width))
    direct = np.zeros(n)          # terminal contributions with no own action inside, keyed by terminal
    sign = 1 - 2*seat
    for h in nodes:
        if owners[h] != -1:
            continue
        val = sign*scale[h]*chance[h]*reach[h]*payoff[h]
        i, a = seq[seat, h, 0], seq[seat, h, 1]
        if i >= 0 and inside_info[i]:
            weighted[i, a] += val
        else:
            direct[h] = val
    top = np.zeros(ninfo)
    for i in range(ninfo - 1, -1, -1):
        if seats[i] != seat or not inside_info[i]:
            continue
        v = -1e300
        for a in range(counts[i]):
            v = max(v, weighted[i, a])
        j, a = parents[i, 0], parents[i, 1]
        if j >= 0 and inside_info[j]:
            weighted[j, a] += v
        else:
            top[i] = v
    return top, direct


class Labeller:
    """Exact CFR+ labels for one game's round-2 situations."""

    def __init__(self, chart, iterations=2000):
        self.chart = chart
        self.situations = round_roots(chart)
        self.iterations = iterations
        children, owners, info, chance, payoff, seq, reps, parents, counts, seats, width = chart.tree
        self.arrays = (children, owners, info, chance, payoff)
        self.seq, self.parents, self.counts, self.seats, self.width = seq, parents, counts, seats, width

    def solve(self, k, r0, r1):
        """Conditional per-type values of both seats (seat's own payoff, game units) and subgame exploitability."""
        c, s = self.chart, self.situations[k]
        children, owners, info, chance, payoff = self.arrays
        root_scale = r0[s.deals[:, 0]]*r1[s.deals[:, 1]]
        avg, scale = _solve(s.nodes, s.roots, root_scale, children, owners, info, chance, payoff, self.counts,
                            self.seats, self.iterations)
        p = np.zeros_like(avg)
        for i in s.infosets:
            tot = avg[i, :self.counts[i]].sum()
            p[i, :self.counts[i]] = avg[i, :self.counts[i]]/tot if tot > 0 else 1./self.counts[i]
        value, reach = _values(s.nodes, s.roots, scale, children, owners, info, chance, payoff, p, self.width)
        T = c.types
        mass = np.zeros((2, T))
        cfv = np.zeros((2, T))
        for k_, h in enumerate(s.roots):
            a, b = s.deals[k_]
            w = scale[h]*chance[h]
            # conditional on own type: weight chance x opponent range
            mass[0, a] += w
            mass[1, b] += w
            cfv[0, a] += w*value[h]
            cfv[1, b] -= w*value[h]
        inside = np.zeros(len(self.counts), dtype=np.bool_)
        inside[s.infosets] = True
        br = np.zeros(2)
        for seat in (0, 1):
            top, direct = _best_response(s.nodes, scale, children, owners, info, chance, payoff, p, self.seq,
                                         self.parents, self.counts, self.seats, inside, seat, self.width)
            br[seat] = top.sum() + direct.sum()
        total = mass[0].sum()
        gap = float(br.sum()/max(total, 1e-300))/c.scale         # relative to the situation's mass, in pot units
        cond = np.divide(cfv, mass, out=np.zeros_like(cfv), where=mass > 0)/c.scale
        return cond, mass, gap


# ------------------------------------------------------------ range sampler
def board_rank(chart, situation):
    """Leduc's board rank: the only pair that cannot be dealt (two copies per rank)."""
    pairs = np.diag(chart.chance[situation.obs])
    zero = np.flatnonzero(pairs == 0.)
    return int(zero[0]) if len(zero) == 1 else None


def strength_order(chart, situation):
    """Types sorted by showdown strength against the board, weakest first (DeepStack's hand ordering)."""
    board = board_rank(chart, situation)
    return sorted(range(chart.types), key=lambda t: (t == board, t))


def deepstack_range(order, rng):
    """DeepStack's recursive random range: split mass at a random point of the strength-sorted hands."""
    r = np.zeros(len(order))

    def split(hands, mass):
        if len(hands) == 1:
            r[hands[0]] = mass
            return
        k = rng.integers(1, len(hands))
        u = rng.random()
        split(hands[:k], mass*u)
        split(hands[k:], mass*(1 - u))

    split(list(order), 1.)
    return r


# ------------------------------------------------------------------ dataset
def generate(chart, n, seed, iterations=4000, source='deepstack', policies=None):
    """Labelled situations: (situation index, r0, r1, conditional CFVs, masses, subgame gap).

    source 'deepstack': both ranges from the recursive random generator;
    source 'policy': ranges induced at the situation by the supplied full-game policies (rows), i.e. the
    distribution a self-play learner would actually query.
    """
    lab = Labeller(chart, iterations)
    rng = np.random.default_rng(seed)
    T = chart.types
    rows = dict(k=[], r=[], cfv=[], mass=[], gap=[])
    if source == 'deepstack':
        for _ in range(n):
            for k, s in enumerate(lab.situations):
                order = strength_order(chart, s)
                r0, r1 = deepstack_range(order, rng), deepstack_range(order, rng)
                _add(rows, lab, k, r0, r1)
    else:
        for p in policies:
            reach = chart.reach(p)
            for k, s in enumerate(lab.situations):
                r = reach[s.obs]
                if r[0].sum() <= 0 or r[1].sum() <= 0:
                    continue
                _add(rows, lab, k, r[0]/r[0].sum(), r[1]/r[1].sum())
    return {key: np.asarray(v) for key, v in rows.items()}


def _add(rows, lab, k, r0, r1):
    cond, mass, gap = lab.solve(k, r0, r1)
    rows['k'].append(k)
    rows['r'].append(np.concatenate([r0, r1]))
    rows['cfv'].append(cond)
    rows['mass'].append(mass)
    rows['gap'].append(gap)


# ------------------------------------------------------------------ network
class ValueNet(torch.nn.Module):
    """The standard NNUE trunk (public tokens + both ranges) with exact Bayes beliefs and a per-hand CFV head.

    Outputs conditional values of both seats' types; DeepStack's zero-sum correction is applied with the
    exact deal weights (chance x opponent range), so the two seats' PBS values cancel exactly.
    """

    def __init__(self, chart, width=64, seed=0):
        super().__init__()
        from selfplay_net import SelfplayNNUE
        torch.manual_seed(seed)
        self.net = SelfplayNNUE(chart, width, 'D', memory=False, bayes=True)
        self.chart = chart
        self.register_buffer('chance', torch.from_numpy(chart.chance))

    def forward(self, obs, ranges):
        T = self.chart.types
        out = self.net(ranges, observations=obs)
        v = out.cfv[:, :, :, 0]                                        # (N, 2, T)
        r0, r1 = ranges[:, :T], ranges[:, T:]
        joint = self.chance[obs]*r0[:, :, None]*r1[:, None, :]
        w0, w1 = joint.sum(2), joint.sum(1)
        w = torch.stack([w0, w1], 1)
        w = w/w.sum(2, keepdim=True).clamp_min(1e-300)
        error = (w*v).sum((1, 2))                                      # seat-0 + seat-1 PBS values
        return v - .5*error[:, None, None], w


def to_tensors(chart, data, situations):
    obs = torch.as_tensor([situations[k].obs for k in data['k']])
    return obs, torch.as_tensor(data['r']), torch.as_tensor(data['cfv']), torch.as_tensor(data['mass'])


def metrics(model, chart, data, situations):
    with torch.no_grad():
        obs, r, y, mass = to_tensors(chart, data, situations)
        v, w = model(obs, r)
        ok = mass > 0
        err = (v - y).abs()
        pbs = (w*(v - y)).sum(2).abs()                                 # per-seat PBS-value error
        return dict(hand_mae=float(err[ok].mean()), hand_max=float(err[ok].max()),
                    hand_weighted=float((w*err).sum(2).mean()), pbs_mae=float(pbs.mean()), pbs_max=float(pbs.max()))
