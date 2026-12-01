"""ReBeL/SoG-style local-search reinforcement learning with depth-limited predictive DCFR+.

SPDX-License-Identifier: BSL-1.0.

Follows ReBeL's Algorithm 1 (Brown et al. 2020, Sec. 5) on our exact game charts:

* A *public belief state* (PBS) is a public observation o plus both seats' exact
  ranges; the deal posterior is the exact Bayes product chance(o) x r0 x r1 (no
  learned or approximate beliefs).
* Search solves the depth-limited subgame rooted at the PBS with temporary
  predictive DCFR+ (alternating updates, discounted regrets, predictive
  iterates, realisation-weighted averaging inside the solver). Leaves are the
  first decisions `depth` public decisions below the root, or of the next
  betting round (`depth='round'`). On every iteration the leaf PBSs induced by
  the current iterate are valued by the range-conditioned value network, which
  returns per-hand conditional values for both seats (CFR-D leaf values).
* Self-play: after a search, a random iteration t is drawn, a leaf is sampled
  along pi^t (one seat explores uniformly with probability epsilon), and the
  next search starts from the leaf PBS induced by pi^t.
* Training data: the root per-hand values of every search (value replay,
  Huber loss, ReBeL) and the search's average policy at every information set
  of the subgame (policy replay). The solver memory is discarded after each
  search.
* Two networks with separate roles: a range-conditioned value network
  V(o, r0, r1) and a range-independent global blueprint policy pi(o, type),
  whose information-set identity never depends on transient ranges. The
  blueprint seeds the first solver iterate (warm start) and is the unsearched
  policy being improved.

Exact full-game evaluation (blueprint and composed searched agent) is a
diagnostic only; it never feeds training.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch

from cfr_optimizer import SCHEDULES, discount
from pbs_value import ValueNet
from selfplay_game import Chart
from selfplay_net import SelfplayNNUE


# ----------------------------------------------------------------- subgames
class Subgame:
    """Histories below a public observation, cut at depth-limited leaves."""

    def __init__(self, chart, obs, depth):
        children, owners, info = chart.tree[:3]
        groups = chart.game.groups
        self.obs = obs
        roots = [(int(h), int(a), int(b)) for h, o, a, b in chart.histories if o == obs]
        self.roots = np.array([h for h, _, _ in roots], dtype=np.int64)
        deal = {h: (a, b) for h, _, a, b in chart.histories}
        nodes, leaves = [], []
        d0 = chart.depth[obs]
        rootset = set(self.roots.tolist())
        stack = [(h, False) for h in self.roots]
        while stack:
            h, crossed = stack.pop()
            nodes.append(h)
            if owners[h] >= 0 and h not in rootset:
                o = int(groups[info[h]][0])
                if (depth == 'round' and crossed) or (depth not in ('round', 'game') and chart.depth[o] - d0 >= depth):
                    leaves.append(h)
                    continue
            for c in children[h]:
                if c >= 0:
                    stack.append((int(c), crossed or owners[h] == -2))
        self.nodes = np.array(sorted(nodes), dtype=np.int64)
        self.leafmask = np.zeros(len(owners), dtype=np.bool_)
        self.leafmask[leaves] = True
        self.leaves = np.array(sorted(leaves), dtype=np.int64)
        decisions = self.nodes[(owners[self.nodes] >= 0) & ~self.leafmask[self.nodes]]
        self.infosets = np.unique(info[decisions])
        self.info_type = np.asarray(groups[:, 1], dtype=np.int64)
        self.leaf_obs = np.array(sorted({int(groups[info[h]][0]) for h in leaves}), dtype=np.int64)
        index = {o: k for k, o in enumerate(self.leaf_obs)}
        self.leaf_slot = np.array([index[int(groups[info[h]][0])] for h in self.leaves], dtype=np.int64)
        self.leaf_deal = np.array([deal[int(h)] for h in self.leaves], dtype=np.int64).reshape(-1, 2)
        n = len(owners)
        self.hist_type = np.zeros((2, n), dtype=np.int64)
        for h in self.roots:
            stack = [int(h)]
            a, b = deal[int(h)]
            while stack:
                x = stack.pop()
                self.hist_type[0, x], self.hist_type[1, x] = a, b
                if not self.leafmask[x]:
                    stack.extend(int(y) for y in children[x] if y >= 0)
        self.inside = np.zeros(len(groups), dtype=np.bool_)
        self.root_deal = np.array([deal[int(h)] for h in self.roots], dtype=np.int64).reshape(-1, 2)
        self.inside[self.infosets] = True


@njit
def sub_reach(p, nodes, roots, leafmask, children, owners, info):
    n = len(owners)
    reach = np.zeros((n, 2))
    for h in roots:
        reach[h, 0] = 1.
        reach[h, 1] = 1.
    for h in nodes:
        if leafmask[h]:
            continue
        actor = owners[h]
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            reach[c, 0] = reach[h, 0]
            reach[c, 1] = reach[h, 1]
            if actor >= 0:
                reach[c, actor] *= p[info[h], a]
    return reach


@njit
def sub_values(p, reach, nodes, leafmask, leafval, children, owners, info, chance, payoff, scale, seat, ninfo, width):
    """History values (seat-0 payoff, leaves from leafval) and seat's counterfactual action values."""
    n = len(owners)
    value = np.zeros(n)
    q = np.zeros((ninfo, width))
    for j in range(len(nodes) - 1, -1, -1):
        h = nodes[j]
        actor = owners[h]
        if leafmask[h]:
            value[h] = leafval[h]
            continue
        if actor == -1:
            value[h] = payoff[h]
            continue
        total = 0.
        for a in range(children.shape[1]):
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
    return value, q


@njit
def propagate_scale(nodes, roots, root_scale, children):
    scale = np.zeros(len(children))
    for k in range(len(roots)):
        scale[roots[k]] = root_scale[k]
    for h in nodes:
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            scale[c] = scale[h]
    return scale


@njit
def sub_best_response(p, reach, nodes, leafmask, leafval, scale, chance, payoff, owners, seq, parents, counts, seats,
                      inside, info_type, hist_type, seat, width, T):
    """Per-type counterfactual best-response totals of `seat` (own payoff, reach-weighted) inside the subgame.

    The opponent plays p; `seat` best-responds below the subgame root; leaves are valued by leafval (seat-0
    payoff). Contributions whose own sequence starts outside the subgame go to the history's own type.
    """
    ninfo = len(counts)
    weighted = np.zeros((ninfo, width))
    total = np.zeros(T)
    sign = 1 - 2*seat
    for h in nodes:
        if not (leafmask[h] or owners[h] == -1):
            continue
        val = sign*scale[h]*chance[h]*reach[h, 1 - seat]*(leafval[h] if leafmask[h] else payoff[h])
        i, a = seq[seat, h, 0], seq[seat, h, 1]
        if i >= 0 and inside[i]:
            weighted[i, a] += val
        else:
            total[hist_type[h]] += val
    for i in range(ninfo - 1, -1, -1):
        if seats[i] != seat or not inside[i]:
            continue
        v = -1e300
        for a in range(counts[i]):
            v = max(v, weighted[i, a])
        j, a = parents[i, 0], parents[i, 1]
        if j >= 0 and inside[j]:
            weighted[j, a] += v
        else:
            total[info_type[i]] += v
    return total


@dataclass
class SearchResult:
    average: np.ndarray        # (ninfo, A) average policy on the subgame's information sets (others zero)
    values: np.ndarray         # (2, T) root conditional values of both seats (pot units)
    mass: np.ndarray           # (2, T) root deal mass per seat and type
    sample_policy: np.ndarray  # pi^t for an iteration t drawn with probability proportional to its averaging weight
    weights: np.ndarray        # (ninfo,) own-range-weighted reach of each information set under the average
    work: int                  # history visits
    leaf_evaluations: int      # leaf PBS evaluations by the value network
    iterates: list = None      # all pi^t (only when requested, for exact evaluation of the safe test-time agent)
    iterate_weights: np.ndarray = None   # PDCFR+ averaging weight of each iterate, proportional to t^gamma


class Searcher:
    """Depth-limited predictive DCFR+ with network leaf values (temporary solver memory)."""

    def __init__(self, chart, depth, iterations, method='pdcfr+', leaf='current'):
        """leaf='current': CFR-D (leaf PBS from the current iterate); 'average': CFR-AVG (ReBeL App. I), leaf PBS
        from the running realisation-weighted average, so leaf values move smoothly."""
        self.chart, self.depth, self.iterations, self.leaf = chart, depth, iterations, leaf
        self.schedule = SCHEDULES[method]
        self.cache = {}
        children, owners, info, chance, payoff = chart.tree[:5]
        self.arrays = (children, owners, info, chance, payoff)
        self.counts, self.seats = chart.tree[-3], chart.tree[-2]
        self.ninfo, self.width = len(self.counts), chart.width
        self.legal = np.arange(self.width)[None, :] < self.counts[:, None]

    def subgame(self, obs):
        if obs not in self.cache:
            self.cache[obs] = Subgame(self.chart, obs, self.depth)
        return self.cache[obs]

    def leaf_ranges(self, sub, reach, r):
        """Per-leaf-observation ranges of both seats: root range x own reach since the root."""
        T = self.chart.types
        out = np.zeros((len(sub.leaf_obs), 2, T))
        for k, h in enumerate(sub.leaves):
            a, b = sub.leaf_deal[k]
            slot = sub.leaf_slot[k]
            out[slot, 0, a] = r[0, a]*reach[h, 0]
            out[slot, 1, b] = r[1, b]*reach[h, 1]
        total = out.sum(2, keepdims=True)
        live = (total > 0).all(1)[:, 0]
        return np.divide(out, total, out=np.full_like(out, 1./T), where=total > 0), live

    def leaf_values(self, sub, reach, r, value_fn):
        """Seat-0-payoff leaf history values for seat 0's and seat 1's traversals (game units)."""
        n = len(self.arrays[1])
        lv = np.zeros((2, n))
        if not len(sub.leaves):
            return lv, 0
        ranges, live = self.leaf_ranges(sub, reach, r)
        v = value_fn(sub.leaf_obs, ranges)*self.chart.scale          # (L, 2, T)
        for k, h in enumerate(sub.leaves):
            a, b = sub.leaf_deal[k]
            slot = sub.leaf_slot[k]
            if live[slot]:
                lv[0, h] = v[slot, 0, a]
                lv[1, h] = -v[slot, 1, b]
        return lv, len(sub.leaf_obs)

    def run(self, obs, r, value_fn, warm=None, rng=None, keep_iterates=False):
        """Search the PBS (obs, r) with r of shape (2, T); returns average policy, root values and targets."""
        children, owners, info, chance, payoff = self.arrays
        sch = self.schedule
        sub = self.subgame(obs)
        root_scale = r[0, sub.root_deal[:, 0]]*r[1, sub.root_deal[:, 1]]
        scale = propagate_scale(sub.nodes, sub.roots, root_scale, children)
        legal = self.legal
        p = legal/legal.sum(1, keepdims=True)
        if warm is not None:
            p[sub.infosets] = warm[sub.infosets]
        regret = np.zeros_like(p)
        x = np.zeros_like(p)
        mine = [sub.infosets[self.seats[sub.infosets] == s] for s in (0, 1)]
        T = self.iterations
        weights_t = np.arange(1, T + 1, dtype=float)**sch.gamma
        weights_t /= weights_t.sum()
        t_sample = int(rng.choice(T, p=weights_t)) + 1 if rng is not None else T
        sample = p.copy()
        iterates = [] if keep_iterates else None
        work, evals = 0, 0
        for t in range(1, T + 1):
            if t == t_sample:
                sample = p.copy()
            if keep_iterates:
                iterates.append(p.copy())
            fade = ((t - 1.)/t)**sch.gamma
            # regret discounting and prediction per schedule (cfr+: none; dcfr+: discount; pdcfr+: both)
            keep = 1. if sch.kind == 0 else discount(t - 1, sch.alpha, sch.damping)
            predict = discount(t, sch.alpha, sch.damping) if sch.kind == 3 else None
            for seat in (0, 1):
                reach = sub_reach(p, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
                if self.leaf == 'average' and len(sub.leaves):
                    # leaf beliefs from the average including this iterate (CFR-AVG)
                    xa = x.copy()
                    own_now = self.own_reach(sub, reach, r, seat)
                    xa[mine[seat]] = fade*x[mine[seat]] + own_now[mine[seat], None]*p[mine[seat]]
                    tot = xa[sub.infosets].sum(1, keepdims=True)
                    pa = p.copy()
                    pa[sub.infosets] = np.where(tot > 0, xa[sub.infosets]/np.maximum(tot, 1e-300), p[sub.infosets])
                    reach_leaf = sub_reach(pa, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
                else:
                    reach_leaf = reach
                lv, e = self.leaf_values(sub, reach_leaf, r, value_fn)
                evals += e
                _, q = sub_values(p, reach, sub.nodes, sub.leafmask, lv[seat], children, owners, info, chance,
                                  payoff, scale, seat, self.ninfo, self.width)
                work += 2*len(sub.nodes)
                rows = mine[seat]
                if not len(rows):
                    continue
                own = self.own_reach(sub, reach, r, seat)
                x[rows] = fade*x[rows] + (own[rows, None]*p[rows])
                base = (p[rows]*q[rows]).sum(1, keepdims=True)
                gain = (q[rows] - base)*legal[rows]
                regret[rows] = np.maximum(0., keep*regret[rows] + gain)
                nxt = (np.maximum(0., predict*regret[rows] + gain) if predict is not None else regret[rows])*legal[rows]
                mass = nxt.sum(1, keepdims=True)
                p[rows] = np.where(mass > 0, nxt/np.maximum(mass, 1e-300), legal[rows]/legal[rows].sum(1, keepdims=True))
        avg = np.zeros_like(p)
        tot = x[sub.infosets].sum(1, keepdims=True)
        fallback = p[sub.infosets]
        avg[sub.infosets] = np.where(tot > 0, x[sub.infosets]/np.maximum(tot, 1e-300), fallback)
        values, mass, weights, e = self.root_values(sub, avg, r, scale, value_fn)
        evals += e
        return SearchResult(avg, values, mass, sample, weights, work, evals, iterates, weights_t)

    def own_reach(self, sub, reach, r, seat):
        """Own-range-weighted reach of seat's information sets (realisation weights)."""
        out = np.zeros(self.ninfo)
        owners, info = self.arrays[1], self.arrays[2]
        groups = self.chart.game.groups
        for h in sub.nodes:
            if owners[h] == seat and not sub.leafmask[h]:
                i = info[h]
                out[i] = r[seat, groups[i][1]]*reach[h, seat]
        return out

    def root_values(self, sub, avg, r, scale, value_fn):
        """Per-hand root values: counterfactual best responses of each seat against the other's average.

        For hands in the support these equal the equilibrium values (up to solver error); for hands with zero
        range they are the correct deviation values, which CFR-D needs at the leaves of earlier searches.
        """
        children, owners, info, chance, payoff = self.arrays
        seq, parents = self.chart.tree[5], self.chart.tree[7]
        T = self.chart.types
        reach = sub_reach(avg, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
        lv, e = self.leaf_values(sub, reach, r, value_fn)
        values, mass = np.zeros((2, T)), np.zeros((2, T))
        for seat in (0, 1):
            # weight deals by the opponent's root range only: values are conditional on the own hand, so hands
            # with zero own range still receive their best-response (deviation) value
            opp_scale = propagate_scale(sub.nodes, sub.roots, r[1 - seat, sub.root_deal[:, 1 - seat]], children)
            values[seat] = sub_best_response(avg, reach, sub.nodes, sub.leafmask, lv[seat], opp_scale, chance,
                                             payoff, owners, seq, parents, self.counts, self.seats, sub.inside,
                                             sub.info_type, sub.hist_type[seat], seat, self.width, T)
            for k, h in enumerate(sub.roots):
                mass[seat, sub.root_deal[k, seat]] += opp_scale[h]*chance[h]
        values = np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)/self.chart.scale
        weights = self.own_reach(sub, reach, r, 0) + self.own_reach(sub, reach, r, 1)
        return values, mass, weights, e


# ------------------------------------------------------------- evaluation
def compose(searcher, value_fn, blueprint, warm=True):
    """The searched agent's full-game policy: re-solve recursively from the root PBS along its own ranges.

    Every public observation lies in exactly one subgame of this decomposition, so the composed policy is a
    well-defined behavioural strategy; unreachable regions keep the blueprint. Diagnostic only.
    """
    c = searcher.chart
    policy = blueprint.copy()
    T = c.types
    root = int(np.flatnonzero(c.depth == 0)[0])
    stack = [(root, np.full((2, T), 1./T))]
    work = 0
    while stack:
        obs, r = stack.pop()
        res = searcher.run(obs, r, value_fn, warm=blueprint if warm else None)
        sub = searcher.subgame(obs)
        policy[sub.infosets] = res.average[sub.infosets]
        work += res.work
        if len(sub.leaves):
            children, owners, info = searcher.arrays[:3]
            reach = sub_reach(res.average, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
            ranges, live = searcher.leaf_ranges(sub, reach, r)
            for slot, o in enumerate(sub.leaf_obs):
                if live[slot]:
                    stack.append((int(o), ranges[slot]))
    return policy, work


def safe_agent(searcher, value_fn, blueprint, branches=16, warm=True):
    """ReBeL's safe test-time agent (Sec. 6, Theorem 3), evaluated exactly in expectation.

    At each search the agent draws an iteration t (probability proportional to its averaging weight), plays
    pi^t in the subgame and continues from the leaf beliefs induced by pi^t. Its expected behaviour is the
    realisation-weighted mixture over t of (pi^t composed with the recursive agent below each leaf). With
    branches >= iterations the mixture is exact; otherwise `branches` iterations at equal-mass quantiles of
    the weights represent it. Leaf-free subgames contribute their average policy, which is exactly the
    mixture of their iterates. Returns the full-game behavioural policy and the history visits spent.
    """
    c = searcher.chart
    children, owners, info = searcher.arrays[:3]
    groups = c.game.groups
    T = c.types
    full = {}

    def subtree(obs):
        if obs not in full:
            full[obs] = Subgame(c, obs, 'game')
        return full[obs]

    work = [0]

    def agent(obs, r):
        sub = searcher.subgame(obs)
        res = searcher.run(obs, r, value_fn, warm=blueprint if warm else None, keep_iterates=bool(len(sub.leaves)))
        work[0] += res.work
        if not len(sub.leaves):
            out = {}
            for i in sub.infosets:
                out[int(i)] = res.average[i]
            return out
        w = res.iterate_weights
        if branches >= len(w):
            picks, mass = np.arange(len(w)), w
        else:
            edges = np.cumsum(w)
            picks = np.searchsorted(edges, (np.arange(branches) + .5)/branches)
            mass = np.full(branches, 1./branches)
        whole = subtree(obs)
        x = {}
        for k, m in zip(picks, mass):
            pt = res.iterates[k]
            pol = {int(i): pt[i] for i in sub.infosets}
            reach = sub_reach(pt, sub.nodes, sub.roots, sub.leafmask, children, owners, info)
            ranges, live = searcher.leaf_ranges(sub, reach, r)
            for slot, o in enumerate(sub.leaf_obs):
                if live[slot]:
                    pol.update(agent(int(o), ranges[slot]))
            # realisation weights within the subtree below obs (own reach x own root range)
            dense = blueprint.copy()
            for i, row in pol.items():
                dense[i] = row
            reach_full = sub_reach(dense, whole.nodes, whole.roots, whole.leafmask, children, owners, info)
            seen = set()
            for h in whole.nodes:
                if owners[h] >= 0:
                    i = int(info[h])
                    if i in pol and i not in seen:
                        seen.add(i)
                        s_ = owners[h]
                        own = r[s_, groups[i][1]]*reach_full[h, s_]
                        x[i] = x.get(i, 0.) + m*own*dense[i]
        out = {}
        for i, xi in x.items():
            tot = xi.sum()
            out[i] = xi/tot if tot > 0 else blueprint[i]
        return out

    root = int(np.flatnonzero(c.depth == 0)[0])
    pol = agent(root, np.full((2, T), 1./T))
    policy = blueprint.copy()
    for i, row in pol.items():
        policy[i] = row
    return policy, work[0]


def exact_value_fn(chart, iterations=1024):
    """Oracle leaf values: solve the remaining game below each leaf PBS exactly (test/diagnostic only)."""
    solver = Searcher(chart, 'game', iterations)

    def fn(obs_list, ranges):
        out = np.zeros((len(obs_list), 2, chart.types))
        for k, o in enumerate(obs_list):
            out[k] = solver.run(int(o), ranges[k], None).values
        return out
    return fn


# ----------------------------------------------------------------- networks
class Blueprint:
    """Range-independent global policy pi(o, type) (W64 NNUE at the zero range context, as in PR #57)."""

    def __init__(self, chart, width=64, seed=0, lr=3e-4):
        torch.manual_seed(seed)
        self.chart = chart
        self.net = SelfplayNNUE(chart, width, 'A', memory=False, init='codex')
        self.zero = torch.zeros((len(chart.seat), 2*chart.types), dtype=torch.float64)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.legal_rows = chart.legal[chart.row_obs]

    def policy(self):
        with torch.no_grad():
            out = self.net(self.zero)
            dense = self.net.probabilities(out.policy, torch.as_tensor(self.chart.legal)).numpy()
        return self.chart.rows(dense)

    def train(self, rows, targets, weights, steps, batch, gen):
        """Weighted MSE on policy scores (ReBeL: MSE over probabilities) over replayed (row, policy) examples."""
        c = self.chart
        if not len(rows):
            return 0
        y_all = torch.as_tensor(np.where(targets > 0., targets + 1e-10, -.03))
        legal = torch.as_tensor(self.legal_rows[rows])
        w = torch.as_tensor(weights/np.maximum(weights.mean(), 1e-300))
        obs = torch.as_tensor(c.row_obs[rows])
        typ = torch.as_tensor(c.row_type[rows])
        for _ in range(steps):
            idx = torch.randint(len(rows), (min(batch, len(rows)),), generator=gen)
            out = self.net(self.zero).policy                     # (O, T, A)
            pred = out[obs[idx], typ[idx]]
            err = ((pred - y_all[idx]).square()*legal[idx]).sum(1)
            loss = (w[idx]*err).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return steps


class Values:
    """Range-conditioned per-hand value network V(o, r0, r1) with exact Bayes beliefs (pbs_value.ValueNet)."""

    def __init__(self, chart, width=64, seed=0, lr=3e-4):
        self.chart = chart
        self.model = ValueNet(chart, width, seed)
        self.optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=lr)

    def __call__(self, obs_list, ranges):
        with torch.no_grad():
            v, _ = self.model(torch.as_tensor(np.asarray(obs_list)), torch.as_tensor(ranges.reshape(len(ranges), -1)))
        return v.numpy()

    def train(self, obs, ranges, values, mass, steps, batch, gen):
        if not len(obs):
            return 0
        O = torch.as_tensor(obs)
        R = torch.as_tensor(ranges.reshape(len(ranges), -1))
        Y = torch.as_tensor(values)
        M = torch.as_tensor(mass > 0)
        for _ in range(steps):
            idx = torch.randint(len(O), (min(batch, len(O)),), generator=gen)
            v, _ = self.model(O[idx], R[idx])
            loss = torch.nn.functional.huber_loss(v[M[idx]], Y[idx][M[idx]])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return steps
