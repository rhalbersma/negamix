# SPDX-License-Identifier: BSL-1.0
"""PVB RL reboot: depth-limited local PDCFR+ search on the public tree (docs/pvb-rl-reboot.md).

One search = one balanced, depth-limited expansion of every history of a root public state, followed by k
iterations of the EXISTING PDCFR+ kernel and one complete consistent backup under the chosen strategy.

* Game tables: `belief_bootstrap_game.Benchmark` (public states, chance compatibility, legality, features) and its
  compiled history tree (`generic_neural_tree`). No new game encoding.
* Solver: the validated PDCFR+ seat update. Primary: the C++ retained kernel `negamix_cpp.retained.apply_seat`
  (S10d'.1, Brown-style negative-regret retention, nu = 1), which stores signed regret R~ and plays only from
  [R~]+. Control: the numba clipped kernel `cfr_optimizer.apply_seat` (kind 3). Theorem 1 of S10d'.1 says the two
  produce bitwise-identical play; `test_pvb_rl.py` checks it inside this search, every iteration.
* Frontier: a decision history whose public depth is >= root depth + d is a frontier history. Its value for seat
  s is the frozen evaluator's conditional continuation value u_s(own type) at the frontier public belief state,
  whose range factors are the exact reaches of the current search strategy (recomputed every seat update).
  Terminals are exact. Chance is exact and does not count as depth.
* Values are in tree payoff units inside the search; evaluators speak in units of 1/scale (Benchmark.scale).

Depth convention: `depth=None` means unlimited (the whole remaining game; reported as model-based, never as
neural bootstrapping). Public depth is Benchmark.depth (player actions since the root); simultaneous matrix
games have one public step, so every matrix search is full-depth.
"""

from dataclasses import dataclass, field

import numpy as np

from belief_bootstrap_game import Benchmark
from cfr_optimizer import SCHEDULES, apply_seat
from generic_neural_tree import policy as normalize_rows

try:
    from cpp_backend import load as _load_native
    NATIVE = _load_native()
except ImportError:              # the numba control is bitwise identical in play (S10d'.1 Theorem 1)
    NATIVE = None


class PublicGame:
    """Thin view of an existing Benchmark: history types, root histories per public state, infoset lookup."""

    def __init__(self, name):
        self.name = name
        self.bench = b = Benchmark(name)
        self.tree = b.tree
        (self.children, self.owners, self.info, self.chance, self.payoff,
         _, self.reps, _, counts, seats, self.width) = b.tree
        self.counts = np.ascontiguousarray(counts, dtype=np.int64)
        self.seats = np.ascontiguousarray(seats, dtype=np.int64)
        self.N, self.T, self.A = len(b.seat), b.channels, b.width
        self.scale = float(b.scale)
        self.matrix = b.matrix
        self.groups = b.game.groups                       # infoset -> (public obs, private rank)
        self.info_of = {(int(o), int(k)): i for i, (o, k) in enumerate(self.groups)}
        self.depth = b.depth
        self.obs_seat = b.seat
        self.levels = b.levels
        H = len(self.owners)
        self.types = np.full((H, 2), -1, dtype=np.int64)
        self.hobs = np.full(H, -1, dtype=np.int64)
        for h in range(H):
            if self.owners[h] >= 0:
                self.hobs[h] = self.groups[self.info[h], 0]
        if self.matrix:
            starts = [(0, (0, 0))]
        else:
            deals = [(i, j) for i in range(self.T) for j in range(self.T)
                     if not name.startswith('kuhn') or i != j]
            kids = self.children[0][self.children[0] >= 0]
            starts = list(zip((int(c) for c in kids), deals, strict=True))
        # public round of each history: number of public chance events (board cards) since the deal
        self.hround = np.zeros(H, dtype=np.int64)
        stack = [(h, cards, 0) for h, cards in starts]
        while stack:
            h, cards, rnd = stack.pop()
            self.types[h] = cards
            self.hround[h] = rnd
            for c in self.children[h]:
                if c < 0:
                    break
                stack.append((int(c), cards, rnd + int(self.owners[h] == -2)))
        self.obs_round = np.zeros(self.N, dtype=np.int64)
        for h in range(H):
            if self.hobs[h] >= 0:
                self.obs_round[self.hobs[h]] = self.hround[h]
        self.roots = {o: [] for o in range(self.N)}
        for h, o, a, bb in b.histories:
            self.roots[int(o)].append((int(h), int(a), int(bb)))
        self.type_mask = np.stack((b.chance.sum(2) > 0, b.chance.sum(1) > 0), axis=1)

    def is_frontier(self, root_obs, obs, depth):
        """Game-provided horizon interface. depth: int (public ply count), None (whole remaining game) or
        'round' (strategically complete horizon: the public subgame ends at the next public chance event, i.e.
        a betting-round boundary in poker, as in ReBeL; both players decide inside it). Other games override."""
        if depth is None:
            return False
        if depth == 'round':
            return self.obs_round[obs] > self.obs_round[root_obs]
        return self.depth[obs] >= self.depth[root_obs] + depth

    def uniform(self):
        return normalize_rows(np.zeros((len(self.counts), self.width)), self.counts)


@dataclass
class SearchResult:
    root_obs: int
    sigma: dict                  # global infoset -> chosen strategy row (the played/target strategy)
    average: dict                # global infoset -> PDCFR+ realization-average row (diagnostic)
    records: list                # training records (root step and internal), see `_records`
    stats: dict = field(default_factory=dict)


class Search:
    """One depth-limited local search. The evaluator is called as evaluator(obs[n], ranges[n,2,T]) ->
    (values[n,2,T] in 1/scale units, policy[n,2,T,A]) and must be frozen for the duration of the search."""

    def __init__(self, game, root_obs, depth):
        self.g = g = game
        self.root_obs = root_obs
        self.d0 = int(g.depth[root_obs])
        hist, kind, parent, nobs = [], [], [], []
        stack = [(h, -1) for h, _, _ in reversed(g.roots[root_obs])]
        while stack:
            h, par = stack.pop()
            n = len(hist)
            hist.append(h)
            parent.append(par)
            owner = g.owners[h]
            if owner == -1:
                kind.append(2)
            elif owner == -2:
                kind.append(3)
            elif g.is_frontier(root_obs, g.hobs[h], depth):
                kind.append(1)
            else:
                kind.append(0)
            nobs.append(g.hobs[h])
            if kind[-1] in (0, 3):
                kids = [int(c) for c in g.children[h] if c >= 0]
                stack.extend((c, n) for c in reversed(kids))
        self.hist = np.asarray(hist)
        self.kind = np.asarray(kind)
        self.parent = np.asarray(parent)
        self.nobs = np.asarray(nobs)
        M = len(hist)
        self.children = [[] for _ in range(M)]
        for n in range(1, M):
            if self.parent[n] >= 0:
                self.children[self.parent[n]].append(n)
        self.ntypes = g.types[self.hist]
        # local infosets of interior decisions, in order of first appearance; same keys as the compiled tree
        self.local = {}
        reps, glob = [], []
        self.linfo = np.full(M, -1, dtype=np.int64)
        for n in range(M):
            if self.kind[n] == 0:
                gi = int(g.info[self.hist[n]])
                if gi not in self.local:
                    self.local[gi] = len(glob)
                    glob.append(gi)
                    reps.append(n)
                self.linfo[n] = self.local[gi]
        self.glob = np.asarray(glob, dtype=np.int64)
        self.reps = np.asarray(reps, dtype=np.int64)
        self.counts = np.ascontiguousarray(g.counts[self.glob], dtype=np.int64)
        self.seats = np.ascontiguousarray(g.seats[self.glob], dtype=np.int64)
        fobs = sorted({int(o) for o in self.nobs[self.kind == 1]})
        self.fobs = np.asarray(fobs, dtype=np.int64)
        self.findex = {o: i for i, o in enumerate(fobs)}
        self.frontier_nodes = np.flatnonzero(self.kind == 1)
        self.terminal_nodes = np.flatnonzero(self.kind == 2)
        self.roots = np.flatnonzero(self.parent < 0)
        self.wchance = g.chance[self.hist]                  # absolute chance mass of each history
        self.order = np.arange(M)                           # preorder: parents precede children
        self.full_depth = len(self.frontier_nodes) == 0

    # ----- exact belief and reach propagation -----
    def forward(self, p, ranges):
        M = len(self.hist)
        reach = np.empty((M, 2))
        for n in self.order:
            par = self.parent[n]
            if par < 0:
                t0, t1 = self.ntypes[n]
                reach[n] = ranges[0, t0], ranges[1, t1]
            else:
                reach[n] = reach[par]
                if self.kind[par] == 0:
                    actor = self.g.owners[self.hist[par]]
                    a = self.children[par].index(n)
                    reach[n, actor] *= p[self.linfo[par], a]
        return reach

    def frontier_ranges(self, reach):
        r = np.zeros((len(self.fobs), 2, self.g.T))
        for n in self.frontier_nodes:
            f = self.findex[int(self.nobs[n])]
            t = self.ntypes[n]
            r[f, 0, t[0]] = reach[n, 0]          # perfect recall: equal for every history of this (obs, type)
            r[f, 1, t[1]] = reach[n, 1]
        return r

    def evaluate_frontier(self, evaluator, reach):
        if not len(self.fobs):
            return None
        values, _ = evaluator(self.fobs, self.frontier_ranges(reach))
        self.stats['frontier_calls'] += 1
        self.stats['frontier_rows'] += len(self.fobs)
        self.stats['frontier_history_evals'] += len(self.frontier_nodes)
        return values * self.g.scale

    # ----- backup (own perspective of `seat`) -----
    def backup(self, seat, p, reach, U, q=None):
        g = self.g
        v = np.zeros(len(self.hist))
        sign = 1. - 2. * seat
        for n in self.order[::-1]:
            k = self.kind[n]
            h = self.hist[n]
            if k == 2:
                v[n] = sign * g.payoff[h]
            elif k == 1:
                v[n] = U[self.findex[int(self.nobs[n])], seat, self.ntypes[n, seat]]
            elif k == 3:
                v[n] = sum(g.chance[self.hist[c]] / g.chance[h] * v[c] for c in self.children[n])
            else:
                i = self.linfo[n]
                actor = g.owners[h]
                total = 0.
                for a, c in enumerate(self.children[n]):
                    total += p[i, a] * v[c]
                    if q is not None and actor == seat:
                        q[i, a] += self.wchance[n] * reach[n, 1 - seat] * v[c]
                v[n] = total
        return v

    # ----- the search -----
    def run(self, evaluator, ranges, iterations, warm=True, target='last', kernel='native', check=False,
            regret_scale=0., clock0=0, store=None, play='chosen', value_target='backup', rng=None):
        """play: 'chosen' (play sigma) or 'sampled' (ReBeL Algorithm 1 adapted to PDCFR+: draw T with
        Pr(T=t) = w_t / sum w, w_t = t^gamma the PDCFR+ averaging weight (gamma = 5, the t^5 fade), and play the
        complete iterate profile pi^T, whose rows are exactly those accumulated into the average at t).
        value_target: 'backup' (values of one consistent backup under sigma) or 'iteravg' (per-iteration values of
        each pi^t under its own frontier evaluation, averaged with the same w_t, ReBeL's V target), 'br0' (backup
        under sigma, best-response CFV for zero-range own types) or 'brall' (best-response CFV for every own type);
        see docs/lp3-consistent-gpi.md, "V-head target contract"."""
        """warm: first iterate = evaluator prior (else uniform).
        regret_scale c > 0 (with clock0 >= 1): policy-warm regret seed R~ = c * m_I * prior, m_I the infoset's
        counterfactual mass under the prior; the clock then runs t = clock0+1 ... so d_{clock0} > 0 keeps it.
        store (persistent-state reference, diagnostic only): dict global infoset -> (p, R~, avg, innov) rows and
        '__clock__' -> {root_obs: t}; loaded before and written back after the search."""
        g = self.g
        self.stats = dict(expanded_nodes=len(self.hist), frontier_nodes=len(self.frontier_nodes),
                          terminal_nodes=len(self.terminal_nodes), frontier_calls=0, frontier_rows=0,
                          frontier_history_evals=0, prior_calls=0, iterations=iterations,
                          full_depth=bool(self.full_depth), interior_infosets=len(self.glob))
        nI = len(self.glob)
        width = g.width
        p = normalize_rows(np.zeros((nI, width)), self.counts)
        if warm:
            p = self.prior(evaluator, ranges, p)
        prior = p.copy()
        # Strategic state of this search only: fresh regrets (R~ = 0), zero average, zero innovation, clock 1.
        # PDCFR+'s discount at t = 1 is d_0 = 0, so any regret seed would be erased: the warm start is exactly
        # the first iterate p_1 = NNUE prior, not a regret state.
        state = (np.ascontiguousarray(p), np.zeros((nI, width)), np.zeros((nI, width)), np.zeros((nI, width)))
        if regret_scale > 0.:
            if clock0 < 1:
                raise ValueError('a regret seed needs clock0 >= 1 (d_0 = 0 would erase it)')
            reach = self.forward(p, ranges)
            mass = np.zeros(nI)
            for n in np.flatnonzero(self.kind == 0):
                i = self.linfo[n]
                mass[i] += self.wchance[n] * reach[n, 1 - self.seats[i]]
            state[1][:] = regret_scale * mass[:, None] * p
        if store is not None:
            clocks = store.setdefault('__clock__', {})
            clock0 = clocks.get(self.root_obs, 0)
            for i, gi in enumerate(self.glob):
                if int(gi) in store:
                    for x, row in zip(state, store[int(gi)]):
                        x[i] = row
        self.stats['clock0'] = clock0
        control = tuple(x.copy() for x in state) if check else None
        s = SCHEDULES['pdcfr+']
        use_native = kernel == 'native' and NATIVE is not None
        self.stats['kernel'] = 'cpp-retained' if use_native else 'numba-clipped'
        self.check_log = []
        self.target = target
        snaps, weights = [], []
        for t in range(clock0 + 1, clock0 + iterations + 1):
            snap = np.zeros((nI, width))
            for seat in (0, 1):
                snap[self.seats == seat] = state[0][self.seats == seat]
                reach = self.forward(state[0], ranges)
                U = self.evaluate_frontier(evaluator, reach)
                q = np.zeros((nI, width))
                self.backup(seat, state[0], reach, U, q)
                weighted = np.ascontiguousarray(state[0] * reach[self.reps, self.seats][:, None])
                if check:
                    apply_seat(*control, q, weighted, self.counts, self.seats, seat,
                               s.kind, s.alpha, s.beta, s.gamma, s.damping, t, t)
                if use_native:
                    NATIVE.retained.apply_seat(*state, q, weighted, self.counts, self.seats, seat, 'pdcfr+',
                                               t, t, 1.)
                else:
                    apply_seat(*state, q, weighted, self.counts, self.seats, seat,
                               s.kind, s.alpha, s.beta, s.gamma, s.damping, t, t)
                if check:
                    clipped = np.where(state[1] > 0., state[1], 0.)
                    self.check_log.append(dict(
                        t=t, seat=seat, policy=bool(np.array_equal(state[0], control[0])),
                        regret=bool(np.array_equal(clipped, control[1])),
                        average=bool(np.array_equal(state[2], control[2])),
                        innovation=bool(np.array_equal(state[3], control[3])),
                        negative=int(np.sum(state[1] < 0.))))
            snaps.append(snap)
            weights.append(float(t) ** s.gamma)
        self.state = state
        self.snaps, self.weights = snaps, weights     # per-iteration profiles pi^t and w_t (audit read-only)
        if store is not None:
            store['__clock__'][self.root_obs] = clock0 + iterations
            for i, gi in enumerate(self.glob):
                store[int(gi)] = tuple(x[i].copy() for x in state)
        avg = normalize_rows(state[2], self.counts)
        last = state[0].copy()
        chosen = last if target == 'last' else avg
        result = SearchResult(self.root_obs, {int(gi): chosen[i] for i, gi in enumerate(self.glob)},
                              {int(gi): avg[i] for i, gi in enumerate(self.glob)}, [], self.stats)
        result.prior = {int(gi): prior[i] for i, gi in enumerate(self.glob)}
        result.records = self._records(evaluator, ranges, chosen, br=value_target in ('br0', 'brall'))
        result.play = result.sigma
        self.stats['sampled_T'] = -1
        if play == 'sampled' and snaps:
            w = np.asarray(weights) / sum(weights)
            T = int((rng or np.random.default_rng()).choice(len(snaps), p=w))
            result.play = {int(gi): snaps[T][i] for i, gi in enumerate(self.glob)}
            self.stats['sampled_T'] = T + 1
        if value_target in ('br0', 'brall'):
            # V-head target contract (docs/lp3-consistent-gpi.md): CFVs of the search's chosen (average) profile for
            # own types with positive range; for own types with zero range ('br0') or for every type ('brall'), the
            # best-response value against the opponent's chosen profile inside this search, frontier values held at
            # the chosen profile's beliefs. Search-generated only: no oracle, no terminal return.
            n_zero = 0
            for rec in result.records:
                zero = rec['ranges'] <= 0.
                use = np.ones_like(zero) if value_target == 'brall' else zero
                rec['values'] = np.where(use, rec['values_br'], rec['values'])
                n_zero += int((zero & rec['vmask']).sum())
                rec['provenance']['value'] = ('best-response CFV vs the opponent average-profile rows (all types)'
                                              if value_target == 'brall' else
                                              'average-profile CFV; best-response CFV for zero-range own types')
            self.stats['zero_range_value_targets'] = n_zero
        if value_target == 'iteravg' and snaps:
            w = np.asarray(weights) / sum(weights)
            acc = {}
            for wt, snap in zip(w, snaps):
                for rec in self._records(evaluator, ranges, snap):
                    a = acc.setdefault(rec['obs'], [np.zeros((2, g.T)), np.zeros((2, g.T), dtype=bool)])
                    a[0] += wt * rec['values']
                    a[1] |= rec['vmask']
            for rec in result.records:
                rec['values'], rec['vmask'] = acc[rec['obs']][0], acc[rec['obs']][1] & rec['vmask']
                rec['provenance']['value'] = 'w_t-averaged per-iteration values (iteravg)'
        self.stats['prior_equals_played'] = bool(np.array_equal(prior, chosen))
        return result

    def prior(self, evaluator, ranges, p):
        """Policy warm start: the evaluator's policy head at each interior public state, under exact ranges
        propagated level by level from the prior itself (as zero-ply deployment does)."""
        idepth = self.g.depth[self.nobs]
        levels = sorted({int(x) for x in idepth[self.kind == 0]})
        for lev in levels:
            reach = self.forward(p, ranges)
            nodes = np.flatnonzero((self.kind == 0) & (idepth == lev))
            obs = sorted({int(o) for o in self.nobs[nodes]})
            r = self._obs_ranges(obs, reach)
            _, pol = evaluator(np.asarray(obs), r)
            self.stats['prior_calls'] += 1
            for j, o in enumerate(obs):
                seat = int(self.g.obs_seat[o])
                for k in range(self.g.T):
                    gi = self.g.info_of.get((o, k))
                    if gi is not None and gi in self.local:
                        i = self.local[gi]
                        p[i, :self.counts[i]] = pol[j, seat, k, :self.counts[i]]
                        p[i] /= p[i].sum()
        return p

    def _obs_ranges(self, obs, reach):
        idx = {o: j for j, o in enumerate(obs)}
        r = np.zeros((len(obs), 2, self.g.T))
        for n in range(len(self.hist)):
            o = int(self.nobs[n])
            if self.kind[n] in (0, 1) and o in idx:
                t = self.ntypes[n]
                r[idx[o], 0, t[0]] = reach[n, 0]
                r[idx[o], 1, t[1]] = reach[n, 1]
        return r

    def best_response_backup(self, seat, sigma, reach, U):
        """Per-history values for `seat` when `seat` best-responds inside the search to the opponent's rows of
        `sigma` (reach = sigma's reach, U = frontier values at sigma's beliefs, both held fixed). The best response
        is built infoset by infoset from the deepest public level up, maximizing the counterfactual action value
        (ties: lowest action index), so it is a best response for every own type, reached or not."""
        p = sigma.copy()
        own = np.flatnonzero(self.seats == seat)
        idepth = self.g.depth[self.nobs[self.reps]]
        for d in sorted({int(x) for x in idepth[own]}, reverse=True):
            q = np.zeros_like(p)
            self.backup(seat, p, reach, U, q)
            for i in own[idepth[own] == d]:
                n = self.counts[i]
                p[i] = 0.
                p[i, int(np.argmax(q[i, :n]))] = 1.
        return self.backup(seat, p, reach, U)

    def _records(self, evaluator, ranges, sigma, br=False):
        """Complete consistent backup under `sigma` (the chosen strategy, frontier re-evaluated at sigma's
        beliefs), then one record per interior public state: conditional values of both seats, the acting
        seat's strategy rows, exact range factors and posterior, and provenance."""
        g = self.g
        reach = self.forward(sigma, ranges)
        U = self.evaluate_frontier(evaluator, reach)
        v = [self.backup(0, sigma, reach, U), self.backup(1, sigma, reach, U)]
        vb = [self.best_response_backup(0, sigma, reach, U), self.best_response_backup(1, sigma, reach, U)] \
            if br else None
        # does the subtree below a node touch a reachable neural frontier?
        touches = np.zeros(len(self.hist), dtype=bool)
        for n in self.order[::-1]:
            if self.kind[n] == 1:
                touches[n] = self.wchance[n] * reach[n, 0] * reach[n, 1] > 0.
            for c in self.children[n]:
                touches[n] |= touches[c]
        interior_obs = sorted({int(o) for o in self.nobs[self.kind == 0]})
        robs = self._obs_ranges(interior_obs, reach)
        records = []
        for j, o in enumerate(interior_obs):
            nodes = np.flatnonzero((self.kind == 0) & (self.nobs == o))
            cfv = np.zeros((2, g.T))
            cfb = np.zeros((2, g.T))
            mass = np.zeros((2, g.T))
            for n in nodes:
                for s in (0, 1):
                    k = self.ntypes[n, s]
                    m = self.wchance[n] * reach[n, 1 - s]
                    mass[s, k] += m
                    cfv[s, k] += m * v[s][n]
                    if br:
                        cfb[s, k] += m * vb[s][n]
            values = np.divide(cfv, mass, out=np.zeros_like(cfv), where=mass > 0.) / g.scale
            seat = int(g.obs_seat[o])
            pol = np.zeros((g.T, g.A))
            pmask = np.zeros(g.T, dtype=bool)
            for k in range(g.T):
                gi = g.info_of.get((o, k))
                if gi is not None and gi in self.local and mass[seat, k] > 0.:
                    pol[k] = sigma[self.local[gi]]
                    pmask[k] = True
            rr = robs[j]
            joint = g.bench.chance[o] * rr[0][:, None] * rr[1][None, :]
            tot = joint.sum()
            step = int(g.depth[o]) == self.d0
            records.append(dict(
                obs=o, ranges=rr.copy(), values=values, vmask=mass > 0., policy=pol, pmask=pmask, seat=seat,
                joint=joint / tot if tot > 0 else np.zeros_like(joint), bmask=tot > 0.,
                kind='root' if step else 'internal', neural=bool(touches[nodes].any()),
                provenance=dict(root_obs=self.root_obs, depth_below_root=int(g.depth[o]) - self.d0,
                                strategy=f'pdcfr+ {self.target} iterate of this search (k={self.stats["iterations"]})',
                                reach_norm='range factors = exact own reach of the chosen strategy'),
                outcome=None))
            if br:
                records[-1]['values_br'] = np.divide(cfb, mass, out=np.zeros_like(cfb), where=mass > 0.) / g.scale
        return records
