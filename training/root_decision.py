"""Certified anytime root-policy decisions with an asymptotically convergent fallback.

SPDX-License-Identifier: BSL-1.0.

The deployed object is a root policy p of the resolving seat. Loss convention:
phi(p) is the opponent's best attainable payoff once p is pinned and all later
play is optimal; Delta(p) = phi(p) - phi*.

* Candidate stream A: persistent full-depth CFR+/DCFR on G from the blueprint.
  Its realization average xbar proposes p' = xbar[root] with the witness
  u_{p'} <= F(xbar), and its opponent average gives l* <= phi*.
* Incumbent stream P: persistent full-depth CFR on G_{p_inc}; its averages give
  u_inc >= phi(p_inc) and l_inc <= phi(p_inc).
* Certified replacement: switch to p' only if u_{p'} < l_inc. Then
  phi(p') <= u_{p'} < l_inc <= phi(p_inc), so the actual Delta of the deployed
  policy never increases (Proposition R2).
* Bounds: Delta(p_inc) <= u_inc - l*, and >= max(0, l_inc - u*).

See docs/pinned-root.md for the convergence statement (Proposition R4).
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from generic_negamix import cached_profile, prefix, proposal
from generic_neural_tree import best_responses
import negamix_nested as nn
from pinned_root import pin_game, root_rows


@dataclass
class Point:
    work: int
    seconds: float
    deployed: np.ndarray          # deployed root policy (rows of the resolving seat)
    upper: float                  # certified upper bound on Delta(deployed)
    lower: float                  # certified lower bound on Delta(deployed)
    replacements: int
    candidate_u: float = np.nan
    incumbent_l: float = np.nan


class Stream:
    """Persistent full-depth CFR on one game, warm-started from a profile.

    `reset_every` evicts the optimizer state every k chunks (bounded memory
    stress test); `depth` restricts the stream to a fixed prefix with frozen
    blueprint continuation values (permanent spatial reduction).
    """

    def __init__(self, game, start, optimizer, depth=None, reset_every=None, schedule=None):
        self.game, self.start, self.optimizer = game, start.copy(), optimizer
        self.topo = nn.Topology.of(game)
        self.schedule = schedule                  # [(first chunk, depth), ...] for deepening
        self._layout(depth if schedule is None else schedule[0][1], start)
        self.state = None
        self.average = start.copy()
        self.current = start.copy()
        self.chunks = 0
        self.reset_every = reset_every            # int, or 'doubling' for resets at chunks 2, 4, 8, ...
        self.visits = 0

    def _layout(self, depth, values_from):
        self.depth = depth
        self.layout = nn.region_layout(self.game, self.topo, nn.close_region(self.game, self.topo, [0]), depth)
        self.fixed = (nn.full_values(self.game, values_from) if depth is not None
                      else np.zeros(len(self.game.data[1])))

    def run(self, iterations):
        k = self.chunks
        if self.schedule is not None:
            depth = [d for first, d in self.schedule if k >= first][-1]
            if depth != self.depth:
                # Deepen: frozen continuation values come from the latest average;
                # per-row optimizer state carries over unchanged.
                self._layout(depth, self.average)
                self.start = self.average.copy()
        evict = (self.reset_every == 'doubling' and k >= 2 and (k & (k-1)) == 0) or (
            isinstance(self.reset_every, int) and k and k % self.reset_every == 0)
        if evict:
            self.state = None
            self.start = self.average.copy()      # restart from the latest average
        cur, avg, self.state = nn.local_optimize(self.game, self.layout, self.start, self.fixed,
                                                 iterations, self.optimizer == 'dcfr', True, self.state)
        self.current, self.average = cur, avg
        self.chunks += 1
        work = 2*iterations*len(self.layout.nodes)
        self.visits += work
        return work


class RootDecision:
    """Anytime certified root decision; see the module docstring."""

    def __init__(self, game, blueprint, seat=0, optimizer='cfr+', depth=None, reset_every=None,
                 transfer=True, schedule=None):
        self.game, self.seat, self.optimizer = game, seat, optimizer
        self.n = len(game.data[1])
        self.rows = root_rows(game, seat)
        self.blueprint = blueprint.copy()
        self.A = Stream(game, blueprint, optimizer, depth, reset_every, schedule)
        self.transfer = transfer
        self.work = {'A': 0, 'P': 0, 'bounds': 0, 'pin': 0}
        self.cache = {}
        self.replacements = 0
        self.started = perf_counter()
        self.u_star, self.l_star = np.inf, -np.inf
        self._set_incumbent(blueprint[self.rows].copy(), [blueprint])
        self.points = []

    # --------------------------------------------------------------- helpers
    def total(self):
        return sum(self.work.values())

    def _br(self, game, profile, tag):
        key = (tag, nn.digest(profile))
        if key not in self.cache:
            self.cache[key] = best_responses(profile, game.data)
            self.work['bounds'] += 2*len(game.data[1])
        return self.cache[key]

    def _probs(self, root_policy):
        probs = self.blueprint.copy()
        probs[self.rows] = root_policy
        return probs

    def _set_incumbent(self, root_policy, witnesses):
        old = getattr(self, 'pinned', None)
        old_state = self.P.state if getattr(self, 'P', None) is not None else None
        self.incumbent = root_policy.copy()
        self.pinned = pin_game(self.game, self.seat, self.rows, self._probs(root_policy))
        self.work['pin'] += self.n
        start = self.pinned.lower(witnesses[0])
        self.P = Stream(self.pinned.game, start, self.optimizer)
        if self.transfer and old is not None and old_state is not None:
            state = nn.LocalState.empty(start.shape)
            src = old.from_source[self.pinned.to_source]
            ok = src >= 0
            for name in ('regrets', 'average', 'weights', 'rowsteps'):
                getattr(state, name)[ok] = getattr(old_state, name)[src[ok]]
            self.P.state = state
        tag = ('P', root_policy.tobytes())
        self.u_inc, self.l_inc = np.inf, -np.inf
        for w in witnesses:
            r = self._br(self.pinned.game, self.pinned.lower(w), tag)
            self.u_inc = min(self.u_inc, float(r[1-self.seat]))
            self.l_inc = max(self.l_inc, -float(r[self.seat]))

    def _observe(self):
        """Update all bounds from the current stream averages."""
        g, seat = self.game, self.seat
        for w in (self.A.average, self.blueprint):
            r = self._br(g, w, 'G')
            self.u_star = min(self.u_star, float(r[1-seat]))
            self.l_star = max(self.l_star, -float(r[seat]))
        tag = ('P', self.incumbent.tobytes())
        r = self._br(self.pinned.game, self.P.average, tag)
        self.u_inc = min(self.u_inc, float(r[1-seat]))
        self.l_inc = max(self.l_inc, -float(r[seat]))
        self.u_star = min(self.u_star, self.u_inc)

    def refresh_challenger(self):
        """Freeze A's current root as the challenger and pin it (state transferred by key)."""
        cand = self.A.average[self.rows].copy()
        old = getattr(self, 'challenger', None)
        old_state = self.C.state if old is not None else None
        pinned = pin_game(self.game, self.seat, self.rows, self._probs(cand))
        self.work['pin'] += self.n
        stream = Stream(pinned.game, pinned.lower(self.A.average), self.optimizer)
        if self.transfer and old is not None and old_state is not None:
            state = nn.LocalState.empty(stream.start.shape)
            src = old[1].from_source[pinned.to_source]
            ok = src >= 0
            for name in ('regrets', 'average', 'weights', 'rowsteps'):
                getattr(state, name)[ok] = getattr(old_state, name)[src[ok]]
            stream.state = state
        self.challenger, self.C = (cand, pinned), stream
        self.challenger_u = float(self._br(pinned.game, pinned.lower(self.A.average),
                                           ('P', cand.tobytes()))[1-self.seat])
        self.refreshed_at = self.work['A']

    def challenger_test(self):
        """Certified replacement by the frozen challenger, using its pinned-stream witness."""
        cand, pinned = self.challenger
        r = self._br(pinned.game, self.C.average, ('P', cand.tobytes()))
        self.challenger_u = min(self.challenger_u, float(r[1-self.seat]))
        if np.allclose(cand, self.incumbent, atol=0.):
            return False
        if self.challenger_u < self.l_inc - 1e-15*max(1., abs(self.l_inc)):
            witness = pinned.lift(self.C.average, self.A.average)
            self._set_incumbent(cand.copy(), [witness])
            self.u_inc = min(self.u_inc, self.challenger_u)
            self.replacements += 1
            return True
        return False

    def try_replace(self):
        """Certified replacement by the candidate stream's root policy."""
        cand = self.A.average[self.rows]
        if np.allclose(cand, self.incumbent, atol=0.):
            return False
        # The A average is a complete witness whose root equals the candidate, so
        # F(A.average) is an upper bound on phi(candidate).
        u_cand = float(self._br(self.game, self.A.average, 'G')[1-self.seat])
        self.candidate_u = u_cand
        if u_cand < self.l_inc - 1e-15*max(1., abs(self.l_inc)):
            self._set_incumbent(cand.copy(), [self.A.average])
            self.replacements += 1
            return True
        return False

    def point(self):
        self._observe()
        p = Point(self.total(), perf_counter()-self.started, self.incumbent.copy(),
                  self.u_inc - self.l_star, max(0., self.l_inc - self.u_star), self.replacements,
                  getattr(self, 'candidate_u', np.nan), self.l_inc)
        self.points.append(p)
        return p

    # ------------------------------------------------------------- control
    def step(self, which, iterations):
        if which == 'A':
            self.work['A'] += self.A.run(iterations)
        elif which == 'C':
            self.work['C'] = self.work.get('C', 0) + self.C.run(iterations)
        else:
            self.work['P'] += self.P.run(iterations)
        self._observe()
        self.try_replace()
        if getattr(self, 'challenger', None) is not None:
            self.challenger_test()


def run(game, blueprint, budget, policy='certified', optimizer='cfr+', chunk=8, share=.5, **kw):
    """Run to `budget` work units and return the points.

    policy:
      'follow'     uniform full-depth CFR; deploys its average's root policy
                   (uncertified; the matched uniform baseline)
      'certified'  A and P streams in fixed shares; certified replacement
      'challenger' A, P and a pinned challenger stream for A's root, frozen at
                   geometrically spaced times, in equal shares; certified
      'directed'   like certified, but each chunk goes to the stream whose
                   bound must move to decide the replacement test (heuristic)
    """
    rd = RootDecision(game, blueprint, kw.pop('seat', 0), optimizer, **kw)
    rd.point()
    last = {'A': (rd.candidate_u if hasattr(rd, 'candidate_u') else np.inf, 0), 'P': (rd.l_inc, 0)}
    rate = {'A': 1., 'P': 1., 'C': 1.}
    while rd.total() < budget:
        if policy == 'follow':
            rd.work['A'] += rd.A.run(chunk)
            r = rd._br(game, rd.A.average, 'G')
            rd.l_star = max(rd.l_star, -float(r[rd.seat]))
            rd.incumbent = rd.A.average[rd.rows].copy()
            p = Point(rd.total(), perf_counter()-rd.started, rd.incumbent.copy(),
                      float(r[1-rd.seat]) - rd.l_star, 0., 0)
            rd.points.append(p)
            continue
        if policy == 'challenger':
            # Equal shares for A, P and a challenger frozen whenever A's work doubles.
            if getattr(rd, 'challenger', None) is None or rd.work['A'] >= 2*max(1, rd.refreshed_at):
                rd.refresh_challenger()
            c = rd.work.get('C', 0)
            which = min((rd.work['A'], 'A'), (rd.work['P'], 'P'), (c, 'C'))[1]
        elif policy == 'certified':
            which = 'A' if rd.work['A'] <= share*(rd.work['A'] + rd.work['P']) else 'P'
        else:
            # Directed: move the bound with the better recent decision progress per work,
            # with a floor share for each stream so both keep converging.
            a, p = rd.work['A'], rd.work['P']
            if a < .25*(a+p):
                which = 'A'
            elif p < .25*(a+p):
                which = 'P'
            else:
                which = 'A' if rate['A'] >= rate['P'] else 'P'
        before_u = getattr(rd, 'candidate_u', np.inf)
        before_l = rd.l_inc
        before_rep = rd.replacements
        cost = rd.total()
        rd.step(which, chunk)
        cost = rd.total() - cost
        if which == 'A':
            gain = (before_u - getattr(rd, 'candidate_u', before_u)) if np.isfinite(before_u) else 0.
        else:
            gain = rd.l_inc - before_l if rd.replacements == before_rep else 0.
        rate[which] = .7*rate[which] + .3*max(0., gain)/max(1, cost)
        rd.point()
    return rd


def depth_limited_root(game, blueprint, depth, iterations, optimizer='cfr+'):
    """One-shot PR #30-style search at a fixed depth; returns the root policy and its work."""
    lay = prefix(game, depth, fast=True)
    fixed = cached_profile(game, blueprint, prefix(game, None, fast=True))
    _, avg, traversals = proposal(game, lay, blueprint, fixed, iterations, optimizer, True)
    return avg[root_rows(game, 0)], int(traversals)*len(lay.nodes) + len(game.data[1])
