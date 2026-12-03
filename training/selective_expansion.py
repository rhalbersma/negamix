# SPDX-License-Identifier: BSL-1.0
"""Deterministic depth-first selective expansion and re-search on the pinned native engine, without uncertified pruning.

Interface only: no performance claim is made or measured here.

    s = SelectiveSearch('leduc', 'd2', tau=1e-2)
    record = s.run(rounds=16, max_expansions=8)

One step:
  1. search: `rounds` outer PDCFR+ rounds of the native depth-limited search at the current frontier (fixed S4 rule,
     nested exact correction);
  2. certify: the deployed profile p = `stitch_accumulated()`; for every frontier (boundary) public state o, the entry
     ranges under p's prefix (`boundary_values`) and the exact conditional saddle gap of p's continuation at o at those
     ranges (`Local.check`). Each state is `certified` (gap <= tau), `unreached` (zero joint mass: it cannot affect
     the deployed value) or `uncertified`;
  3. expand: if a state is uncertified, the selection rule picks exactly one (deterministically) and the frontier is
     deepened there (`deepen_at`: only that state, one public level). The prefix is re-searched: a new search at the
     grown frontier, PDCFR+ state carried over by `transfer(old, reuse)`.
No state is ever dropped, skipped or accepted without its exact check: a run ends either with every frontier state
certified or unreached (`certified = True`), or at `max_expansions` with the uncertified states listed. An empty
frontier is the full game, certified vacuously.

Selection rules (deterministic, ties by depth-first public order):
  dfs          the first uncertified state in depth-first preorder of public paths;
  largest-gap  the uncertified state with the largest exact gap.
These are search-control heuristics. The certificate is only the exact check of step 2; nothing else is claimed.

This exhaustive frontier check is the CORRECTNESS ORACLE for future selective search: keep it; any selective variant
(reductions, skipped or deferred checks, unbalanced schedules) must be differentially tested against it on the same
game, horizon and seed (it may only deploy profiles whose frontier the oracle certifies, and must report the oracle's
verdict for every state it leaves uncertified). Carried PDCFR+ state (`transfer`) is transport only, not a convergence
guarantee after expansion.
"""

import numpy as np

from native_search import load

TAU = 1e-2


class SelectiveSearch:
    def __init__(self, name, horizon, tau=TAU, select='dfs', reuse='compatible', nested_iterations=None, check=None,
                 topology='materialized', ns=None):
        self.ns = ns or load()
        self.name = name
        self.tau = tau
        if select not in ('dfs', 'largest-gap'):
            raise ValueError('select must be dfs or largest-gap')
        self.select, self.reuse, self.topology = select, reuse, topology
        self.iterations = nested_iterations or (32 if name == 'ld6' else 256)
        self.check = check or (4 if name == 'ld6' else 16)
        self.paths = [tuple(p) for p in self.ns.game_info(name)['paths']]
        self.search = self.make(horizon)
        self.horizon = self.frontier()
        self.expanded = []

    # ----------------------------------------------------------------------------------------------- structure
    def make(self, horizon):
        adaptive = dict(rule=0, low=self.check, check=self.check, tolerance=self.tau, commitments=True)
        return self.ns.Search(self.name, self.topology, horizon if horizon else 'full', 'nested',
                              nested_iterations=self.iterations, adaptive=adaptive)

    def frontier(self, search=None):
        return [int(b['observation']) for b in (search or self.search).info()['boundary']]

    def order(self, observations):
        """Depth-first preorder of public states (lexicographic public paths: a parent precedes its subtree)."""
        return sorted(observations, key=lambda o: (self.paths[o], o))

    # ----------------------------------------------------------------------------------------------- certification
    def certify(self, profile):
        """Exact certificate of every frontier state for the deployed profile: {observation: (status, gap)}."""
        out = {}
        if not self.horizon:
            return out
        local = self.ns.Local(self.name, self.horizon)
        rows = {r['observation']: np.asarray(r['rows']) for r in local.rows()}
        for b in self.search.boundary_values(profile, 0):
            o = int(b['observation'])
            r0, r1 = np.ascontiguousarray(b['range0']), np.ascontiguousarray(b['range1'])
            gap = float(local.check(o, r0, r1, np.ascontiguousarray(profile[rows[o]]))['gap'])
            status = 'unreached' if not np.isfinite(gap) else 'certified' if gap <= self.tau else 'uncertified'
            out[o] = (status, gap)
        return out

    # ----------------------------------------------------------------------------------------------- search
    def pick(self, certificate):
        bad = [o for o, (status, _) in certificate.items() if status == 'uncertified']
        if not bad:
            return None
        bad = self.order(bad)
        if self.select == 'largest-gap':
            return max(bad, key=lambda o: certificate[o][1])          # max keeps the first (dfs) on ties
        return bad[0]

    def expand(self, observation):
        grown = list(self.ns.deepen_at(self.name, self.horizon, observation))
        new = self.make(grown)
        carried = new.transfer(self.search, self.reuse)
        self.search, self.horizon = new, self.frontier(new)
        self.expanded.append(observation)
        return len(carried)

    def run(self, rounds, max_expansions):
        steps = []
        while True:
            self.search.advance(rounds)
            profile = self.search.stitch_accumulated()
            certificate = self.certify(profile)
            choice = self.pick(certificate)
            steps.append(dict(frontier=list(self.horizon), certificate={int(o): v for o, v in certificate.items()},
                              exploit=float(self.ns.exploit(self.name, profile)), expanded=choice))
            if choice is None or len(self.expanded) >= max_expansions:
                steps[-1]['expanded'] = None
                break
            steps[-1]['carried'] = self.expand(choice)
        last = steps[-1]['certificate']
        return dict(steps=steps, profile=profile, expanded=list(self.expanded),
                    certified=all(s != 'uncertified' for s, _ in last.values()),
                    uncertified=[o for o, (s, _) in last.items() if s == 'uncertified'])
