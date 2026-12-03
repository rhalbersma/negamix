# SPDX-License-Identifier: BSL-1.0
"""Per-public-decision re-search with explicit ranges (S8a, deployment side).

A search invocation at a public decision state o is an exact, budgeted corrective search of o's continuation at
explicit entry ranges (x0, x1) (the S1 boundary contract): optionally a network candidate first (accepted only if its
exact conditional saddle gap <= tau), otherwise the fixed-rule nested PDCFR+ solve (checks every `check` iterations,
at most `iterations`; S4 rule, satisfied or exhausted). Each invocation is timed and counted on its own, so a budget
can be applied per public decision while work is also accumulated.

`DecisionSearch.deploy(prefix_profile)` composes a full deployed profile: the prefix rows from the given profile, and
for every frontier public decision state one invocation at the ranges that profile induces there (`entry_ranges`:
own realization of each type's entry sequence, from the engine's fixed-profile boundary evaluation). Exactness is never assumed: every
continuation carries its exact gap, and the deployed profile's exploitability is computed exactly by the caller.

Re-solving at induced ranges without a gadget is not safe in the subgame-solving sense (the opponent's off-path
values are not constrained); this module does not claim safety, only exact accounting of what is deployed.
"""

import time

import numpy as np


class DecisionSearch:
    def __init__(self, module, game, horizon, tau=1e-2, iterations=256, check=16, network=None):
        self.module, self.game, self.tau, self.horizon = module, game, tau, horizon
        self.iterations, self.check = iterations, check
        info = module.game_info(game)
        self.counts = np.asarray(info['counts'])
        self.width = int(info['width'])
        self.groups = np.asarray(info['groups'])
        self.seats = np.asarray(info['seats'])
        self.paths = [tuple(p) for p in info['paths']]
        self.row = {(int(o), int(c)): i for i, (o, c) in enumerate(self.groups)}
        self.index = {p: o for o, p in enumerate(self.paths)}
        self.local = module.Local(game, horizon)
        self.rows = {r['observation']: np.asarray(r['rows']) for r in self.local.rows()}
        uniform = np.zeros((len(self.counts), self.width))
        for i, c in enumerate(self.counts):
            uniform[i, :c] = 1./c
        probe = module.Search(game, 'procedural', horizon, 'profile', blueprint=uniform)
        self.boundary = {int(b['observation']): b for b in probe.info()['boundary']}
        self.network = network
        self.log = []

    # ------------------------------------------------------------------------------------------- ranges
    def entry_ranges(self, profile, observation=None):
        """Entry ranges of the frontier states under `profile`: own realization reach of every boundary type of both
        seats (native type order), from the engine's fixed-profile boundary evaluation (no solves). Returns
        {observation: (r0, r1)}, or one pair when `observation` is given."""
        search = self.module.Search(self.game, 'procedural', self.horizon, 'profile', blueprint=profile)
        out = {int(b['observation']): (np.ascontiguousarray(b['range0']), np.ascontiguousarray(b['range1']))
               for b in search.boundary_values(profile, 0)}
        return out if observation is None else out[observation]

    def path_ranges(self, profile, observation):
        """Independent check for games whose private channel is constant along a path (Kuhn, Leduc, LP13): the
        product, over the public decision states on the public path where the seat acted, of the probability of the
        public action taken, for the type's channel. Not valid when channels refine along the path (LD6, Mia)."""
        b = self.boundary[observation]
        path = self.paths[observation]
        out = []
        for s in (0, 1):
            r = np.ones(len(b[f'channels{s}']))
            for cut in range(len(path)):
                a = self.index.get(path[:cut])
                if a is None:
                    continue
                for t, ch in enumerate(b[f'channels{s}']):
                    row = self.row.get((a, int(ch)))
                    if row is not None and self.seats[row] == s:
                        r[t] *= profile[row, path[cut]]
            out.append(np.ascontiguousarray(r))
        return out

    # ------------------------------------------------------------------------------------------- invocation
    def invoke(self, observation, r0, r1):
        """One search invocation at a public decision with explicit ranges."""
        t0 = time.perf_counter_ns()
        nnue = 0
        source, gap, policy, histories = 'solve', None, None, 0
        if self.network is not None:
            before = self.network.states_evaluated
            state = list(self.boundary).index(observation)
            cand = self.network.reconstruct(self.boundary, [dict(state=state, observation=observation, range0=r0,
                                                                 range1=r1)], [self.rows[o] for o in self.boundary])[0][0]
            cand = np.ascontiguousarray(cand)
            chk = self.local.check(observation, r0, r1, cand)
            histories += int(chk['histories'])
            nnue = self.network.states_evaluated - before
            if np.isfinite(chk['gap']) and chk['gap'] <= self.tau:
                source, gap, policy = 'network', float(chk['gap']), cand
        if policy is None:
            sol = self.local.solve(observation, r0, r1, self.iterations, self.tau, self.check)
            policy, gap = np.asarray(sol['policy']), float(sol['gap'])
            histories += int(sol['work']['nested_histories'])
            status = 'satisfied' if np.isfinite(gap) and gap <= self.tau else ('unreached' if not np.isfinite(gap)
                                                                            else 'exhausted')
        else:
            status = 'satisfied'
        record = dict(observation=int(observation), source=source, gap=gap, status=status,
                      ns=time.perf_counter_ns() - t0, histories=histories, nnue_evaluations=int(nnue),
                      intervention=int(self.network is not None and source == 'solve'))
        self.log.append(record)
        return policy, record

    def deploy(self, prefix_profile):
        """Full deployed profile: prefix rows as given, one invocation per frontier public decision."""
        out = np.array(prefix_profile, copy=True)
        records = []
        ranges = self.entry_ranges(prefix_profile)
        for o in self.boundary:
            r0, r1 = ranges[o]
            policy, record = self.invoke(o, r0, r1)
            out[self.rows[o]] = policy
            records.append(record)
        return out, records
