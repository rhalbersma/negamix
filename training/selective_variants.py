# SPDX-License-Identifier: BSL-1.0
"""S8d: selective reductions and re-search on top of the exhaustive frontier-checking oracle (selective_expansion).

`ReducedSearch` changes only how search effort is spent between certificates, never what is certified:
  * deferred checks: at intermediate steps a frontier state whose last exact gap was <= tau is not re-checked while a
    deterministic control says it is unlikely to have changed (`defer`):
      'movement'  total variation of its normalized entry ranges since its last check <= delta (policy movement);
      'mass'      its joint counterfactual mass (sum c x0 x1) <= delta (candidate own reach);
    a deferred state keeps its previous status, marked 'deferred';
  * expansion priority among uncertified states (`priority`): 'dfs' (the oracle's rule), 'gap' (largest residual
    gap), 'mass-gap' (largest mass x gap: residual weighted by reach), 'revelation' (fewest private types, i.e. the
    state where the least has been revealed is deepened first); all deterministic, ties in depth-first order;
  * iteration schedule (`rounds`): an int, or a list of rounds per step (its last entry repeats).
Re-search: when the reduced certificate has nothing left to expand, the exhaustive oracle certificate of the deployed
profile is computed; if it finds uncertified states the search continues (expanding by the variant's priority)
until the oracle certifies or `max_expansions` is reached. The result's `certified` and `uncertified` come from the
oracle certificate only: the controls are search-control heuristics, not error certificates.
"""

import numpy as np

from selective_expansion import SelectiveSearch


class ReducedSearch(SelectiveSearch):
    def __init__(self, name, horizon, defer=None, delta=0.05, priority='dfs', **kw):
        super().__init__(name, horizon, **kw)
        if defer not in (None, 'movement', 'mass') or priority not in ('dfs', 'gap', 'mass-gap', 'revelation'):
            raise ValueError('unknown control')
        self.defer, self.delta, self.priority = defer, delta, priority
        self.memory = {}             # observation -> (normalized ranges, gap, status) at its last exact check
        self.deferred_checks = 0
        self.exact_checks = 0

    def controls(self, profile):
        """Per frontier state: entry ranges, joint mass and number of private types (no solves: fixed profile)."""
        probe = self.ns.Search(self.name, 'procedural', self.horizon if self.horizon else 'full', 'profile',
                               blueprint=profile)
        info = {int(b['observation']): b for b in probe.info()['boundary']}
        out = {}
        for b in probe.boundary_values(profile, 0):
            o = int(b['observation'])
            st = info[o]
            r0, r1 = np.asarray(b['range0']), np.asarray(b['range1'])
            c, t0, t1 = np.asarray(st['chance']), np.asarray(st['type0']), np.asarray(st['type1'])
            mass = float((c*r0[t0]*r1[t1]).sum())
            norm = [r/r.sum() if r.sum() > 0 else r for r in (r0, r1)]
            out[o] = dict(ranges=norm, mass=mass, types=int(sum(st['types'])))
        return out

    def reduced_certificate(self, profile):
        controls = self.controls(profile)
        full = None
        out = {}
        for o, ctl in controls.items():
            prev = self.memory.get(o)
            skip = False
            if prev is not None and prev[2] == 'certified' and self.defer is not None:
                if self.defer == 'movement':
                    tv = max(.5*np.abs(a - b).sum() for a, b in zip(ctl['ranges'], prev[0]))
                    skip = tv <= self.delta
                else:
                    skip = ctl['mass'] <= self.delta
            if skip:
                self.deferred_checks += 1
                out[o] = ('deferred', prev[1])
                continue
            if full is None:
                full = self.certify(profile)        # exact checks (the oracle routine), used state by state
            status, gap = full[o]
            self.exact_checks += 1
            self.memory[o] = (ctl['ranges'], gap, status)
            out[o] = (status, gap)
        return out, controls

    def choose(self, certificate, controls):
        bad = self.order([o for o, (s, _) in certificate.items() if s == 'uncertified'])
        if not bad:
            return None
        if self.priority == 'gap':
            return max(bad, key=lambda o: certificate[o][1])
        if self.priority == 'mass-gap':
            return max(bad, key=lambda o: controls[o]['mass']*certificate[o][1])
        if self.priority == 'revelation':
            return min(bad, key=lambda o: controls[o]['types'])
        return bad[0]

    def run(self, rounds, max_expansions):
        schedule = rounds if isinstance(rounds, list) else [rounds]
        steps = []
        while True:
            self.search.advance(schedule[min(len(steps), len(schedule) - 1)])
            profile = self.search.stitch_accumulated()
            certificate, controls = self.reduced_certificate(profile)
            choice = self.choose(certificate, controls)
            oracle = None
            if choice is None:                      # re-search check: the exhaustive oracle on the deployed profile
                oracle = self.certify(profile)
                for o, (status, gap) in oracle.items():
                    self.memory[o] = (controls[o]['ranges'], gap, status)
                choice = self.choose(oracle, controls)
            steps.append(dict(frontier=list(self.horizon), certificate=certificate, oracle=oracle,
                              exploit=float(self.ns.exploit(self.name, profile)), expanded=choice))
            if choice is None or len(self.expanded) >= max_expansions:
                steps[-1]['expanded'] = None
                break
            steps[-1]['carried'] = self.expand(choice)
            self.memory = {o: v for o, v in self.memory.items() if o in self.horizon}
        final = self.certify(profile)               # the deployed profile's oracle certificate, always exhaustive
        return dict(steps=steps, profile=profile, expanded=list(self.expanded), oracle=final,
                    certified=all(s != 'uncertified' for s, _ in final.values()),
                    uncertified=[o for o, (s, _) in final.items() if s == 'uncertified'],
                    deferred_checks=self.deferred_checks, exact_checks=self.exact_checks)
