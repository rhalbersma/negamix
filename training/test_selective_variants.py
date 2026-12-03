# SPDX-License-Identifier: BSL-1.0
"""S8d: selective reductions and re-search, differentially tested against the exhaustive frontier oracle.

  * with no reduction and the oracle's priority, ReducedSearch reproduces SelectiveSearch bitwise (expansions,
    certificates, deployed profile);
  * for every control (deferred checks by policy movement or by mass; priority by gap, mass x gap, revelation; an
    iteration schedule), the final certificate equals an independent exhaustive recomputation (fresh Local, every
    frontier state) and `certified` is claimed only when that oracle certifies every state; deferred states are never
    reported as certified in the final result;
  * reductions actually happen (deferred checks > 0) without changing what is certified;
  * re-search: when deferral hid a state that became uncertified, the final oracle check finds it and the search
    continues until the oracle certifies.
Deterministic, seconds.
"""

import unittest

import numpy as np

from native_search import load
from selective_expansion import SelectiveSearch
from selective_variants import ReducedSearch

ns = load()


def recompute(search, profile):
    """Independent exhaustive certificate: fresh Local, ranges from a fixed-profile evaluation."""
    local = ns.Local(search.name, search.horizon)
    rows = {r['observation']: np.asarray(r['rows']) for r in local.rows()}
    probe = ns.Search(search.name, 'procedural', search.horizon, 'profile', blueprint=profile)
    out = {}
    for b in probe.boundary_values(profile, 0):
        o = int(b['observation'])
        gap = float(local.check(o, b['range0'], b['range1'], np.ascontiguousarray(profile[rows[o]]))['gap'])
        out[o] = 'unreached' if not np.isfinite(gap) else 'certified' if gap <= search.tau else 'uncertified'
    return out


class Variants(unittest.TestCase):
    def test_no_reduction_is_the_oracle(self):
        a = SelectiveSearch('leduc', 'd2', tau=1e-2).run(rounds=8, max_expansions=3)
        b = ReducedSearch('leduc', 'd2', tau=1e-2).run(rounds=8, max_expansions=3)
        self.assertEqual(a['expanded'], b['expanded'])
        self.assertTrue(np.array_equal(a['profile'], b['profile']))
        self.assertEqual(a['certified'], b['certified'])

    def test_every_control_agrees_with_the_oracle(self):
        cases = [dict(defer='movement', delta=.05), dict(defer='mass', delta=1e-3), dict(priority='gap'),
                 dict(priority='mass-gap', defer='movement', delta=.2), dict(priority='revelation')]
        deferred = 0
        for game, horizon, tau in (('kuhn13', 'd1', 5e-2), ('leduc', 'd2', 5e-2)):
            for kw in cases:
                s = ReducedSearch(game, horizon, tau=tau, **kw)
                r = s.run(rounds=[8, 16, 32], max_expansions=4)
                independent = recompute(s, r['profile'])
                self.assertEqual({o: st for o, (st, _) in r['oracle'].items()}, independent, (game, kw))
                self.assertEqual(r['certified'], all(v != 'uncertified' for v in independent.values()))
                self.assertNotIn('deferred', {st for st, _ in r['oracle'].values()})
                deferred += r['deferred_checks']
        self.assertGreater(deferred, 0)

    def test_re_search_catches_what_deferral_hid(self):
        # defer every previously certified state forever: the oracle check at the end of the reduced search finds a
        # state that has become uncertified, and the search continues from it until the oracle certifies
        s = ReducedSearch('leduc', 'd2', tau=.2, defer='mass', delta=1e9)
        r = s.run(rounds=[4, 8, 16], max_expansions=6)
        events = [sum(v[0] == 'uncertified' for v in st['oracle'].values()) for st in r['steps'] if st['oracle'] is not None]
        self.assertGreater(max(events), 0)            # the oracle overruled the reduced certificate at least once
        self.assertTrue(r['certified'])
        self.assertTrue(all(v == 'certified' or v == 'unreached' for v in recompute(s, r['profile']).values()))


if __name__ == '__main__':
    unittest.main()
