# SPDX-License-Identifier: BSL-1.0
"""Envelope certificates in native depth-limited search, LP3 (Leduc d2; docs/native-envelope.md). Every acceptance
and every cap evaluation is checked against the exact oracles: the engine's full best responses (arm (a)) and exact
typed best-response values at every frontier state (Local.check, arm (b)). Seconds."""

import unittest

import numpy as np

import envelope_native as E
from native_search import load

EPS = 1e-3
TOL = 1e-12


class LP3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load()
        cls.s = E.Setting(cls.ns, 'leduc', 'd2')
        cls.held = list(E.trajectory(cls.ns, 'leduc', 'd2', 40))
        cls.resolve = list(E.trajectory(cls.ns, 'leduc', 'd2', 12, resolve=True))
        cls.current = list(E.trajectory(cls.ns, 'leduc', 'd2', 12, trunk='current'))

    def replay(self, traj, variant='guarded', leaf_check=False):
        """Run arm (c) along a trajectory; with leaf_check, compare every cap with the exact typed BR value."""
        s, store, L = self.s, E.CapStore(self.s), E.Ledger(variant)
        ref, memo, leaves = [None, None], {}, 0
        for _, tp, conts, _ in traj:
            ref_before = list(ref)
            full, exact, vhat, acc, ref = E.certify_decision(s, store, tp, conts, ref, EPS, L, variant=variant,
                                                             memo=memo)
            for d in (0, 1):
                # arm (b) equals arm (a), the engine's exact best response of the deployed profile
                self.assertAlmostEqual(exact[d], full[d], delta=TOL)
                if variant == 'guarded':
                    self.assertGreaterEqual(vhat[d], full[d] - TOL)          # certificate is an upper bound
                    if acc[d]:                                             # acceptance is safe (exact oracle)
                        self.assertLessEqual(full[d], ref_before[d] + EPS + TOL)
                    else:
                        self.assertEqual(ref[d], exact[d])                 # rejection rebases on the exact value
            if leaf_check:
                for k in range(len(s.boundary)):
                    x0, x1 = s.ranges(tp, k)
                    vals, _ = s.exact(k, x0, x1, conts[k])
                    for d in (0, 1):
                        self.assertTrue(store.valid(k, d, conts[k]))
                        cap = store.value(k, d, x1 if d == 0 else x0)
                        self.assertTrue(np.all(cap >= vals[d] - TOL), (k, d, cap - vals[d]))
                        leaves += len(cap)
        return L, leaves

    # ------------------------------------------------------------------ arms and joint validity
    def test_guarded_is_sound_on_all_dynamics(self):
        """V1-V3 jointly enforced: 0 violations and 0 unsafe acceptances on held, current-iterate and re-search."""
        for traj in (self.held, self.current, self.resolve):
            L, leaves = self.replay(traj, leaf_check=True)
            self.assertEqual((L.violations, L.unsafe), (0, 0))
            self.assertGreater(leaves, 0)
            self.assertGreater(sum(L.accepted), 0)

    def test_held_dynamics_reuse_and_refuse(self):
        """The held trajectory exercises reuse, refusal (V1) and range changes under a reused cap."""
        L, _ = self.replay(self.held)
        self.assertGreater(L.reused, 0)
        self.assertGreater(L.refused, 0)
        self.assertTrue(any(r > 0 for _, r in L.lifetimes))
        self.assertGreater(sum(L.rejected), 0)

    def test_resolve_dynamics_refuse_every_cap(self):
        """Per-decision re-search changes (almost) every continuation, so caps rarely survive a decision."""
        L, _ = self.replay(self.resolve)
        total = 2*len(self.s.boundary)*len(self.resolve)
        self.assertEqual(L.certifications + L.reused, total)
        self.assertLess(L.reused, 0.1*total)

    # ------------------------------------------------------------------ each condition individually
    def test_each_condition_is_necessary(self):
        """Dropping any one condition (or all three of section 3.3) produces caps below the exact value."""
        for variant in E.VARIANTS[1:] + (E.JOINT,):
            L, _ = self.replay(self.held, variant)
            self.assertGreater(L.violations, 0, variant)

    def test_stale_cap_is_unsafe(self):
        """V1 dropped: a cap kept across a defender change accepts a decision the exact oracle rejects."""
        L, _ = self.replay(self.held, 'stale-cap')
        self.assertGreater(L.unsafe, 0)

    def test_v1_refuses_exactly_on_defender_change(self):
        s = self.s
        _, tp, conts, _ = self.held[0]
        store = E.CapStore(s)
        k = 0
        x0, x1 = s.ranges(tp, k)
        store.certify(k, 0, x0, x1, conts[k])
        rows = s.rows[k]
        mine = np.flatnonzero(s.seats[rows] == 0)
        theirs = np.flatnonzero(s.seats[rows] == 1)
        changed = conts[k].copy()
        changed[mine[0], :s.counts[rows[mine[0]]]] = np.roll(changed[mine[0], :s.counts[rows[mine[0]]]], 1)
        self.assertTrue(store.valid(k, 0, changed))       # exploiter-only change: cap stays valid
        changed = conts[k].copy()
        changed[theirs[0], :s.counts[rows[theirs[0]]]] = np.roll(changed[theirs[0], :s.counts[rows[theirs[0]]]], 1)
        if not np.array_equal(changed, conts[k]):
            self.assertFalse(store.valid(k, 0, changed))  # any defender change: refused

    def test_range_robustness_at_arbitrary_reach(self):
        """V2 with the envelope: caps at random, zero, tiny and subnormal defender reach bound the exact value; the
        degree-1 shortcut (conditional values at w0 times the current mass) does not."""
        s, rng = self.s, np.random.default_rng(5)
        _, tp, conts, _ = self.held[-1]
        degree1 = subnormal = 0
        for k in range(len(s.boundary)):
            x0, x1 = s.ranges(tp, k)
            store = E.CapStore(s)
            for d in (0, 1):
                store.certify(k, d, x0, x1, conts[k])
                w0 = store.caps[(k, d)]['w0']
                for trial in range(12):
                    w = rng.random(len(w0))*rng.choice([1., 1e-300, 5e-324])
                    if trial % 4 == 0:
                        w[rng.integers(len(w))] = 0.
                    r = (x0, w) if d == 0 else (w, x1)
                    if 0 < w.max() < np.finfo(float).tiny:
                        # Subnormal maximum: the pinned engine (0.1.0) returns NaN here (fixed in 0.1.1, see
                        # docs/engine-revisions.md on claude/engine-subnormal-fix), so the oracle is taken at the
                        # exactly upscaled reach (power of two) and scaled back: V is homogeneous of degree 1.
                        up = (x0, w*2.**1000) if d == 0 else (w*2.**1000, x1)
                        vals, _ = s.exact(k, up[0], up[1], conts[k])
                        vals = [v*2.**-1000 for v in vals]
                        subnormal += 1
                    else:
                        vals, _ = s.exact(k, r[0], r[1], conts[k])
                    cap = store.value(k, d, w)
                    self.assertTrue(np.all(np.isfinite(cap)))
                    self.assertTrue(np.all(cap >= vals[d] - TOL), (k, d, trial))
                    m = s.raw_mass(k, *r)[d]
                    m0 = s.raw_mass(k, *((x0, w0) if d == 0 else (w0, x1)))[d]
                    v1 = np.where(m0 > 0, store.caps[(k, d)]['v0']/np.where(m0 > 0, m0, 1.), 0.)*m
                    degree1 += int(np.any(v1 < vals[d] - 1e-9))
        self.assertGreater(degree1, 0)
        self.assertGreater(subnormal, 0)

    def test_trunk_value_includes_trunk_terminals(self):
        """The max-sum equals the engine's best response only with the fold terminals inside the trunk."""
        s = self.s
        self.assertGreater(len(s.terminals), 0)
        _, tp, conts, _ = self.held[5]
        br = s.module.best_responses(s.game, E.profile_of(s, tp, conts))
        for d in (0, 1):
            leaf = {}
            for k in range(len(s.boundary)):
                vals, _ = s.exact(k, *s.ranges(tp, k), conts[k])
                leaf.update({(k, t): v for t, v in enumerate(vals[d])})
            v, _ = s.trunk_value(d, tp, leaf)
            self.assertAlmostEqual(v, float(br[d]), delta=TOL)
            saved, s.terminals = s.terminals, []
            try:
                self.assertGreater(abs(s.trunk_value(d, tp, leaf)[0] - float(br[d])), 1e-6)
            finally:
                s.terminals = saved


if __name__ == '__main__':
    unittest.main()
