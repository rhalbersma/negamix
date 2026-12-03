# SPDX-License-Identifier: BSL-1.0
"""When is reusing cumulative regrets and averages across a horizon change unsafe, and when is it exact? (tests only)

Minimal counterexamples, each computed exactly (proofs in docs/native-adversarial.md, section 2):
  A1  analytic, exact rationals: one decision, actions a and b. Before the expansion a leads to a boundary valued +1
      (stale), b pays 0; after it, a's subtree is worth -1. The deployed average with a carried numerator and clock
      (PDCFR+'s average weights, iterate t weighted by t^5) is biased: for ANY current-update rule its exploitability
      after T new iterations is at least the carried share of the weight, sum_{t<=t0} t^5 / sum_{t<=t0+T} t^5
      ~ (t0/(t0+T))^6, while a cold restart's is O(T^-6); the ratio is unbounded in t0. The limit is unchanged.
  A2  regrets: a carried positive regret R0 on the stale action keeps the regret-matching(+) current on it for at
      least ceil(R0 / Delta) new iterations (Delta the new payoff gap), whatever the opponent does.
  N1  native PDCFR+, Kuhn13: a search with a stale ('profile', uniform blueprint) boundary at d1 for t0 rounds,
      then the full game with the carried state (`transfer` all / average) against a cold start: exactly
      computed exploitability; the slowdown grows without bound in t0 (from 1.4x at t0 = 2 to ~2.5e4x at t0 = 512,
      T = 64 new rounds) but every run still converges.
  N2  native, horizon UNCHANGED: `transfer(old, 'all')` reproduces the prefix state bitwise, yet the deployed
      complete-strategy average differs from the uninterrupted run, because the continuation accumulator and the
      round counter restart: prefix rows average over all iterates, continuation rows only over the new ones.
Exact conditions:
  X1  a full checkpoint (`state` + `set_state`, evaluator state included) resumes bitwise, deployment included;
  X2  compatible rows (no boundary below them in the previous problem) have counterfactual values independent of the
      boundary evaluator, so their carried regrets are the true regrets of the new problem along the realized
      iterates; changed rows' are not (Kuhn13 d2);
  X3  carried compatible AVERAGES are still mixed with restarted ancestors' averages: compatible rows with a changed
      own ancestor exist (Leduc d1 deepened five times), so the deployed realization plan is not an average of
      iterate plans there.
"""

from fractions import Fraction
import unittest

import numpy as np

from native_search import load

ns = load()
GAMMA = 5


# ------------------------------------------------------------------------------------------------ A1 / A2 (analytic)
def regret_matching_plus(regret, u):
    """One RM+ update for payoffs u (list of Fractions) at current regrets; returns (policy, new regrets)."""
    pos = [max(r, 0) for r in regret]
    s = sum(pos)
    policy = [p/s for p in pos] if s > 0 else [Fraction(1, len(regret))]*len(regret)
    v = sum(p*x for p, x in zip(policy, u))
    return policy, [max(r + x - v, 0) for r, x in zip(regret, u)]


def two_phase(t0, T, mode):
    """Exact run: t0 iterations at the old (stale) payoffs, then T at the new ones. mode: cold (fresh regrets,
    average and clock), all (regrets, average numerator and clock carried). Returns the deployed average's
    exploitability after each new iteration (= sigma_bar(a) * Delta, Delta = 1) and the carried regret."""
    # the fade recursion A_t = ((t - 1)/t)^5 A_{t-1} + sigma_t gives A_T = sum_s (s/T)^5 sigma_s, so the normalized
    # average is computed with the integer weights s^5 (exactly equal, without (T!)^5 denominators)
    old, new = [Fraction(1), Fraction(0)], [Fraction(-1), Fraction(0)]
    regret, num, den, clock = [Fraction(0)]*2, Fraction(0), 0, 0
    for _ in range(t0):
        clock += 1
        policy, regret = regret_matching_plus(regret, old)
        num, den = num + clock**GAMMA*policy[0], den + clock**GAMMA
    carried = regret[0]
    if mode == 'cold':
        regret, num, den, clock = [Fraction(0)]*2, Fraction(0), 0, 0
    out = []
    for _ in range(T):
        clock += 1
        policy, regret = regret_matching_plus(regret, new)
        num, den = num + clock**GAMMA*policy[0], den + clock**GAMMA
        out.append(num/den)
    return out, carried


def weight_share(t0, T):
    return Fraction(sum(t**GAMMA for t in range(2, t0 + 1)), sum(t**GAMMA for t in range(1, t0 + T + 1)))


class AnalyticCounterexample(unittest.TestCase):
    def test_carried_average_is_biased_by_at_least_its_weight_share_for_any_rule(self):
        for t0 in (4, 16, 64):
            carried, _ = two_phase(t0, 64, 'all')
            cold, _ = two_phase(t0, 64, 'cold')
            for T in (1, 4, 16, 64):
                bound = weight_share(t0, T)
                self.assertGreaterEqual(carried[T - 1], bound, (t0, T))               # Proposition 1
                self.assertGreater(carried[T - 1], cold[T - 1], (t0, T))
            # the bias is unbounded relative to a cold restart and grows like t0^(gamma + 1) ...
            self.assertGreater(carried[63]/cold[63], Fraction(t0, 2)**(GAMMA + 1)/10)
        # ... but it is transient: the limit is the new equilibrium (pure b)
        late, _ = two_phase(16, 400, 'all')
        self.assertLess(late[-1], Fraction(1, 10**4))
        self.assertTrue(all(x >= y for x, y in zip(late[2:], late[3:])))             # monotone once a is dropped

    def test_exact_values_for_the_record(self):
        carried, _ = two_phase(16, 16, 'all')
        cold, _ = two_phase(16, 16, 'cold')
        # t0 = T = 16: the carried deployment has exploitability 0.027514 (the weight-share bound is 0.017066: the
        # first two new iterates still put weight on a); the cold restart has 1.49e-7
        self.assertAlmostEqual(float(carried[15]), 0.0275142, delta=1e-6)
        self.assertAlmostEqual(float(weight_share(16, 16)), 0.0170656, delta=1e-6)
        self.assertLess(float(cold[15]), 2e-7)

    def test_carried_positive_regret_delays_the_switch_by_at_least_R0_over_Delta(self):
        # Proposition 2: from carried regrets (R0, 0) with new payoffs (-Delta, 0), RM+ keeps sigma(a) > 0 for at least
        # ceil(R0 / Delta) iterations, since R(a) falls by Delta sigma(b) <= Delta per iteration
        for R0, delta in ((Fraction(3), Fraction(1)), (Fraction(7, 2), Fraction(1, 2)), (Fraction(9, 2), Fraction(3, 2))):   # exact rationals: kept small
            regret, k = [R0, Fraction(0)], 0
            while True:
                policy, regret = regret_matching_plus(regret, [-delta, Fraction(0)])
                if policy[0] == 0:
                    break
                k += 1
            self.assertGreaterEqual(k, -(-R0//delta))


# ------------------------------------------------------------------------------------------------ N1 / N2 (native)
def stale_then_full(t0, mode, rounds=(16, 32, 64)):
    old = ns.Search('kuhn13', 'procedural', 'd1', 'profile')          # boundary: the uniform blueprint (stale)
    old.advance(t0)
    new = ns.Search('kuhn13', 'procedural', 'full', 'profile')
    carried = new.transfer(old, mode)
    out = {}
    for t in range(1, max(rounds) + 1):
        new.advance(1)
        if t in rounds:
            out[t] = ns.exploit('kuhn13', new.stitch(True))
    return out, len(carried)


class NativeCounterexamples(unittest.TestCase):
    def test_carrying_regrets_from_a_stale_boundary_slows_convergence_without_bound(self):
        cold, _ = stale_then_full(1, 'cold')
        ratios = []
        for t0 in (2, 8, 32, 128):
            run, carried = stale_then_full(t0, 'all')
            self.assertGreater(carried, 0)
            for T in (16, 32, 64):
                self.assertGreater(run[T], cold[T], (t0, T))
            ratios.append(run[64]/cold[64])
        self.assertTrue(all(a < b for a, b in zip(ratios, ratios[1:])), ratios)
        self.assertGreater(ratios[-1], 1e3)
        average, _ = stale_then_full(128, 'average')
        self.assertGreater(average[64], 100*cold[64])
        for t0 in (2, 128):                                       # transient: the carried runs still converge
            run, _ = stale_then_full(t0, 'all', rounds=(64, 512))
            self.assertLess(run[512], run[64])

    def test_unchanged_horizon_transfer_is_not_resume(self):
        def make():
            return ns.Search('kuhn13', 'procedural', 'd2', 'nested', nested_iterations=64)
        a = make()
        a.advance(8)
        b = make()
        b.advance(4)
        c = make()
        self.assertEqual(len(c.transfer(b, 'all')), int(np.asarray(b.info()['active']).sum()))
        c.advance(4)
        sa, sc = a.state(), c.state()
        for key in ('current', 'regret', 'average', 'innovation', 'clock'):     # prefix state: bitwise
            self.assertTrue(np.array_equal(sa[key], sc[key]), key)
        self.assertNotEqual(sa['rounds'], sc['rounds'])                          # the round counter restarts
        self.assertFalse(np.array_equal(sa['continuation_average'], sc['continuation_average']))
        ea, ec = ns.exploit('kuhn13', a.stitch_accumulated()), ns.exploit('kuhn13', c.stitch_accumulated())
        self.assertGreater(ec, ea*1.2, (ea, ec))                                 # 0.0761 against 0.0570


# ------------------------------------------------------------------------------------------------ X1-X3 (exactness)
class ExactReuse(unittest.TestCase):
    def test_full_checkpoint_resume_is_bitwise_including_the_deployment(self):
        def make():
            return ns.Search('kuhn13', 'procedural', 'd2', 'nested', nested_iterations=64)
        a = make()
        a.advance(8)
        b = make()
        b.advance(4)
        st = b.state()
        c = make()
        c.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                    st['evaluator'], st['work'])
        c.advance(4)
        self.assertTrue(np.array_equal(a.stitch_accumulated(), c.stitch_accumulated()))

    def test_compatible_rows_have_evaluator_independent_counterfactual_values(self):
        info = ns.game_info('kuhn13')
        counts, width = np.asarray(info['counts']), int(info['width'])
        rng = np.random.default_rng(21)

        def profile():
            p = np.zeros((len(counts), width))
            for i, c in enumerate(counts):
                p[i, :c] = rng.dirichlet(np.ones(c))
            return p
        p, b1, b2 = profile(), profile(), profile()
        s1 = ns.Search('kuhn13', 'procedural', 'd2', 'profile', blueprint=b1)
        s2 = ns.Search('kuhn13', 'procedural', 'd2', 'profile', blueprint=b2)
        active = np.asarray(s1.info()['active'], bool)
        compatible = np.asarray(s1.info()['compatible'], bool) & active
        changed = active & ~compatible
        self.assertTrue(compatible.any() and changed.any())
        brute = [ns.brute_counterfactual_values('kuhn13', p, s) for s in (0, 1)]
        moved = 0.
        for s in (0, 1):
            _, q1 = s1.seat_backup(p, s)
            _, q2 = s2.seat_backup(p, s)
            mine = np.asarray(info['seats']) == s
            self.assertTrue(np.array_equal(q1[compatible & mine], q2[compatible & mine]), s)
            self.assertLess(np.abs(q1[compatible & mine] - brute[s][compatible & mine]).max(initial=0.), 1e-12)
            moved = max(moved, np.abs(q1[changed & mine] - q2[changed & mine]).max(initial=0.))
        self.assertGreater(moved, 1e-3)

    def test_compatible_rows_can_sit_below_changed_ancestors(self):
        # Leduc d1 deepened at its first boundary state five times (observations 1, 2, 3, 4, 5): compatible rows whose
        # own parent row is active but changed exist (in Kuhn13 d2 every compatible row is a first decision)
        info = ns.game_info('leduc')
        parents = np.asarray(info['parents'])
        horizon = [int(b['observation']) for b in ns.Search('leduc', 'procedural', 'd1', 'profile').info()['boundary']]
        for _ in range(5):
            horizon = list(ns.deepen_at('leduc', horizon, horizon[0]))
        s = ns.Search('leduc', 'procedural', horizon, 'profile')
        active = np.asarray(s.info()['active'], bool)
        compatible = np.asarray(s.info()['compatible'], bool) & active
        below_changed = [i for i in np.flatnonzero(compatible)
                         if parents[i, 0] >= 0 and active[parents[i, 0]] and not compatible[parents[i, 0]]]
        self.assertTrue(below_changed)


if __name__ == '__main__':
    unittest.main()
