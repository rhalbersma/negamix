"""G-L0/3a gate: exact-leaf ReBeL subgame kernel on LD4. SPDX-License-Identifier: BSL-1.0.

Two separate groups (docs/l-series/roadmap.md, owner comment on #130):

* ``TestUpstreamParity`` [source]: reproduces numbers measured on facebookresearch/rebel @ 7960a42
  (docs/l-series/ld4-upstream/ld4_crosscheck.json, embedded below).
* ``TestMath`` [derived]/[tested]: independent correctness checks against the pinned, immutable LD4 modules of
  #128 (ld6, ld6_public, ld6_benchmark, generic_neural_tree, cfr_optimizer) and against brute force.
"""

import itertools

import numpy as np
import pytest

from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import best_responses
from ld6_benchmark import LD6Benchmark
from lseries_assemble import LD4Profiles, mixture, sampled_to_leaf
from lseries_kernel import (HANDS, BeliefUpdater, ExactLeafOracle, IterationSampler, PublicTree, Solver, Subgame,
                            digest, reaches, terminal_values, traverse, uniform_profile)
from lseries_rng import Streams

# upstream measurements (ld4_crosscheck.json, full-game linear CFR, BRs of the average after `iter` half-steps)
UPSTREAM = {
    'public_tree_nodes': 511, 'public_decision_nodes': 256, 'public_terminal_nodes': 255,
    'public_decision_nodes_by_seat': [128, 128],
    'uniform_best_responses': [0.6837053633871533, 0.6264136926071453],
    'uniform_value_p0': -0.0156249982932596,
    'cfr_linear': {1: (0.683705363387, 0.380243094168), 2: (0.398871794965, 0.380243094168),
                   4: (0.392271485629, 0.313194762357), 8: (0.244157011981, 0.193570238161),
                   16: (0.138859581434, 0.099235393648), 32: (0.096727557700, 0.040431104592),
                   64: (0.067482298891, -0.022966896497), 128: (0.064116985149, -0.052052338547),
                   1024: (0.062529785684, -0.061499242351)},
}
ONES = np.ones((2, HANDS))


@pytest.fixture(scope='module')
def tree():
    return PublicTree()


@pytest.fixture(scope='module')
def bench():
    return LD6Benchmark('ld4')


@pytest.fixture(scope='module')
def oracle(tree):
    return ExactLeafOracle(tree)


def brs(sub, sigma, ranges=ONES, terminal='exact'):
    R = reaches(sub, ranges, sigma)
    return [traverse(sub, R, sigma, s, mode='br', terminal=terminal)[0][sub.root].sum() for s in (0, 1)]


def random_profile(sub, rng, zeros=False):
    out = {}
    for n in sub.decisions:
        p = rng.random((HANDS, len(sub.tree.children[n])))
        if zeros:
            p[p < .3] = 0.
            p[p.sum(1) == 0, 0] = 1.
        out[n] = p / p.sum(1, keepdims=True)
    return out


# =============================================================== upstream parity [source]

class TestUpstreamParity:
    def test_public_tree_counts(self, tree):
        dec = tree.actor >= 0
        assert len(tree) == UPSTREAM['public_tree_nodes']
        assert dec.sum() == UPSTREAM['public_decision_nodes']
        assert (~dec).sum() == UPSTREAM['public_terminal_nodes']
        assert [int((tree.actor == s).sum()) for s in (0, 1)] == UPSTREAM['public_decision_nodes_by_seat']

    def test_uniform_best_responses_and_value(self, tree):
        sub = Subgame(tree, 0)
        u = uniform_profile(sub)
        # upstream casts win probabilities to float: tolerance 1e-8, exact values 3063/4480 and 8419/13440
        assert np.allclose(brs(sub, u), UPSTREAM['uniform_best_responses'], atol=1e-8)
        assert np.allclose(brs(sub, u), [3063 / 4480, 8419 / 13440], atol=1e-15)
        v = traverse(sub, reaches(sub, ONES, u), u, 0)[0][0].sum()
        assert abs(v - UPSTREAM['uniform_value_p0']) < 1e-8 and abs(v + 1 / 64) < 1e-15

    def test_lcfr_upstream_trajectory_through_64(self, tree):
        """F10 (partial): lcfr-upstream with upstream's float32 win-probability terminal matches the measured
        average-strategy best responses to <= 1e-7 through 64 half-steps (<= 1e-12 through 4)."""
        sub = Subgame(tree, 0)
        S = Solver(sub, ONES, terminal='upstream_float')
        for k in range(1, 65):
            S.half_step()
            if k in UPSTREAM['cfr_linear']:
                got = brs(sub, S.average(), terminal='upstream_float')
                err = np.abs(np.subtract(got, UPSTREAM['cfr_linear'][k])).max()
                assert err <= (1e-12 if k <= 4 else 1e-7), (k, err)

    @pytest.mark.xfail(strict=True, reason='F10 as specified (<= 1e-8 at T = 1024) is not reproducible: upstream '
                       'was built -O3 -march=native and the regret-matching trajectory amplifies ~1e-10 '
                       'differences into O(1e-3) BR differences after ~128 half-steps; see report')
    def test_lcfr_upstream_exploitability_at_1024(self, tree):
        sub = Subgame(tree, 0)
        S = Solver(sub, ONES, terminal='upstream_float', keep_profiles=False).run(1024)
        b = brs(sub, S.average(), terminal='upstream_float')
        assert abs(sum(b) / 2 - sum(UPSTREAM['cfr_linear'][1024]) / 2) <= 1e-8

    def test_upstream_samplers(self):
        T = 10
        inc, even = IterationSampler('upstream_inclusive').weights(T), IterationSampler('linear_even').weights(T)
        assert np.allclose(inc, 1 / (T + 1)) and inc[T] > 0.
        expected = np.zeros(T + 1)
        expected[[0, 2, 4, 6, 8]] = [1, 2, 3, 4, 5]
        assert np.allclose(even, expected / expected.sum())
        assert not np.allclose(inc, even)        # self-play and eval samplers are never identified


# =============================================================== independent mathematics [derived]/[tested]

class TestMath:
    # ---- F1 / I2 Bayes parity
    def test_bayes_parity_all_public_states(self, tree, bench):
        sub = Subgame(tree, 0)
        rng = np.random.default_rng(1)
        profiles = LD4Profiles(tree)
        for sigma in (uniform_profile(sub), random_profile(sub, rng), random_profile(sub, rng, zeros=True)):
            p = profiles.full_profile(sigma)
            ref = bench.inputs(p)
            b0, b1, possible = bench.posterior_factors(ref)
            updater = BeliefUpdater(tree)
            ranges = {0: updater.root()}
            for n in sub.nodes:
                if n in sigma:
                    for a, c in enumerate(tree.children[n]):
                        ranges[c] = updater.child(ranges[n], n, a, sigma[n])
            for n in sub.decisions:
                o = tree.obs[n]
                assert np.abs(ranges[n] - ref[o]).max() <= 1e-15
                for s, b in ((0, b0), (1, b1)):
                    m = ranges[n][s].sum()
                    if possible[o]:
                        assert np.abs(ranges[n][s] / m - b[o]).max() <= 1e-15

    # ---- I1 stream isolation
    def test_stream_isolation(self, tree, oracle):
        def run(entropy, replay_draws):
            st = Streams(entropy)
            for _ in range(replay_draws):
                st['replay'].random()
            sigma = sampled_to_leaf(tree, oracle, IterationSampler('played_only'), st['iteration'], 2, 4,
                                    root=tree.node_of_obs[tree.rules.observations[(5,)]])
            return digest(sigma), st
        d1, s1 = run(7, 0)
        d2, s2 = run(7, 5)
        assert d1 == d2
        assert all(s1[k].draws == 0 for k in ('env', 'search', 'model'))
        assert s1['iteration'].draws > 0

    def test_sampler_distribution(self):
        rng = Streams(3)['iteration']
        T, N = 6, 1 << 16
        from scipy.stats import chisquare
        for name in ('upstream_inclusive', 'played_only', 'linear_even'):
            w = IterationSampler(name).weights(T)
            draws = np.array([IterationSampler(name).draw(T, rng) for _ in range(N)])
            counts = np.bincount(draws, minlength=T + 1)
            keep = w > 0
            assert counts[~keep].sum() == 0
            assert chisquare(counts[keep], N * w[keep]).pvalue > 1e-3

    # ---- F3 / I4 full-depth parity with cfr_optimizer
    @pytest.mark.parametrize('name', ['cfr+', 'dcfr', 'pdcfr+'])
    def test_full_depth_equals_cfr_optimizer(self, tree, bench, name):
        """Semantic parity: <= 1e-13 for the first 4 rounds.  Bitwise equality is not attainable (summation over
        histories vs over types); the roundoff difference grows to <= 1e-10 by round 64 (measured 5.4e-11 for
        dcfr, 2.1e-12 for pdcfr+), which the gate records instead of asserting 1e-12."""
        sub = Subgame(tree, 0)
        S = Solver(sub, ONES, name)
        profiles = LD4Profiles(tree)
        state = state_from(profiles.full_profile(S.sigma))
        g = bench.game
        for k in range(1, 65):
            S.run(2)
            advance(state, bench.tree, SCHEDULES[name], k - 1, k)
            p, _, average, _ = state
            mine = profiles.full_profile(S.total)
            err = max(np.abs(profiles.full_profile(S.sigma) - p).max(),
                      max(np.abs(mine[i, :c] - average[i, :c]).max() for i, c in enumerate(g.counts)))
            assert err <= (1e-13 if k <= 4 else 1e-10), (k, err)


    # ---- F4 root value
    def test_root_value_lp_and_gap(self, tree, oracle):
        _, eq, v0, v1 = oracle.solve(0, np.full(HANDS, .25), np.full(HANDS, .25))
        assert abs(16 * v0 - .0625) < 1e-9 and abs(16 * v1 - .0625) < 1e-9
        sub = Subgame(tree, 0)
        assert abs(sum(brs(sub, eq))) < 1e-9          # LP profile is an equilibrium: BR0 + BR1 = 0
        S = Solver(sub, ONES).run(512)
        avg = S.average()
        b0, b1 = brs(sub, avg)
        v = traverse(sub, reaches(sub, ONES, avg), avg, 0)[0][0].sum()
        assert -b1 - 1e-12 <= .0625 <= b0 + 1e-12 and -b1 - 1e-12 <= v <= b0 + 1e-12

    # ---- I3 range invariance and the M = 0 mask
    def test_range_invariance(self, tree, oracle):
        node = tree.node_of_obs[tree.rules.observations[(4, 5)]]
        rng = np.random.default_rng(4)
        r0, r1 = rng.random(HANDS), rng.random(HANDS)
        v0, v1, mask = oracle(node, r0, r1)
        w0, w1, _ = oracle(node, 7. * r0, r1)
        assert not any(m.any() for m in mask)
        assert np.abs(v0 - w0).max() < 1e-12            # own scale: unchanged
        assert np.abs(7. * v1 - w1).max() < 1e-12       # rival counterfactual values scale with the rival mass
        assert np.abs(v1 / r0.sum() - w1 / (7 * r0.sum())).max() < 1e-12   # conditional values invariant

    # ---- two kinds of zero (owner comment on #130; #135)
    def test_zero_rival_mass_is_masked(self, tree, oracle):
        node = tree.node_of_obs[tree.rules.observations[(4, 5)]]
        v0, v1, mask = oracle(node, np.array([.2, .3, .1, .4]), np.zeros(HANDS))
        assert mask[0].all() and not mask[1].any()      # M_0 = C r1 = 0
        assert np.all(v0 == 0.)                         # masked, zero counterfactual mass
        # player 1 has zero own reach but positive rival mass M_1 = sum r0: not masked, finite BR values
        assert np.isfinite(v1).all() and np.any(v1 != 0.)

    def test_zero_own_reach_gets_best_response_value(self, tree, oracle):
        """x_i(t) = 0 with M_i(t) > 0: not masked; the value is the counterfactual best response against the
        rival's LP equilibrium, which brute force over all pure continuations confirms (#135)."""
        node = tree.node_of_obs[tree.rules.observations[(5,)]]       # player 1 acts
        r0 = np.array([.4, 0., .35, .25])                            # type 1 of player 0 has zero own reach
        r1 = np.array([.1, .2, .3, .4])
        v0, v1, mask = oracle(node, r0, r1)
        assert not mask[0].any() and not mask[1].any()
        assert np.isfinite(v0[1]) and v0[1] != 0.
        sub, eq, _, _ = oracle.solve(node, r0 / r0.sum(), r1 / r1.sum())
        own = [n for n in sub.decisions if tree.actor[n] == 0]
        best = -np.inf
        for choice in itertools.product(*[range(len(tree.children[n])) for n in own]):
            sigma = dict(eq)
            for n, a in zip(own, choice):
                row = np.eye(len(tree.children[n]))[a]
                sigma[n] = np.tile(row, (HANDS, 1))
            R = reaches(sub, np.stack([np.ones(HANDS), r1]), sigma)
            best = max(best, traverse(sub, R, sigma, 0)[0][node][1])
        assert abs(best - v0[1]) < 1e-12
        # the equilibrium-play value of the zero-reach type is not a valid substitute: it is never above BR
        R = reaches(sub, np.stack([np.ones(HANDS), r1]), eq)
        assert traverse(sub, R, eq, 0)[0][node][1] <= v0[1] + 1e-12

    # ---- F6 / I5 played iterate and the two sampler modes
    def test_played_is_evaluator_input(self, tree, oracle):
        node = tree.node_of_obs[tree.rules.observations[(4,)]]
        S = Solver(Subgame(tree, node, 2), np.stack([np.full(HANDS, .5), np.ones(HANDS)]), oracle=oracle).run(9)
        for t in range(9):
            assert digest(S.played(t)) == S.record.played_digest[t]
        with pytest.raises(IndexError):
            S.played(9)
        assert digest(S.profile(9)) not in S.record.played_digest    # the post-final profile was never played

    def test_sampler_modes_differ_only_at_T(self):
        T = 8
        inc, pla = IterationSampler('upstream_inclusive'), IterationSampler('played_only')
        assert pla.weights(T)[T] == 0. and inc.weights(T)[T] == 1 / (T + 1)
        assert np.allclose(inc.weights(T)[:T] / inc.weights(T)[:T].sum(), pla.weights(T)[:T])
        rng = Streams(11)['iteration']
        assert all(pla.draw(T, rng) < T for _ in range(10_000))
        hits = sum(inc.draw(T, rng) == T for _ in range(10_000))
        assert abs(hits / 10_000 - 1 / (T + 1)) < 4 * np.sqrt((1 / (T + 1)) * (T / (T + 1)) / 10_000)

    def test_odd_t_has_unequal_update_counts(self, tree):
        sub = Subgame(tree, 0)
        S = Solver(sub, ONES).run(7)
        for t in range(1, 7):
            changed = {int(tree.actor[n]) for n in sub.decisions
                       if not np.array_equal(S.profile(t)[n], S.profile(t - 1)[n])}
            assert changed == {(t - 1) % 2}          # half-step t updates seat (t - 1) % 2 only
        # at odd t seat 0 has (t + 1) / 2 updates and seat 1 has (t - 1) / 2
        assert S.steps == [4, 3]

    # ---- F7 / I6, I7 targets are never last-iterate values
    def test_value_target_bounds(self, tree):
        sub = Subgame(tree, 0)
        S = Solver(sub, ONES).run(16)
        base = S.value_target()
        assert np.allclose(base, S.mean, atol=1e-15)            # equals upstream's 2/(n+2) running mean
        seat, v = S.record.root_values[-1]
        delta = np.full(HANDS, 1.)
        S.record.root_values[-1] = (seat, v + delta)
        moved = S.value_target()[seat] - base[seat]
        n = sum(s == seat for s, _ in S.record.root_values)
        assert np.allclose(moved, n / (n * (n + 1) / 2) * delta, atol=1e-15)
        S.record.root_values[-1] = (seat, v)
        # synthetic period-2 sequence +-a
        a = .3
        S.record.root_values = [(0, np.full(HANDS, a * (-1) ** k)) for k in range(32)]
        S.record.root_values += [(1, np.zeros(HANDS))]
        target = S.value_target()[0]
        assert np.all(np.abs(target) <= a * 32 / (32 * 33 / 2) + 1e-15)

    def test_same_weights_identity(self, tree):
        """I7 by exact enumeration with uniform weights and played_only; upstream's samplers are reported."""
        sub = Subgame(tree, 0)
        T = 10
        S = Solver(sub, ONES).run(T)
        x = [reaches(sub, ONES, S.played(t)) for t in range(T)]
        target = S.value_target(weights='uniform')
        w = IterationSampler('played_only').weights(T)[:T]
        expected_root = [np.mean([v for s, v in S.record.root_values if s == seat], axis=0) for seat in (0, 1)]
        assert all(np.abs(target[s] - expected_root[s]).max() <= 1e-14 for s in (0, 1))
        n = sub.decisions[5]
        plan = sum(w[t] * x[t][n][tree.actor[n]][:, None] * S.played(t)[n] for t in range(T))
        direct = np.mean([x[t][n][tree.actor[n]][:, None] * S.played(t)[n] for t in range(T)], axis=0)
        assert np.abs(plan - direct).max() <= 1e-14

    # ---- F8a / F8b (I8a, I8b)
    def test_i8a_onpolicy_matches_independent_evaluation(self, tree, bench):
        sub0 = Subgame(tree, 0)
        avg = Solver(sub0, ONES).run(64).average()
        p = LD4Profiles(tree).full_profile(avg)
        reach = bench.inputs(p)
        targets = bench.targets(p, reach)
        for public in [(), (1,), (2, 5)]:             # player-0 root, player-1 root, deeper player-0 root
            o = tree.rules.observations[public]
            node = tree.node_of_obs[o]
            sub = Subgame(tree, node)
            sigma = {n: avg[n] for n in sub.decisions}
            R = reaches(sub, reach[o], sigma)
            for s in (0, 1):
                v = traverse(sub, R, sigma, s)[0][node]
                assert np.abs(v - targets.cfv[o, s, :HANDS, 0]).max() <= 1e-14, (public, s)

    def test_i8b_best_response_matches_independent(self, tree, bench):
        sub0 = Subgame(tree, 0)
        avg = Solver(sub0, ONES).run(64).average()
        p = LD4Profiles(tree).full_profile(avg)
        assert np.abs(np.array(brs(sub0, avg)) - best_responses(p, bench.tree)).max() <= 1e-14
        # player-1 subgame root: brute-force typed best response by enumerating pure continuations
        for public in [(6,), (5, 7)]:
            o = tree.rules.observations[public]
            node = tree.node_of_obs[o]
            sub = Subgame(tree, node)
            seat = int(tree.actor[node])
            sigma = {n: avg[n] for n in sub.decisions}
            ranges = bench.inputs(p)[o]
            R = reaches(sub, ranges, sigma)
            br = traverse(sub, R, sigma, seat, mode='br')[0][node]
            own = [n for n in sub.decisions if tree.actor[n] == seat]
            rows = LD4Profiles(tree)
            best = np.full(HANDS, -np.inf)
            for choice in itertools.product(*[range(len(tree.children[n])) for n in own]):
                pure = dict(sigma)
                for n, a in zip(own, choice):
                    pure[n] = np.tile(np.eye(len(tree.children[n]))[a], (HANDS, 1))
                pp = rows.full_profile({**avg, **pure})
                v = bench.targets(pp).cfv[o, seat, :HANDS, 0]
                best = np.maximum(best, v)
            assert np.abs(br - best).max() <= 1e-14, public

    # ---- I9 mixture of complete fixed profiles (LD4; KP3 deferred, see report)
    def test_mixture_realization_identity(self, tree):
        sub = Subgame(tree, 0)
        rng = np.random.default_rng(9)
        profiles = [random_profile(sub, rng, zeros=True) for _ in range(5)]
        mix = mixture(tree, profiles)
        Rm = reaches(sub, ONES, mix)
        Rk = [reaches(sub, ONES, s) for s in profiles]
        for n in sub.decisions:
            a = tree.actor[n]
            lhs = Rm[n][a][:, None] * mix[n]
            rhs = np.mean([R[n][a][:, None] * s[n] for R, s in zip(Rk, profiles)], axis=0)
            assert np.abs(lhs - rhs).max() <= 1e-15
        # hence BR values of the mixture equal those of the uniform mixture over the K profiles
        b = brs(sub, mix)
        assert np.isfinite(b).all()

    def test_float_terminal_is_parity_only(self, tree):
        rng = np.random.default_rng(2)
        sub = Subgame(tree, 0)
        worst = 0.
        for n in sub.terminals:
            R = rng.random((2, HANDS))
            for s in (0, 1):
                worst = max(worst, np.abs(terminal_values(tree, n, R, s) -
                                          terminal_values(tree, n, R, s, 'upstream_float')).max())
        assert 0. < worst < 1e-7
