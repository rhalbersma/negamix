"""G-L0/3b closure fixtures: KP3 belief parity, exact KP3 assembler mixture, #137 completion, equilibrium
multiplicity. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import pytest

from belief_bootstrap_game import Benchmark
from lseries_assemble import enumerate_to_leaf, mixture, sampled_to_leaf
from lseries_closure import complete, completion_study, cf_regret, type_value_range
from lseries_kernel import (BeliefUpdater, ExactLeafOracle, IterationSampler, PublicTree, Solver, Subgame, digest,
                            reaches, traverse, uniform_profile)
from lseries_kp3 import KP3PublicTree
from lseries_rng import Streams


@pytest.fixture(scope='module')
def kp():
    return KP3PublicTree()


@pytest.fixture(scope='module')
def kbench():
    return Benchmark('kuhn')


def kp_profile(kp, kbench, sigma):
    g = kbench.game
    p = np.zeros((len(g.groups), kbench.width))
    row = {(int(o), int(c)): i for i, (o, c) in enumerate(g.groups)}
    for n, s in sigma.items():
        for h in range(3):
            p[row[(int(kp.obs[n]), h)], :s.shape[1]] = s[h]
    return p


def profiles(sub, rng):
    out = [uniform_profile(sub)]
    for zeros in (False, True):
        sigma = {}
        for n in sub.decisions:
            p = rng.random((3, len(sub.tree.children[n])))
            if zeros:
                p[p < .4] = 0.
                p[p.sum(1) == 0, 0] = 1.
            sigma[n] = p / p.sum(1, keepdims=True)
        out.append(sigma)
    return out


def test_kp3_tree_matches_pinned_game(kp, kbench):
    assert kp.hands == 3 and len(kp.node_of_obs) == 4
    assert np.allclose(kp.chance, (1 - np.eye(3)) / 6, atol=1e-16)
    _, _, v0, v1 = ExactLeafOracle(kp).solve(0, np.ones(3) / 3, np.ones(3) / 3)
    assert abs(9 * v0 + 1 / 18) < 1e-12 and abs(9 * v1 + 1 / 18) < 1e-12        # Kuhn value -1/18


def test_kp3_bayes_parity(kp, kbench):
    """F1 (I2) on KP3: raw own reach and the joint posterior (joint, not factored) to <= 1e-15."""
    sub = Subgame(kp, 0)
    for sigma in profiles(sub, np.random.default_rng(1)):
        p = kp_profile(kp, kbench, sigma)
        ref = kbench.inputs(p)
        joint, total = kbench.posterior(ref)
        up = BeliefUpdater(kp)
        r = {0: up.root()}
        for n in sub.nodes:
            if n in sigma:
                for a, c in enumerate(kp.children[n]):
                    r[c] = up.child(r[n], n, a, sigma[n])
        for n in sub.decisions:
            o = kp.obs[n]
            assert np.abs(r[n] - ref[o]).max() <= 1e-15
            mass = kp.chance * np.outer(r[n][0], r[n][1])
            assert abs(mass.sum() - total[o]) <= 1e-15
            if total[o] > 0:      # declared zero-mass rule: the pinned module falls back to the prior; ours masks
                assert np.abs(mass.ravel() / mass.sum() - joint[o]).max() <= 1e-15


@pytest.mark.parametrize('name', ['upstream_inclusive', 'played_only', 'linear_even'])
def test_kp3_assembler_equals_enumeration(kp, name):
    """F8 (I9) on KP3: the exact distribution of sampled to-leaf profiles; its weighted mixture realization plan
    equals the explicit enumeration sum_c P(c) x_c sigma_c, and Monte Carlo assembler draws match it."""
    oracle, sampler, T = ExactLeafOracle(kp), IterationSampler(name), 4
    dist = enumerate_to_leaf(kp, oracle, sampler, 1, T)
    probs = np.array([p for p, _ in dist])
    assert abs(probs.sum() - 1.) < 1e-14
    sub = Subgame(kp, 0)
    ones = np.ones((2, 3))
    mix = mixture(kp, [s for _, s in dist], weights=probs)
    Rm = reaches(sub, ones, mix)
    Rk = [reaches(sub, ones, s) for _, s in dist]
    for n in sub.decisions:
        a = kp.actor[n]
        explicit = sum(p * R[n][a][:, None] * s[n] for p, R, (_, s) in zip(probs, Rk, dist))
        assert np.abs(Rm[n][a][:, None] * mix[n] - explicit).max() <= 1e-13   # roundoff over <= 625 terms
    # Monte Carlo: digest frequencies of the assembler against the exact distribution
    exact = {}
    for p, s in dist:
        exact[digest(s)] = exact.get(digest(s), 0.) + p
    rng = Streams(17)['iteration']
    N = 3000
    counts = {}
    for _ in range(N):
        d = digest(sampled_to_leaf(kp, oracle, sampler, rng, 1, T))
        counts[d] = counts.get(d, 0) + 1
    assert set(counts) <= set(exact)
    from scipy.stats import chisquare
    keys = sorted(exact)
    obs = np.array([counts.get(k, 0) for k in keys])
    expct = np.array([exact[k] for k in keys]) * N
    assert chisquare(obs, expct).pvalue > 1e-3


@pytest.mark.parametrize('game', ['ld4', 'kp3'])
def test_completion_c1_properties(game):
    """#137 Proposition C1 on the L-series leaf LP, including nested zero-own-reach sets (LD4)."""
    tree = PublicTree() if game == 'ld4' else KP3PublicTree()
    oracle = ExactLeafOracle(tree)
    rng = np.random.default_rng(3)
    pbs = []
    nodes = list(tree.node_of_obs.values())
    for k in range(12 if game == 'ld4' else 24):
        node = nodes[(k * 37) % len(nodes)]
        if game == 'ld4' and tree.depth[node] < 2:
            node = tree.children[tree.children[node][0]][0] if tree.actor[tree.children[tree.children[node][0]][0]] >= 0 else node
        r = rng.random((2, tree.hands))
        r[rng.random((2, tree.hands)) < .35] = 0.
        r[:, 0] = np.maximum(r[:, 0], .1)
        pbs.append((node, r))
    rows = completion_study(tree, oracle, pbs)
    for x in rows:
        assert x['worst_cf_regret_after'] <= 1e-12
        assert x['realization_change'] == 0. and x['order_dependence'] == 0. and x['second_pass_change'] == 0.
        assert x['value_change'] <= 1e-15
        assert x['oracle_vs_completed_onpolicy'] <= 1e-12      # Lemma R1: oracle BR values = completed values
    if game == 'ld4':
        assert sum(sum(x['nested_zero_sets']) for x in rows) > 0


def test_zero_reach_value_depends_on_rival_equilibrium():
    """Item 5 [tested]: at identical PBS inputs, rival equilibria differ only off the own support; reached types'
    values are unique (up to the 1e-9 equilibrium tolerance) while a zero-own-reach type's value varies."""
    tree = PublicTree()
    oracle = ExactLeafOracle(tree)
    node = tree.node_of_obs[tree.rules.observations[(5,)]]
    r0, r1 = np.array([.4, 0., .35, .25]), np.array([.1, .2, .3, .4])
    spreads = []
    for h in range(4):
        _, lo, hi = type_value_range(oracle, node, r0 / r0.sum(), r1 / r1.sum(), 0, h)
        spreads.append(hi - lo)
    assert max(spreads[0], spreads[2], spreads[3]) < 1e-7
    assert spreads[1] > 0.04                      # [-0.0625, -0.0125] per unit rival mass
    v0, _, _ = oracle(node, r0, r1)
    assert abs(v0[1] / r1.sum() + .0625) < 1e-12   # the oracle's selection is the minimum (most pessimistic) here
