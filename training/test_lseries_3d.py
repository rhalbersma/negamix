"""G-L0/3d: trajectory-distribution audit, S1-RS numerical audit, L1 handoff fields.  SPDX-License-Identifier: BSL-1.0.

Bounded and deterministic (fixed seeds); about a minute single-threaded."""

import numpy as np
import pytest

from lseries_dataset import build, digest, trajectory, typed_minima
from lseries_kernel import ExactLeafOracle, PublicTree
from lseries_kp3 import KP3PublicTree
from lseries_s1audit import S1Audit
from lseries_trajectory import (SolveCache, chisquare, exact_generator, occupancy_closed, occupancy_enumerated,
                                occupancy_uniform_type, random_profile, sample_terminals, signature)


@pytest.fixture(scope='module')
def kp3():
    return KP3PublicTree()


@pytest.fixture(scope='module')
def ld4():
    return PublicTree()


# ---------------------------------------------------------------- Part A

@pytest.mark.parametrize('game', ['kp3', 'ld4'])
def test_occupancy_closed_form_equals_deal_enumeration(game, kp3, ld4):
    tree = kp3 if game == 'kp3' else ld4
    prof = random_profile(tree, np.random.default_rng(1), .3)
    Pc, R = occupancy_closed(tree, prof)
    Pe, post = occupancy_enumerated(tree, prof)
    assert np.abs(Pc - Pe).max() < 1e-15
    assert abs(Pc[tree.actor < 0].sum() - 1.) < 1e-14
    # the deal posterior at every node is the Bayes PBS posterior C * outer(r0, r1) / P(n)
    for n in range(len(tree.actor)):
        if Pc[n] > 0:
            assert np.abs(post[n] - tree.chance * np.outer(R[n][0], R[n][1])).max() < 1e-15


@pytest.mark.parametrize('game', ['kp3', 'ld4'])
def test_persistent_sampler_is_selfplay_and_uniform_type_is_not(game, kp3, ld4):
    tree = kp3 if game == 'kp3' else ld4
    term = tree.actor < 0
    prof = random_profile(tree, np.random.default_rng(1), 0.)
    Pc, _ = occupancy_closed(tree, prof)
    Pe, post = occupancy_enumerated(tree, prof)
    tp, vp = sample_terminals(tree, prof, 1 << 14, np.random.default_rng(2), 'persistent')
    assert chisquare(tp[term], Pc[term])['p'] > 1e-3
    dec = ~term
    assert chisquare(vp[dec].ravel(), post[dec].ravel() / post[dec].sum())['p'] > 1e-3
    tu, _ = sample_terminals(tree, prof, 1 << 14, np.random.default_rng(3), 'uniform_type')
    Pu = occupancy_uniform_type(tree, prof)
    assert chisquare(tu[term], Pu[term])['p'] > 1e-3            # the legacy sampler matches ITS OWN law ...
    assert chisquare(tu[term], Pc[term])['p'] < 1e-12           # ... which is not self-play
    assert .5 * np.abs(Pu[term] - Pc[term]).sum() > .01


def test_uniform_type_enters_zero_probability_public_states(ld4):
    prof = random_profile(ld4, np.random.default_rng(1), .3)
    Pc, _ = occupancy_closed(ld4, prof)
    Pu = occupancy_uniform_type(ld4, prof)
    zero = (Pc <= 0) & (ld4.actor < 0)
    assert zero.any() and Pu[zero].sum() > 1e-3
    tp, _ = sample_terminals(ld4, prof, 1 << 13, np.random.default_rng(4), 'persistent')
    assert tp[Pc <= 0].sum() == 0


def test_generator_exact_enumeration_kp3(kp3):
    cache = SolveCache(kp3, 2, 16, ExactLeafOracle(kp3))
    ex = {d: exact_generator(kp3, cache, d) for d in ('persistent', 'uniform_type')}
    for d in ex:
        assert abs(sum(ex[d].values()) - 1.) < 1e-12
    keys = set(ex['persistent']) | set(ex['uniform_type'])
    tv = .5 * sum(abs(ex['persistent'].get(k, 0.) - ex['uniform_type'].get(k, 0.)) for k in keys)
    assert tv > .02                                              # the v1 generator is not self-play on KP3
    for d in ex:
        cnt = {}
        for k in range(2048):
            path, _ = trajectory(kp3, k, 77, deal=d, cache=cache)
            s = signature(path)
            cnt[s] = cnt.get(s, 0) + 1
        ks = sorted(set(ex[d]) | set(cnt), key=str)
        assert chisquare([cnt.get(k, 0) for k in ks], [ex[d].get(k, 0.) for k in ks])['p'] > 1e-3


@pytest.mark.parametrize('game', ['kp3', 'ld4'])
def test_persistent_trajectories_have_no_empty_ranges(game, kp3, ld4):
    tree = kp3 if game == 'kp3' else ld4
    cache = SolveCache(tree, 2, 16, ExactLeafOracle(tree))
    for k in range(64 if game == 'kp3' else 8):
        path, st = trajectory(tree, k, 99, deal='persistent', cache=cache, max_subgames=None if game == 'kp3' else 2)
        for node, r in path:
            assert r[0].sum() > 0 and r[1].sum() > 0
            assert r[0] @ tree.chance @ r[1] > 0                     # positive self-play probability


def test_v1_archival_hash_and_v2_schema(kp3):
    a, m = build('kp3', 8, entropy=20261209, deal='uniform_type')
    assert m['schema'] == 'lseries-pbs-values/v1'
    assert digest(a, m) == 'a13b3d95d9c833a025a9850cb1d736e144bc371bfdad45f7c2a21762e9806944'
    a2, m2 = build('kp3', 4, entropy=5)
    b2, n2 = build('kp3', 4, entropy=5)
    assert m2['schema'] == 'lseries-pbs-values/v2' and digest(a2, m2) == digest(b2, n2)
    assert 'persistent' in m2['trajectory_sampler'] and m2['selector']['status'] == 'provisional'
    # empty range / zero rival mass: masked, value 0; own-zero types keep rival-mass masks
    assert np.array_equal(a2['mask'], a2['mass'] > 0)
    zr = a2['category'] == 'zero_rival_mass'
    assert a2['empty_range'][zr].any() and np.all(a2['values'][~a2['mask']] == 0.)
    off = a2['own_zero'] & (a2['mass'] > 0)
    assert off.any() and a2['mask'][off].all()
    # Part C fields: single-equilibrium realizability recorded; typed minima below the selected values
    assert a2['jointly_realizable'].all() and a2['joint_residual'].max() < 1e-12
    ex = a2['selection_excess'][a2['mask']]
    assert np.nanmin(ex) > -1e-9


# ---------------------------------------------------------------- Part C

def test_kp3_root_reached_kink_and_coordinatewise_minima_not_joint(kp3):
    o = ExactLeafOracle(kp3)
    b = np.ones(3) / 3
    mins, gap = typed_minima(o, 0, b, b, 1, joint=np.ones(3, bool))
    v = o(0, np.ones(3), np.ones(3))[1] / 3
    # seat 1's reached types Q and K are not unique (#142 EQ2 kink at positive reach)
    assert v[1] - mins[1] > 1e-3          # Q: selected at the max end of its interval [-1/27, 0]
    # and their coordinate-wise minima are not attained by one equilibrium
    assert gap > 1e-3
    # seat 0: unique; minima equal the selected values and are jointly attained
    mins0, gap0 = typed_minima(o, 0, b, b, 0, joint=np.ones(3, bool))
    assert np.abs(o(0, np.ones(3), np.ones(3))[0] / 3 - mins0).max() < 1e-7 and abs(gap0) < 1e-7


# ---------------------------------------------------------------- Part B

@pytest.mark.parametrize('label,node,horizon,ranges', [
    ('root, 1e-80 and zero seat0 types', 0, 2, [[1, 1e-80, 0], [1, 1, 1]]),
    ('P1 root, zero seat0, 1e-80 seat1', 1, 1, [[1, 0, 1], [1e-80, 1, 1]]),
])
@pytest.mark.parametrize('leaf', ['br', 'onpolicy'])
@pytest.mark.parametrize('zero', [0., 1e-9])
def test_s1rs_audit_kp3(kp3, label, node, horizon, ranges, leaf, zero):
    a = S1Audit(kp3, node, horizon, np.array(ranges, float), 32, zero=zero, leaf=leaf)
    rep = a.report()
    assert rep['holds_full']
    assert {g['seat'] for g in rep['gadgets']} == {0, 1}
    # the D term is measured and weighted by own range: floor-level gaps contribute at floor level
    assert rep['D_cum_over_W'] < 1e-60
    if zero > 0:
        assert rep['max_lemma_r1'] < 1e-12 and rep['eps_lp'] == 0. and rep['max_gadget_violation'] < 1e-12
    if leaf == 'br':                       # G-L0/3c variant: gadget feasible, zero slack verified independently
        assert rep['eps_lp'] == 0. and rep['max_gadget_violation'] < 1e-12


def test_s1rs_adversarial_vbar_lowered(kp3):
    a = S1Audit(kp3, 0, 2, np.ones((2, 3)), 32)
    leaf = a.sub.leaves[0]
    a.Vbar[leaf][1, 0] -= 0.05 * a.W
    _, eps, E, rows = a.audit_s1rs()
    g = [x for x in rows if x['leaf'] == leaf and x['seat'] == 0][0]
    assert g['eps_lp'] > 0 and g['max_violation'] > 1e-3 and g['max_violation'] <= g['eps_lp'] + 1e-9
    assert E > 0
