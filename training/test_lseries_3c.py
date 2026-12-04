"""G-L0/3c regression fixtures: matched-build F10 and F2 chi-square. SPDX-License-Identifier: BSL-1.0."""

import json
import os

import numpy as np
import pytest

from lseries_kernel import PublicTree, Solver, Subgame, reaches, traverse

HERE = os.path.dirname(os.path.abspath(__file__))
F10 = os.path.join(HERE, '..', 'results', 'l-series', 'g-l0-3b', 'f10')


@pytest.mark.parametrize('config', ['c2_native_O3_nofma', 'c3_generic_O2_nofma'])
def test_f10_matched_nofma_build(config):
    """F10 matched-build regression [E -> tested]: unmodified upstream built with -ffp-contract=off
    (results/l-series/g-l0-3b/f10/BUILD.md) and the float-terminal kernel agree at every power-of-two checkpoint
    through T = 1024 to 1e-11 (the JSON prints 12 decimals; measured max 3.8e-13).  The original F10 spec
    (FMA build, 5.153e-4) stays a strict xfail in test_lseries_gate.py."""
    ref = {r['iter']: (r['br0'], r['br1'])
           for r in json.load(open(os.path.join(F10, f'{config}.json')))['cfr_linear_full_game']}
    tree = PublicTree()
    sub = Subgame(tree, 0)
    ones = np.ones((2, 4))
    S = Solver(sub, ones, terminal='upstream_float', keep_profiles=False)
    for k in range(1, 1025):
        S.half_step()
        if k in ref:
            a = S.average()
            R = reaches(sub, ones, a)
            got = [traverse(sub, R, a, s, mode='br', terminal='upstream_float')[0][0].sum() for s in (0, 1)]
            assert np.abs(np.subtract(got, ref[k])).max() <= 1e-11, k
    assert abs(sum(got) / 2 - 5.767353415e-4) < 1e-12


def test_f2_chisquare_2pow20_rollouts():
    """F2 (I1) as specified: 2**20 LD4 rollouts drawn from the env stream only; chi-square p > 1e-3."""
    from lseries_f2 import run
    out = run()
    assert out['passed'] and out['draws']['env'] > 0
    assert all(out['draws'][k] == 0 for k in ('iteration', 'search', 'replay', 'model'))


# ---------------------------------------------------------------- S1-RS deployment (#139 Theorem S1-RS)

def _s1rs_cases():
    from lseries_kp3 import KP3PublicTree
    ld = PublicTree()
    yield 'kp3-zero', KP3PublicTree(), 0, 1, np.array([[1., 0., 1.], [1., 1., 1.]]), 64
    yield 'ld4-zero-floor', ld, ld.node_of_obs[ld.rules.observations[(3,)]], 2, \
        np.array([[1., 0., 1., 1.], [1., 1., 1e-80, 1.]]), 16


@pytest.mark.parametrize('floor', [False, True])
@pytest.mark.parametrize('case', list(range(2)))
def test_s1rs_certificate_and_feasibility(case, floor):
    """Claims 1-2 of S1-RS [tested]: the averaged continuation is gadget-feasible (rival BR <= Vbar at every
    rival boundary type), the gadget LP is feasible with zero slack, and the re-solved deployment satisfies the
    explicit-accumulation certificate; Lemma R1 holds for the completed continuations."""
    from lseries_deploy import S1Run
    label, tree, node, H, r, T = list(_s1rs_cases())[case]
    run = S1Run(tree, node, H, r, T, floor=floor, zero=1e-9 if floor else 0.)
    cert = run.certificate()
    a = run.deploy_explicit()
    b, eps = run.deploy_s1rs()
    has_floor = bool(((r > 0) & (r < 1e-60)).any())
    if floor or not has_floor:
        assert run.max_lemma_r1 <= 1e-12
    else:
        # floor-level entry reach with exact-zero completion: C1's hypothesis fails (#140 sec. 4); recorded
        assert run.max_lemma_r1 > 1e-3
    assert eps <= 1e-9
    assert run.nashconv(a) <= cert + 1e-12
    assert run.nashconv(b) <= cert + 1e-12 + 2 * tree.hands * eps
    Ra = reaches(run.full, run.ranges, a)
    for leaf in run.sub.leaves:
        ls = Subgame(tree, leaf)
        for o in (0, 1):
            br = traverse(ls, Ra, a, o, mode='br')[0][leaf]
            assert np.all(br <= run.Vbar[leaf][o] / run.W + 1e-12), (label, leaf, o)
    m = run.memory()
    assert m['s1rs_floats'] < m['explicit_floats']


# ---------------------------------------------------------------- frozen dataset (L1 infrastructure)

def test_dataset_deterministic_and_masks():
    from lseries_dataset import build, digest
    a1, m1 = build('kp3', 3, entropy=5)
    a2, m2 = build('kp3', 3, entropy=5)
    assert digest(a1, m1) == digest(a2, m2)
    a3, m3 = build('kp3', 3, entropy=6)
    assert digest(a1, m1) != digest(a3, m3)
    # mask is the rival-mass rule only; own reach zero never masks a type with rival mass
    assert np.array_equal(a1['mask'], a1['mass'] > 0)
    off = a1['own_zero'] & (a1['mass'] > 0)
    assert off.any() and a1['mask'][off].all() and np.isfinite(a1['values'][off]).all()
    zr = a1['category'] == 'zero_rival_mass'
    assert zr.any() and (~a1['mask'][zr]).any()
    assert np.all(a1['values'][~a1['mask']] == 0.)
    # trajectories are disjoint between splits
    assert not set(a1['traj'][a1['split'] == 0]) & set(a1['traj'][a1['split'] == 1])
