# SPDX-License-Identifier: BSL-1.0
"""Fast tests of the generic LP13 calibration diagnostics."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from audit_lp13_common import (concentration, inheritance, observation_labels, own_reach, row_difficulty,
                               sequence_mixture, teacher_decomposition)
from closed_loop_graph import MaterializedBackend
from negamix_nnue import NegamixNNUE


def random_profile(game, rng):
    counts = game.game.counts
    p = rng.random((len(counts), game.width))
    p[np.arange(game.width)[None, :] >= counts[:, None]] = 0.
    return p/p.sum(1, keepdims=True)


@pytest.mark.parametrize('name', ['kuhn', 'lp3'])
def test_teacher_decomposition_is_exact(name):
    backend = MaterializedBackend(name)
    rng = np.random.default_rng(3)
    p, t = random_profile(backend.game, rng), random_profile(backend.game, rng)
    c, regret, anchor = teacher_decomposition(p, t, backend.game.tree)
    assert abs(anchor + c.sum() - backend.exploit(p)) < 1e-12
    assert (regret >= -1e-15).all()
    # The decomposition of the teacher against itself is empty.
    c_self, _, anchor_self = teacher_decomposition(t, t, backend.game.tree)
    assert np.abs(c_self).max() < 1e-15 and abs(anchor_self - backend.exploit(t)) < 1e-12


def test_sequence_mixture_mixes_realization_plans():
    backend = MaterializedBackend('lp3')
    tree = backend.game.tree
    rng = np.random.default_rng(5)
    a, b = random_profile(backend.game, rng), random_profile(backend.game, rng)
    m = sequence_mixture(a, b, .3, tree)
    plan = lambda s: own_reach(s, tree)[:, None]*s
    assert np.allclose(plan(m), .7*plan(a) + .3*plan(b), atol=1e-14)
    assert np.allclose(sequence_mixture(a, a, .5, tree), a)


def test_labels_rounds_and_pots():
    game = MaterializedBackend('lp3').game
    labels = observation_labels(game)
    assert len(labels) == len(game.seat)
    assert all((lab['board'] >= 0) == bool(lab['round']) for lab in labels)
    assert labels[0] == dict(round=0, board=-1, history='', pot=2)
    assert max(lab['pot'] for lab in labels) == 22     # 13 + 9 before the final call


def test_concentration_and_inheritance():
    out = concentration(np.array([4., 3., 2., 1., -1.]))
    assert out['n50'] == 2 and out['positive_total'] == 10.
    teacher = np.array([[1., 0.], [.5, .5]])
    previous = np.array([[0., 1.], [.5, .5]])
    student = np.array([[.75, .25], [.5, .5]])
    inh = inheritance(student, previous, teacher, np.array([1., 0.]), np.array([1., 1.]))
    assert inh['rows_moved'] == 1 and abs(inh['alpha_weighted'] - .25) < 1e-15 and inh['loss_share_moved'] == 1.


def test_row_difficulty_counts_mixed_rows():
    game = MaterializedBackend('kuhn').game
    counts = game.game.counts
    sigma = np.zeros((len(counts), game.width))
    sigma[:, 0] = 1.
    sigma[0, :2] = .5
    out = row_difficulty(game, sigma, weight=np.ones(len(counts)))
    assert abs(out['mixed_share'] - 1/len(counts)) < 1e-15 and out['near_deterministic_share'] == 1 - 1/len(counts)


def test_widening_preserves_function_and_moments():
    from audit_lp13_mechanism import widen
    game = MaterializedBackend('kuhn').game
    net = NegamixNNUE(len(game.features.vocabulary), game.channels, game.width, accumulator=8, width=4).double()
    net.initialize(1)
    full = torch.optim.Adam(net.parameters(), lr=1e-3)
    sparse = torch.optim.Adam([net.transform.weight], lr=1e-3)
    compat = torch.from_numpy(game.chance)
    mask = torch.from_numpy(np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1))
    legal = torch.from_numpy(game.legal)
    for opt in (full, sparse):
        opt.zero_grad()
        net(game.features, compat, mask, legal)['values'].square().sum().backward()
        opt.step()
    before = net(game.features, compat, mask, legal)
    run = SimpleNamespace(playing=net, fitter=SimpleNamespace(net=net, full=full, sparse=sparse))
    wide = widen(run, accumulator=16, width=8)
    after = wide(game.features, compat, mask, legal)
    for key in ('policy', 'values', 'joint'):
        assert torch.allclose(before[key], after[key], atol=1e-15, rtol=0)
    old = full.state[net.value.weight]['exp_avg_sq']
    new = run.fitter.full.state[wide.value.weight]['exp_avg_sq']
    assert torch.equal(new[:, :4], old) and not new[:, 4:].any()
