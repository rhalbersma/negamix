"""Tests for search-distillation self-play. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import pytest

from cfr_optimizer import SCHEDULES, advance
from distill import Config, Student, Teacher, br_action_values, own_reach, run, warm_regrets
from residual import counterfactual_br
from selfplay_game import Chart
from selfplay_train import normalize


@pytest.fixture(scope='module')
def leduc():
    return Chart('leduc')


def test_best_response_action_values_match_infoset_best_responses(leduc):
    rng = np.random.default_rng(0)
    counts = leduc.tree[-3]
    sigma = rng.random((len(counts), leduc.width))*(np.arange(leduc.width)[None] < counts[:, None])
    sigma /= sigma.sum(1, keepdims=True)
    for seat in (0, 1):
        q = br_action_values(sigma, leduc.tree, seat)
        value, _ = counterfactual_br(sigma, leduc.tree, seat)
        mine = leduc.tree[-2] == seat
        best = np.array([q[i, :counts[i]].max() for i in range(len(counts))])
        np.testing.assert_allclose(best[mine], value[mine], atol=1e-13)


def test_warm_regrets_vanish_at_an_equilibrium(leduc):
    """At a (near-)Nash profile the BR instantaneous regrets are (near) zero: the warm start keeps it."""
    tab = Student(Config(game='leduc', mode='tabular'))
    teacher = Teacher(leduc, warm='none')
    avg, _, _, _ = teacher.run(tab.policy(), 4096)
    assert leduc.exploit(avg) < 1e-4
    # Off-path rows (own reach 0) may keep positive counterfactual regrets: Nash does not constrain them.
    own = own_reach(leduc, avg)
    assert (own[:, None]*warm_regrets(leduc, avg)).max() < 1e-3


def test_cold_teacher_is_plain_pdcfr_from_uniform(leduc):
    counts = leduc.tree[-3]
    legal = np.arange(leduc.width)[None] < counts[:, None]
    uniform = legal/legal.sum(1, keepdims=True)
    avg, _, _, _ = Teacher(leduc, warm='none').run(uniform, 32)
    state = (uniform.copy(), np.zeros_like(uniform), np.zeros_like(uniform), np.zeros_like(uniform))
    advance(state, leduc.tree, SCHEDULES['pdcfr+'], 0, 32)
    np.testing.assert_allclose(avg, normalize(leduc, state[2]), atol=1e-13)


def test_teacher_memory_is_temporary(leduc):
    """The teacher returns only the average policy, its targets and a cost; no state survives a call."""
    teacher = Teacher(leduc)
    before = set(vars(teacher))
    sigma = Student(Config(game='leduc', mode='tabular')).policy()
    out = teacher.run(sigma, 4)
    assert set(vars(teacher)) == before and len(out) == 4


def test_neural_student_bootstraps_from_random_initialisation(tmp_path):
    res = run(Config(game='kuhn', growth='cumulative', iterations=4, rounds=24, steps=32, lr=1e-3), tmp_path, 'kuhn')
    first = res['crossed']
    assert res['exploit'] < .05 and '0.1' in first
