"""Tests for depth-limited local search and search-enhanced self-play. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import pytest

from cfr_optimizer import SCHEDULES, advance
from local_search import Searcher, Subgame
from residual import counterfactual_br
from search_rl import Config, run
from selfplay_game import Chart
from selfplay_train import normalize


@pytest.fixture(scope='module', params=['kuhn', 'leduc'])
def chart(request):
    return Chart(request.param)


def test_full_depth_search_is_tabular_pdcfr(chart):
    T = chart.types
    s = Searcher(chart, 'game', 32)
    res = s.run(0, np.full((2, T), 1./T), None)
    u = s.legal/s.legal.sum(1, keepdims=True)
    state = (u.copy(), np.zeros_like(u), np.zeros_like(u), np.zeros_like(u))
    advance(state, chart.tree, SCHEDULES['pdcfr+'], 0, 32)
    np.testing.assert_allclose(res.average, normalize(chart, state[2]), atol=1e-10)


def test_root_values_are_counterfactual_best_responses(chart):
    """Seat 0's root values equal the exact infoset best-response values against the search average."""
    T = chart.types
    res = Searcher(chart, 'game', 64).run(0, np.full((2, T), 1./T), None)
    value, mass = counterfactual_br(res.average, chart.tree, 0)
    rows = np.flatnonzero((chart.row_obs == 0) & (chart.seat[chart.row_obs] == 0))
    expect = np.zeros(T)
    expect[chart.row_type[rows]] = value[rows]/mass[rows]/chart.scale
    np.testing.assert_allclose(res.values[0], expect, atol=1e-10)


def test_depth_limited_subgames_partition_the_public_tree():
    c = Chart('leduc')
    sub = Subgame(c, 0, 'round')
    assert len(sub.leaf_obs) == 15                         # every round-2 root is a leaf of the root search
    below = [set(Subgame(c, int(o), 'game').infosets.tolist()) for o in sub.leaf_obs]
    top = set(sub.infosets.tolist())
    assert all(not (top & b) for b in below)                # disjoint: round-1 vs round-2 information sets
    assert set.union(top, *below) == set(range(len(c.game.groups)))
    one = Subgame(c, 0, 1)
    assert set(c.depth[one.leaf_obs]) == {1}


def test_zero_range_hands_receive_deviation_values():
    c = Chart('kuhn')
    r = np.array([[.5, .5, 0.], [1/3, 1/3, 1/3]])
    res = Searcher(c, 'game', 512).run(0, r, None)
    assert res.mass[0, 2] > 0 and abs(res.values[0, 2]) > 0      # the king still has a best-response value


def test_search_rl_episode_runs_and_learns_from_random_initialisation(tmp_path):
    res = run(Config(game='kuhn', depth=1, iterations=16, episodes=24, eval_points=3, eval_branches=4), tmp_path, 'k')
    assert res['searches'] >= 24 and res['adam'] > 0
