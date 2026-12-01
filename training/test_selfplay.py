"""Regression tests for the generic neural self-play stack. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import pytest
import torch

from cfr_optimizer import SCHEDULES, advance
from generic_neural_tree import best_responses
from residual import nash_profile
from selfplay_game import GAMES, Chart, values
from selfplay_net import SelfplayNNUE, policy_scores, rollout
from selfplay_train import Config, Learner, normalize

torch.set_num_threads(1)


@pytest.fixture(scope='module', params=GAMES)
def chart(request):
    return Chart(request.param)


def random_profile(chart, seed=0):
    rng = np.random.default_rng(seed)
    p = chart.uniform()
    for i, c in enumerate(chart.game.counts):
        p[i, :c] = rng.dirichlet(np.ones(c))
    return p


def test_chart_structure(chart):
    T = chart.types
    assert T == {'kuhn13': 13, 'kuhn': 3, 'leduc': 3}.get(chart.name, 1)
    root = chart.levels[0][0]
    pairs = {'kuhn13': 156, 'kuhn': 6, 'leduc': 9}.get(chart.name, 1)
    assert chart.valid[root].sum() == pairs
    p = random_profile(chart)
    t = chart.targets(p)
    sums = t.joint.reshape(len(chart.seat), -1).sum(1)
    np.testing.assert_allclose(sums, 1., atol=1e-12)
    assert np.all(t.joint[~chart.valid] == 0.)
    # The root observation's value under the joint posterior equals the game value.
    v = values(p, chart.tree)[0]
    first = chart.histories[chart.histories[:, 1] == root]
    if chart.game.data[1][0] == -2:
        assert t.value[root]*chart.scale == pytest.approx(v, abs=1e-12)


def test_counterfactual_values_reproduce_best_responses(chart):
    """Summing max-action CFVs bottom-up must agree with the independent best response."""
    p = random_profile(chart, 1)
    br = best_responses(p, chart.tree)
    assert chart.exploit(p) == pytest.approx(max(0., br.sum()/2), abs=1e-14)
    assert chart.exploit(nash_profile(chart.game)) < 1e-9


def test_policy_readout_reproduces_targets(chart):
    torch.manual_seed(0)
    net = SelfplayNNUE(chart, 64, 'D')
    p = random_profile(chart, 2)
    p[p < .2] = 0.
    p = normalize(chart, p)
    scores = torch.as_tensor(policy_scores(chart, p))
    probs = net.probabilities(scores, torch.as_tensor(chart.legal)).numpy()
    np.testing.assert_allclose(chart.rows(probs), p, atol=1e-9)


@pytest.mark.parametrize('variant', ['A', 'B', 'C', 'D'])
def test_network_variants_and_belief_normalisation(variant):
    chart = Chart('kuhn13')
    torch.manual_seed(0)
    net = SelfplayNNUE(chart, 64, variant)
    p, reach, inputs, predicted = rollout(chart, net)
    if variant in 'CD':
        np.testing.assert_allclose(predicted.reshape(len(chart.seat), -1).sum(1), 1., atol=1e-12)
        assert np.all(predicted[~chart.valid] == 0.)
    assert np.all(np.abs(p.sum(1) - 1.) < 1e-12)
    # Inputs never carry hidden types: they are the seats' own normalised ranges.
    np.testing.assert_allclose(inputs, chart.ranges(reach), atol=1e-15)


def test_tabular_mode_matches_published_recurrence():
    for game in ('kuhn', 'leduc'):
        learner = Learner(Config(game=game, mode='tabular', horizon=64))
        p0 = learner.p.copy()
        for _ in range(64):
            learner.iterate()
        state = (p0.copy(), .1*p0, np.zeros_like(p0), np.zeros_like(p0))
        advance(state, learner.chart.tree, SCHEDULES['pdcfr+'], 0, 64)
        np.testing.assert_allclose(learner.p, state[0], atol=1e-13)
        np.testing.assert_allclose(learner.x, state[2], atol=1e-13)


def test_gradient_learner_keeps_no_tabular_state():
    """After the first update the step inputs come from the network alone."""
    learner = Learner(Config(game='kuhn', steps=4, horizon=8))
    learner.iterate()
    learner.p[:] = np.nan
    learner.r[:] = np.nan
    learner.x[:] = np.nan
    learner.iterate()
    row = learner.evaluate(diagnostics=True)
    assert np.isfinite(row['average']) and np.isfinite(row['regret_kappa'])


def test_annealing_is_monotone_and_staircased():
    learner = Learner(Config(game='pennies', lr=1e-3, alpha=1., schedule='staircase', horizon=4))
    learner.update_lr(.5)
    assert learner.stats['lr'] == pytest.approx(1e-3)
    learner.update_lr(.04)
    assert learner.stats['lr'] == pytest.approx(1e-4)
    learner.cfg.schedule = 'continuous'
    learner.update_lr(.05)
    assert learner.stats['lr'] == pytest.approx(1e-4)
    learner.update_lr(.9)                    # never increases above eta0
    assert learner.stats['lr'] == pytest.approx(1e-3)


def test_leaky_clip_changes_only_the_gradient():
    import torch
    from selfplay_net import clip
    x = torch.tensor([-1., .5, 2.], dtype=torch.float64, requires_grad=True)
    y = clip(x, .01)
    assert torch.equal(y.detach(), x.detach().clamp(0., 1.))
    y.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([.01, 1., .01], dtype=torch.float64))


@pytest.mark.parametrize('codec', ['global', 'root'])
def test_memory_codecs_round_trip(codec):
    learner = Learner(Config(game='kuhn', codec=codec))
    rng = np.random.default_rng(3)
    legal = learner.chart.legal[learner.chart.row_obs]
    r, x = rng.random(legal.shape)*legal*7., rng.random(legal.shape)*legal*3.
    learner.regret_scale, learner.average_mass = 7., 2.5
    rr, xx = learner.unpack(*learner.pack(r, x))
    np.testing.assert_allclose(rr, r, atol=1e-12)
    np.testing.assert_allclose(xx, x, atol=1e-12)


def test_analytic_root_codec_tracks_the_tabular_average():
    tab = Learner(Config(game='kuhn', mode='tabular'))
    ana = Learner(Config(game='kuhn', mode='analytic', codec='root'))
    for _ in range(12):
        tab.iterate()
        ana.iterate()
    assert abs(ana.evaluate()['average'] - tab.evaluate()['average']) < 1e-8
