"""Regression checks for gradient-trained self-play. BSL-1.0."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import BootstrapNNUE, rollout
from generic_neural_tree import policy
from gradient_selfplay import Config, Run, advance
from strategic_memory import strategic


def setUpModule():
    torch.set_num_threads(1)


def batch_and_seat_realization_parity(name):
    run = Run(Config(game=name, mode='tabular'))
    start = run.read()
    detached = np.zeros_like(start.p)
    observed = advance(run.game, start, 17, detached)
    expected, _ = strategic(run.game, start, 17)
    assert observed.clock == expected.clock == 17
    np.testing.assert_array_equal(observed.p, expected.p)
    np.testing.assert_array_equal(observed.regret, expected.regret)
    np.testing.assert_array_equal(observed.average, expected.average)
    np.testing.assert_allclose(observed.average, detached, rtol=1e-14, atol=1e-15)


def gradient_observer_is_detached_and_checkpoint_resumes(tmp_path):
    cfg = Config(game='perturbed', batch=17, steps=3)
    observed, blind = Run(cfg), Run(replace(cfg, observer=False))
    with patch.object(Benchmark, 'exact_policy', side_effect=AssertionError), patch(
        'gradient_selfplay.initialize_chart', side_effect=AssertionError
    ):
        for _ in range(2):
            observed.update()
            blind.update()
        for p, q in zip(observed.net.parameters(), blind.net.parameters()):
            assert torch.equal(p, q)
        assert observed.control is None and not observed.oracle_memory
        ckpt = tmp_path / 'checkpoint.pt.gz'
        observed.save(ckpt, observed.metrics())
        resumed = Run(cfg)
        resumed.restore(ckpt)
        observed.update()
        resumed.update()
    assert observed.metrics()['detached'] == resumed.metrics()['detached']
    for p, q in zip(observed.net.parameters(), resumed.net.parameters()):
        assert torch.equal(p, q)


class GradientTests(unittest.TestCase):
    def test_batch_and_seat_realization_parity(self):
        for name in ('perturbed', 'kuhn', 'kuhn13', 'leduc'):
            with self.subTest(game=name):
                batch_and_seat_realization_parity(name)

    def test_gradient_observer_is_detached_and_checkpoint_resumes(self):
        with TemporaryDirectory() as directory:
            gradient_observer_is_detached_and_checkpoint_resumes(Path(directory))

    def test_split_adam_with_periodic_average_is_resumable(self):
        cfg = Config(game='kuhn', batch=17, steps=1, independent_average=True,
                     average_period=2, residual_relative=True, average_both_contexts=True,
                     fixed_strategy_ranges=True)
        run = Run(cfg)
        run.update()
        assert run.clock == 34 and run.fit_steps == 3
        assert run.control is None and not run.oracle_memory
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            run.save(checkpoint, run.metrics())
            resumed = Run(cfg)
            resumed.restore(checkpoint)
            run.update()
            resumed.update()
        assert run.clock == resumed.clock == 68
        for p, q in zip(run.net.parameters(), resumed.net.parameters()):
            assert torch.equal(p, q)

    def test_exact_both_preserves_average_of_neural_trajectory(self):
        run = Run(Config(game='kuhn', batch=17, steps=1, ablation='exact-both'))
        run.update()
        run.update()
        assert set(run.oracle_memory) == {'average', 'regret'}
        np.testing.assert_allclose(run.read().average, run.observer, atol=1e-14)
        assert abs(run.metrics()['stored_average'] - run.metrics()['detached']) < 1e-14

    def test_continuation_can_raise_only_adam_fit_budget(self):
        cfg = Config(variant='public', batch=17, steps=1)
        original = Run(cfg)
        original.update()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            original.save(checkpoint, original.metrics())
            resumed = Run(replace(cfg, steps=2))
            with self.assertRaises(ValueError):
                resumed.restore(checkpoint)
            resumed.restore(checkpoint, more_fit_steps=True)
            assert all(torch.equal(a, b) for a, b in zip(original.net.parameters(), resumed.net.parameters()))
            resumed.update()
            assert resumed.clock == 34 and resumed.fit_steps == 3
            changed_seed = Run(replace(cfg, steps=2, seed=42))
            with self.assertRaises(ValueError):
                changed_seed.restore(checkpoint, more_fit_steps=True)

    def test_public_supervision_preserves_strategy_and_adam_moments(self):
        cfg = Config(game='leduc', variant='public', batch=17, steps=1)
        original = Run(cfg)
        original.update()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            original.save(checkpoint, original.metrics())
            for stage in ('value', 'value-cfv', 'value-cfv-belief'):
                with self.subTest(stage=stage):
                    resumed = Run(replace(cfg, public_supervision=stage))
                    resumed.restore(checkpoint, add_public_supervision=True)
                    parameters = dict(resumed.net.named_parameters())
                    for name, old in original.net.named_parameters():
                        new = parameters[name]
                        assert torch.equal(old, new)
                        for key, moments in original.adam.state[old].items():
                            assert torch.equal(moments, resumed.adam.state[new][key])
                    for key in ('p', 'regret', 'average'):
                        np.testing.assert_array_equal(getattr(original.read(), key), getattr(resumed.read(), key))
                    resumed.update()
                    for head in ('value', 'cfv', 'belief'):
                        assert (head + '_loss' in resumed.error) == (head in stage.split('-'))
                    p, reach, _, belief = rollout(resumed.game, resumed.net)
                    np.testing.assert_array_equal(belief, resumed.game.posterior(reach)[0])

    def test_public_model_ignores_ranges_and_propagates_exact_belief(self):
        run = Run(Config(game='leduc', variant='public', batch=17, steps=1))
        game, net = run.game, run.net
        with torch.no_grad():
            reference = net(game.features)
            for ranges in (torch.randn(len(game.seat), 2 * game.channels, dtype=torch.float64),
                           torch.full((len(game.seat), 2 * game.channels), float('nan'))):
                result = net(game.features, ranges)
                for head in ('policy', 'regret', 'average'):
                    assert torch.equal(getattr(result, head), getattr(reference, head))
            assert net.dense1.in_features == 512
            assert reference.log_belief is None and reference.value is None and reference.cfv is None
            p, reach, inputs, belief = rollout(game, net)
        np.testing.assert_array_equal(reach, game.inputs(p))
        np.testing.assert_array_equal(inputs, game.feature_ranges(reach))
        np.testing.assert_array_equal(belief, game.posterior(reach)[0])
        with patch.object(game, 'targets', side_effect=AssertionError):
            run.update()
        assert run.clock == 17 and run.control is None and not run.oracle_memory
        assert 'belief_loss' not in run.error

    def test_decoded_strategy_is_invariant_to_both_ranges_in_leduc(self):
        for seed in (0, 42):
            run = Run(Config(game='leduc', seed=seed, fixed_strategy_ranges=True))
            game = run.game
            run.mass = 3.
            p, _, inputs, _ = rollout(game, run.net)
            rng = np.random.default_rng(seed)
            replacements = rng.dirichlet(np.full(game.channels, .2), (len(inputs), 2))
            one_hot = np.eye(game.channels)[rng.integers(game.channels, size=(len(inputs), 2))]
            with torch.no_grad():
                original = run.net(game.features, torch.from_numpy(inputs))
                expected = run.read()
                for changed in (replacements, one_hot, replacements[:, ::-1]):
                    ranges = changed.reshape(inputs.shape).copy()
                    out = run.net(game.features, torch.from_numpy(ranges))
                    for head in ('policy', 'regret', 'average'):
                        assert torch.equal(getattr(out, head), getattr(original, head))
                    for head in ('log_belief', 'value', 'cfv'):
                        assert not torch.equal(getattr(out, head), getattr(original, head))
                    with patch('gradient_selfplay.rollout', return_value=(p, None, ranges, None)):
                        decoded = run.read()
                    np.testing.assert_array_equal(decoded.regret, expected.regret)
                    np.testing.assert_array_equal(decoded.average, expected.average)
                run.net.fixed_strategy_ranges = False
                conditioned = run.net(game.features, torch.from_numpy(ranges))
                for head in ('log_belief', 'value', 'cfv'):
                    assert torch.equal(getattr(conditioned, head), getattr(out, head))
                for head in ('policy', 'regret', 'average'):
                    assert not torch.equal(getattr(conditioned, head), getattr(out, head))

    def test_independent_heads_and_range_inputs(self):
        run = Run(Config(game='kuhn'))
        game = run.game
        net = run.net
        assert net.dense1.in_features == 512 + 2 * game.channels
        assert net.dense2.in_features == net.dense2.out_features == 64
        _, _, ranges, _ = rollout(game, net)
        inputs = torch.from_numpy(ranges)
        original = net(game.features, inputs)
        with torch.no_grad():
            net.belief.bias[1] += 3.
        shifted = net(game.features, inputs)
        assert not torch.equal(original.log_belief, shifted.log_belief)
        for head in ('value', 'policy', 'cfv'):
            assert torch.equal(getattr(original, head), getattr(shifted, head))
        assert next(net.parameters()).dtype == torch.float64


    def test_average_uses_squared_scores(self):
        run = Run(Config())
        with torch.no_grad():
            run.net.average.weight.zero_()
            run.net.average.bias[:] = torch.tensor([1., 2.] * 3)
        p = rollout(run.game, run.net, average=True, root_average=True)[0]
        np.testing.assert_allclose(p, np.tile([.2, .8], (len(p), 1)), atol=1e-15)


    def test_zero_scores_use_fp64_uniform_fallback(self):
        scores = torch.zeros((1, 1, 3), dtype=torch.float64)
        legal = torch.ones((1, 3), dtype=torch.bool)
        readout = BootstrapNNUE.probabilities(scores, legal)
        assert torch.equal(readout, torch.full_like(scores, 1. / 3.))

    def test_analytic_chart_average(self):
        run = Run(Config(game='kuhn', mode='analytic', batch=17))
        target = advance(run.game, run.read(), 17, None)
        run.update()
        p = rollout(run.game, run.net, average=True, root_average=True)[0]
        np.testing.assert_allclose(p, policy(target.average, run.game.game.counts), atol=1e-10)
