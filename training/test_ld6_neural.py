"""LD6 public adapter and policy-only Q3/Q4 agreement. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from closed_loop_cfr import ClosedLoop, Experiment
from closed_loop_graph import PublicChart, write_public_chart
from gradient_selfplay import Config, make_net
from ld6 import PUBLIC, actions, seat
from ld6_public import LD6Public
from ld6_q4_windows import window
from quadrant_parity import audit


GAME = None


def setUpModule():
    global GAME
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    GAME = LD6Public()


class AdapterTests(unittest.TestCase):
    def test_rows_seats_and_legal_actions(self):
        tree = GAME.game
        self.assertEqual(GAME.channels, 216)
        self.assertEqual(GAME.width, 6)
        self.assertEqual(len(GAME.seat), len(PUBLIC))
        for obs, public in enumerate(PUBLIC):
            self.assertEqual(GAME.seat[obs], seat(public))
            self.assertEqual(int(GAME.legal[obs].sum()), len(actions(public)))
        np.testing.assert_array_equal(GAME.seat[GAME.row_obs], tree.seats)
        np.testing.assert_array_equal(GAME.legal[GAME.row_obs].sum(1), tree.counts)
        self.assertLess(int(GAME.row_rank.max()), GAME.channels)
        p = np.random.default_rng(3).random((len(tree.counts), GAME.width))
        np.testing.assert_array_equal(GAME.rows(GAME.dense(p)), p)

    def test_features_are_public_only(self):
        f = GAME.features
        kinds = {key[0] for key in f.vocabulary}
        self.assertEqual(kinds, {'public-path', 'perspective', 'observed-bit'})
        # Every bag is a function of the public state and perspective seat only.
        for obs, public in enumerate(PUBLIC):
            for side in (0, 1):
                bag = 2 * obs + side
                keys = [f.vocabulary[i] for i in f.indices[f.offsets[bag]:f.offsets[bag + 1]]]
                claims = sorted(public[0::2])
                expected = [('public-path', obs, side), ('perspective', side, seat(public) == side)]
                expected += [('observed-bit', 0, side)] * (len(public) % 2)
                expected += [('observed-bit', c, side) for c in claims]
                self.assertEqual(keys, expected)
        self.assertEqual(len(set(GAME.tokens.ravel())), 2 * len(PUBLIC))
        self.assertEqual(tuple(f.valid_deals.shape), (len(PUBLIC), 0))

    def test_policy_network_shape_and_chart(self):
        net = make_net(GAME, Config(game='ld6', seed=0, variant='public'), memory=False)
        out = net(GAME.features)
        self.assertEqual(tuple(out.policy.shape), (len(PUBLIC), 216, 6))
        self.assertIsNone(out.value)
        self.assertIsNone(out.log_belief)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 174736)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'ld6.npz'
            write_public_chart(GAME, path)
            chart = PublicChart(path, 'ld6')
        for name in ('indices', 'offsets', 'legal', 'valid_deals'):
            self.assertTrue(torch.equal(getattr(chart.features, name), getattr(GAME.features, name)))
        np.testing.assert_array_equal(chart.game.groups, GAME.game.groups)
        np.testing.assert_array_equal(chart.tokens, GAME.tokens)
        self.assertEqual((chart.channels, chart.width), (216, 6))


class ClosedLoopTests(unittest.TestCase):
    def test_q3_q4_operation_level_bitwise(self):
        """Every CFV, policy target, gradient, Adam moment and weight agrees bitwise."""
        cfg = Experiment('ld6', 0, 'sparse', 4, batch=2, adam='persistent')
        with TemporaryDirectory() as directory:
            row = audit(cfg, Path(directory) / 'ld6.npz', fits=2)
        self.assertEqual(row['checked_seat_updates'], 8)
        self.assertLess(row['original_best_response_max_abs_error'], 1e-14)

    def test_q3_q4_persistent_checkpoints_bitwise(self):
        cfg = Experiment('ld6', 42, 'sparse', 4, batch=2, adam='persistent')
        with TemporaryDirectory() as directory:
            left = ClosedLoop(cfg)
            chart = Path(directory) / 'ld6.npz'
            write_public_chart(left.game, chart)
            right = ClosedLoop(replace(cfg, topology='procedural'), chart)
            for _ in range(2):
                left.update()
                right.update()
                a, b = left.metrics(), right.metrics()
                for key in ('current', 'deployed', 'exact_proposal', 'exact_average',
                            'current_max_tv', 'average_max_tv', 'adam_steps', 'rounds'):
                    self.assertEqual(a[key], b[key], key)
        for x, y in zip(left.state, right.state):
            np.testing.assert_array_equal(x, y)
        for label in ('current', 'deployed'):
            for k in ('full', 'sparse'):
                sa = left.optimizers[label][k].state_dict()['state']
                sb = right.optimizers[label][k].state_dict()['state']
                self.assertEqual(sa.keys(), sb.keys())
                for i in sa:
                    for name in sa[i]:
                        self.assertTrue(torch.equal(sa[i][name], sb[i][name]), (label, k, i, name))
        for x, y in zip((*left.current_net.parameters(), *left.average_net.parameters()),
                        (*right.current_net.parameters(), *right.average_net.parameters())):
            self.assertTrue(torch.equal(x, y))

    def test_window_from_q3_checkpoint_restored_procedurally(self):
        cfg = Experiment('ld6', 0, 'sparse', 4, batch=2, adam='persistent')
        with TemporaryDirectory() as directory:
            q3 = ClosedLoop(cfg)
            q3.update()
            checkpoint = Path(directory) / 'checkpoint.pt.gz'
            q3.save(checkpoint, q3.metrics())
            result = window(cfg, Path(directory) / 'ld6.npz', 1, checkpoint)
        self.assertTrue(result['bitwise'], result['mismatches'])
        self.assertEqual(result['start']['rounds'], 2)
        self.assertEqual(result['compared_events'], dict(strategy=4, target=2, gradient=8, adam=8))
        self.assertTrue(all(v['bitwise'] for v in result['final'].values()))


if __name__ == '__main__':
    unittest.main()
