"""Measure phase and handoff semantics independently. SPDX-License-Identifier: BSL-1.0."""

from pathlib import Path
import gzip
import json
import unittest

import numpy as np
import torch

from cfr_optimizer import SCHEDULES, advance, apply_seat, state_from
from generic_neural_tree import evaluate, forward, realization
from published_poker_tree import Leduc, average_rows, profile_values
from published_sog_leduc import OPTIMIZERS, StudentOfGames, update_gadget
from sog_selfplay_leduc import CVPN, Learner


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.chart = Leduc()

    def test_alternating_full_depth_matches_existing_optimizers(self):
        c = self.chart
        tree = c.game.data
        start = np.ones((len(c.roots[c.first]), 2))
        for mode, name in (('alternating-rm+', 'cfr+'), ('pdcfr+', 'pdcfr+')):
            with self.subTest(mode=mode):
                agent = StudentOfGames(c, c.uniform, optimizer=mode)
                state = state_from(c.uniform, regret_mass=0.)
                advance(state, tree, SCHEDULES[name], 0, 16)
                oracle = average_rows(state[2], state[0], c.game.counts)
                out = agent.solve(c.first, start, None, 0, 16, 0, growing=False)
                np.testing.assert_allclose(out[0], oracle, atol=1e-12, rtol=0.)
                self.assertEqual(out[11], 16*c.game.counts.sum())
                self.assertEqual(out[12], 32)

    def test_foe_half_round_and_weight_are_used_for_caps(self):
        c = self.chart
        tree = c.game.data
        owners = tree[1] >= 0
        start = np.ones((len(c.roots[c.first]), 2))
        for mode in OPTIMIZERS:
            for hero in (0, 1):
                with self.subTest(mode=mode, hero=hero):
                    schedule = SCHEDULES['pdcfr+' if mode == 'pdcfr+' else 'cfr+']
                    state = state_from(c.uniform, regret_mass=0.)
                    opts = (schedule.kind, schedule.alpha, schedule.beta,
                            schedule.gamma, schedule.damping)
                    terms = np.zeros(len(owners))
                    total_weight = 0.
                    for t in range(1, 5):
                        w = t**schedule.gamma
                        total_weight += w
                        initial = state[0].copy()
                        for seat in (0, 1):
                            profile = initial if mode == 'simultaneous-rm+' else state[0]
                            reach = forward(profile, tree)
                            q, _ = evaluate(profile, reach, tree, seat)
                            if seat == 1-hero:
                                h = profile_values(profile, tree)
                                terms[owners] += w*c.chance[owners]*reach[owners, hero]*h[seat, owners]
                            apply_seat(*state, q, realization(profile, reach, tree), c.game.counts,
                                       c.game.seats, seat, *opts, t, t)
                    agent = StudentOfGames(c, c.uniform, optimizer=mode)
                    out = agent.solve(c.first, start, None, hero, 4, 0, growing=False)
                    np.testing.assert_allclose(out[10], terms/total_weight, atol=1e-14, rtol=0.)
                    self.assertEqual(out[12], 4 if mode == 'simultaneous-rm+' else 8)

    def test_zero_search_and_finite_teacher_stay_fixed(self):
        c = self.chart
        net = CVPN(len(c.nodes), width=8)
        m = net.frozen()
        previous = StudentOfGames(c, c.uniform, model=m).direct()[0]
        for mode in OPTIMIZERS:
            a = StudentOfGames(c, c.uniform, model=m, optimizer=mode)
            np.testing.assert_array_equal(a.evaluate(0, 42)[0], previous)
        learner = Learner(c, 42, lr=.001, batch=8, steps=1, width=8,
                          teacher_rounds=4, caps='iterate', optimizer='pdcfr+')
        self.assertEqual(learner.teacher.optimizer, OPTIMIZERS['simultaneous-rm+'])

    def test_default_seed_matches_archived_search(self):
        c = self.chart
        root = Path('results/sog-leduc-reference')
        with gzip.open(root/'checkpoints/cvpn-512.pt.gz', 'rb') as ckpt:
            net = CVPN(len(c.nodes))
            net.load_state_dict(torch.load(ckpt, weights_only=False)['net'])
        with gzip.open(root/'raw/published-iterate-512.jsonl.gz', 'rt') as raw:
            baseline = next(r for r in map(json.loads, raw) if r['simulations'] == 33)
        result = StudentOfGames(c, c.uniform, model=net.frozen()).evaluate(33, 0)
        self.assertEqual(c.score(result[0]), baseline['scores'][0])

    def test_discounted_gadget_matches_repository_recurrence(self):
        action_counts = np.full(3, 2)
        seats = np.zeros(3, dtype=np.int64)
        hands = np.array([[0, 0], [1, 1], [2, 2]])
        roots = np.arange(3)
        base = np.ones((3, 2))
        chance = np.array([.2, .3, .5])
        cap = np.array([.02, .08, .03])
        a = state_from(np.full((3, 2), .5), regret_mass=0.)
        scores = a[1].copy()
        p = a[0].copy()
        from cfr_optimizer import discount
        for t in range(1, 7):
            v = np.array([[0., 0., 0.], [1./t, -.3+t*.2, t*.12]])
            q = np.column_stack((chance*v[1], cap))
            apply_seat(*a, q, a[0].copy(), action_counts, seats, 0, 3, 2.3, 0., 5, 1., t, t)
            p = update_gadget(scores, p, roots, hands, base, chance, v, 0, cap, True,
                              discount(t-1, 2.3, 1.), discount(t, 2.3, 1.))
            np.testing.assert_allclose(p, a[0], atol=1e-15, rtol=0.)


if __name__ == '__main__':
    unittest.main()
