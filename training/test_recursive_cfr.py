"""Independent checks for recursive self-play. SPDX-License-Identifier: BSL-1.0."""

from itertools import product
import unittest

import numpy as np

from kuhn_ladder import tree as kuhn_tree
from matrix_ladder import GAMES, nashconv
from recursive_cfr import (
    advance, best_response, compile_tree, counterfactual, exploitability,
    feature_projection, policy_readout, project, realization, recover, update_regret,
)
from regression_games import fixture
from standard_leduc_spectral import standard
from tabular_leduc import best_response as sequence_reply, sequence_arrays
from tabular_leduc import realization as sequence_realization


def policy_labels(root):
    labels = {}

    def visit(history):
        if history.seat >= 0:
            labels.setdefault((history.seat, history.information), len(labels))
        for child in history.children:
            visit(child)

    visit(root)
    return labels


def cf_values(tree, policy, seat):
    q = np.zeros_like(policy)
    counterfactual(0, 1., seat, policy, q, *tree)
    return q


class RecursiveRegressionTest(unittest.TestCase):
    def test_matrix_references_and_signed_update(self):
        for name, matrix in GAMES.items():
            root, _ = fixture(name)
            tree = compile_tree(root)
            state = np.array([np.arange(1., len(matrix)+1), np.arange(len(matrix), 0., -1.)])
            initial = policy_readout(state, tree[-1])
            self.assertAlmostEqual(exploitability(initial, tree), nashconv(matrix, *initial)/2)
            np.testing.assert_allclose(cf_values(tree, initial, 0)[0], matrix @ initial[1])
            np.testing.assert_allclose(cf_values(tree, initial, 1)[1], -matrix.T @ initial[0])
            for discount in (False, True):
                expected = state.copy()
                for seat in (0, 1):
                    pi = expected.clip(min=0)
                    pi = pi / pi.sum(axis=1, keepdims=True)
                    q = matrix @ pi[1] if seat == 0 else -matrix.T @ pi[0]
                    target = expected[seat] * (.5 if discount else 1.) + q - pi[seat] @ q
                    expected[seat] = target if discount else target.clip(min=0.)
                actual, total = advance(state.copy(), np.zeros_like(state), tree,
                                        np.eye(2), np.eye(2), True, discount, 1, 0, 1, np.zeros(5))
                np.testing.assert_allclose(actual, expected, atol=1e-14)
                np.testing.assert_allclose(total, initial, atol=1e-14)

    def test_signed_discount_with_zero_opponent_reach(self):
        rows = np.array([[0, -1, -1, 3]])
        regrets = np.array([[2., -2., 0.]])
        q = np.zeros_like(regrets)
        update_regret(regrets, policy_readout(regrets, rows), q, rows, 0, 4, True)
        np.testing.assert_allclose(regrets[0], [16/9, -4/3, 0.])

    def test_kuhn_reference_and_pure_responses(self):
        root, _ = fixture('kuhn')
        tree = compile_tree(root)
        rows = tree[-1]
        labels = policy_labels(root)
        random = np.random.default_rng(42)
        for behavior in (random.random((4, 3)), np.array([[0, 1, 1e-15]]*4)):
            reference, *_ = kuhn_tree(behavior)
            policy = np.empty((len(rows), 2))
            for (_, (node, rank)), row in labels.items():
                policy[row] = 1. - behavior[node, rank], behavior[node, rank]
            for seat in (0, 1):
                q = cf_values(tree, policy, seat)
                for (owner, (node, rank)), row in labels.items():
                    if owner == seat:
                        np.testing.assert_allclose(q[row], reference[node, rank], atol=1e-15)
                own = np.flatnonzero(rows[:, 0] == seat)
                values = []
                for actions in product(range(2), repeat=len(own)):
                    trial = policy.copy()
                    trial[own] = np.eye(2)[list(actions)]
                    values.append(counterfactual(0, 1., seat, trial, np.zeros_like(trial), *tree))
                self.assertAlmostEqual(best_response(policy, seat, tree), max(values))
            weights = realization(policy, rows)
            for row, (_, parent, action, _) in enumerate(rows):
                self.assertAlmostEqual(weights[row].sum(), 1 if parent < 0 else weights[parent, action])

    def test_standard_leduc_sequence_oracle(self):
        game = standard()
        root, unit = fixture('leduc')
        self.assertEqual(unit, 'BB/hand')
        tree = compile_tree(root)
        labels = policy_labels(root)
        rows = tree[-1]
        policy = policy_readout(np.random.default_rng(43).random((len(rows), 3)), rows)
        behavioral = [np.zeros(size) for size in game.seq]
        for seat, groups in enumerate(game.groups):
            for _, starts, public in groups:
                for rank in range(3):
                    for action, start in enumerate(starts):
                        behavioral[seat][start + rank] = policy[labels[seat, (public, rank)], action]
        sequences = [sequence_arrays(groups) for groups in game.groups]
        x, y = [sequence_realization(s, p, len(p)) for s, p in zip(sequences, behavioral)]
        for seat, raw in enumerate((game.matrix @ y / 2., -game.matrix.T @ x / 2.)):
            self.assertAlmostEqual(best_response(policy, seat, tree),
                                   sequence_reply(sequences[seat], raw.copy()), places=13)
            q = cf_values(tree, policy, seat)
            for parent, starts, public in game.groups[seat]:
                for rank in range(3):
                    row = labels[seat, (public, rank)]
                    indices = np.array(starts) + rank
                    np.testing.assert_allclose(q[row, :len(starts)], raw[indices], atol=1e-14)
                    raw[parent + rank] += q[row, :len(starts)] @ policy[row, :len(starts)]

    def test_projection_support_updates_and_resume(self):
        tree = compile_tree(fixture('kuhn')[0])
        rows = tree[-1]
        features, inverse, _ = feature_projection(len(rows), 42)
        target = np.tile([0., -1e-9], (len(rows), 1))
        target[1::2] = [-1e-9, 0.]
        metrics = np.zeros(5)
        fitted = project(target, features, inverse, metrics)
        recovered = recover(fitted, features, rows)
        self.assertGreater(metrics[3], 0)
        np.testing.assert_array_equal(recovered[target == 0.], 0.)
        np.testing.assert_array_less(recovered[target < 0.], 0.)
        np.testing.assert_array_equal(policy_readout(recovered, rows), .5)
        for discount in (False, True):
            power = 2 if discount else 1
            table = np.zeros_like(target)
            weights = inverse @ table
            stats = np.zeros(5)
            first = advance(weights, weights, tree, features, inverse, True, discount, power, 0, 3, stats)
            resumed = advance(*first, tree, features, inverse, True, discount, power, 3, 10, stats)
            whole = advance(weights, weights, tree, features, inverse, True, discount, power, 0, 10,
                            np.zeros(5))
            baseline = advance(table, table, tree, features, inverse, False, discount, power, 0, 10,
                               np.zeros(5))
            for a, b, control in zip(resumed, whole, baseline):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_allclose(recover(a, features, rows), control, atol=1e-13)
            if discount:
                self.assertLess(recover(resumed[0], features, rows).min(), 0.)


if __name__ == '__main__':
    unittest.main()
