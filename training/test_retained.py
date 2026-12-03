# SPDX-License-Identifier: BSL-1.0
"""S10d'.1 retained-regret parity where the traversal or the learner lives in Python.

* LP13 has no native rules on this base; it runs through the numba tree of `generic_leduc_games`
  and `cfr_optimizer` (the control). Three trajectories advance side by side, each traversing its
  own policy: the numba control, the unmodified C++ clipped kernel on the same feedback, and the
  C++ retained kernel. All are compared bitwise after every round.
* Mia runs as the 61-key autonomous DAG learner of `mia_autonomous`, once with the native control
  kernel and once with the retained kernel. Every table, account, guard choice, clamp and backed-up
  value is compared after every step.

The C++ native games are covered by `cpp/tests/test_retained.cpp`.
Run from `training/`: `python -m unittest test_retained -v`.
"""
import os
import unittest

import numpy as np

try:
    from cpp_backend import load
    native = load()
except ImportError:
    native = None

ROUNDS = dict(lp13=int(os.environ.get('RETAINED_LP13_ROUNDS', 200)),
              mia=int(os.environ.get('RETAINED_MIA_ROUNDS', 300)))
NUS = (1., .5)
SIGNED_ZEROS = []


def same(expected, actual, what):
    """Bitwise equality; differences confined to the sign of a zero are recorded, not failed."""
    a = np.ascontiguousarray(expected, dtype=np.float64).view(np.uint64)
    b = np.ascontiguousarray(actual, dtype=np.float64).view(np.uint64)
    if a.shape != b.shape:
        raise AssertionError(f'{what}: shape {a.shape} != {b.shape}')
    differ = a != b
    if not differ.any():
        return
    x, y = np.asarray(expected)[differ], np.asarray(actual)[differ]
    if np.all((x == 0.) & (y == 0.)):
        SIGNED_ZEROS.append((what, int(differ.sum())))
        return
    k = int(np.flatnonzero(differ.ravel())[0])
    raise AssertionError(f'parity mismatch {what} at flat index {k}: '
                         f'{np.asarray(expected).ravel()[k]!r} vs {np.asarray(actual).ravel()[k]!r}')


def clipped(retained):
    return np.where(retained > 0., retained, 0.)


class Coverage:
    def __init__(self):
        self.drops = self.resets = self.carried = 0
        self.most_negative = 0.

    def observe(self, before, after):
        self.drops += int(np.sum((before >= 0.) & (after < 0.)))
        self.resets += int(np.sum((before < 0.) & (after > 0.)))
        self.carried += int(np.sum(after < 0.))
        self.most_negative = min(self.most_negative, float(after.min(initial=0.)))

    def __str__(self):
        return (f'drops {self.drops} resets {self.resets} carried {self.carried} '
                f'min {self.most_negative:.3g}')


def lp13_parity(schedule, nu, rounds, tree_game=None):
    from cfr_optimizer import SCHEDULES, apply_seat
    from four_quadrant_cfr import initial, materialized
    from generic_neural_tree import evaluate, forward, realization
    game = tree_game or materialized('lp13')
    tree = game.data
    counts = np.ascontiguousarray(game.counts, dtype=np.int64)
    seats = np.ascontiguousarray(game.seats, dtype=np.int64)
    width = tree[-1]
    runs = dict(control=initial(counts, width), retained=initial(counts, width))
    numba = schedule in SCHEDULES
    if numba:
        runs['numba'] = initial(counts, width)
        spec = SCHEDULES[schedule]
    runs['retained'] = (runs['retained'][0], native.retained.from_clipped(runs['retained'][1]),
                        *runs['retained'][2:])
    coverage = Coverage()
    for t in range(1, rounds+1):
        before = runs['retained'][1].copy()
        for seat in (0, 1):
            for label, state in runs.items():
                p = state[0]
                reach = forward(p, tree)
                q, _ = evaluate(p, reach, tree, seat)
                weighted = realization(p, reach, tree)
                if label == 'numba':
                    apply_seat(*state, q, weighted, counts, seats, seat, spec.kind, spec.alpha, spec.beta,
                               spec.gamma, spec.damping, t, t)
                elif label == 'control':
                    native.retained.control_apply_seat(*state, q, weighted, counts, seats, seat, schedule, t, t)
                else:
                    native.retained.apply_seat(*state, q, weighted, counts, seats, seat, schedule, t, t, nu)
        coverage.observe(before, runs['retained'][1])
        a, c = runs['control'], runs['retained']
        where = f'lp13 {schedule} nu={nu} t={t}'
        if numba:
            for x, y, what in zip(runs['numba'], a, ('policy', 'regret', 'average', 'innovation')):
                same(x, y, f'{where} numba/control {what}')
        same(a[0], c[0], f'{where} policy')
        same(a[1], native.retained.clipped(c[1]), f'{where} positive regret')
        same(a[2], c[2], f'{where} average')
        same(a[3], c[3], f'{where} innovation')
    return coverage


def mia_kernel(nu):
    def kernel(state, contest, continuation, q, begin, end, mode, account, accepted, precision):
        account, choices, clamps, deficit = native.retained.mia_advance(
            state, contest, np.ascontiguousarray(continuation, dtype=np.float64), q, begin, end, mode, account,
            accepted.tolist(), int(precision[0]), float(precision[1]), nu)
        accepted[:] = choices
        precision[:] = [clamps, deficit]
        return account
    return kernel


def compare_mia(a, c, where):
    for key in a.turns:
        x, y = a.tables[key], c.tables[key]
        for slot, label in enumerate(('roller policy', 'receiver policy', 'roller regret', 'receiver regret',
                                      'roller average', 'receiver average')):
            same(x[slot], clipped(y[slot]) if slot in (2, 3) else y[slot], f'{where} {key} {label}')
        same(np.float64(a.account[key]), np.float64(c.account[key]), f'{where} {key} account')
        same(np.float64(a.values[key]), np.float64(c.values[key]), f'{where} {key} value')
        same(a.used[key], c.used[key], f'{where} {key} continuation')
        if not (np.array_equal(a.accepted[key], c.accepted[key]) and a.clocks[key] == c.clocks[key]):
            raise AssertionError(f'{where} {key} guard choices or clocks differ')
        same(a.precision[key], c.precision[key], f'{where} {key} clamps')


def mia_parity(mode, nu, rounds, method='depth-first'):
    from mia_autonomous import Learner
    from mia_native import advance
    a = Learner(mode, method, kernel=advance)
    c = Learner(mode, method, kernel=mia_kernel(nu))
    coverage = Coverage()
    for end in range(1, rounds+1):
        before = np.concatenate([t[s].ravel() for t in c.tables.values() for s in (2, 3)])
        a.step(end)
        c.step(end)
        after = np.concatenate([t[s].ravel() for t in c.tables.values() for s in (2, 3)])
        coverage.observe(before, after)
        compare_mia(a, c, f'mia {mode} nu={nu} t={end}')
    choices = np.sum(list(c.accepted.values()), axis=0).tolist()
    return coverage, choices


@unittest.skipIf(native is None, 'build the native backend first')
class RetainedParity(unittest.TestCase):
    # LP13 has no guarded (R-PDCFR+) path on this base: advance_guarded needs a native engine and
    # the Python cfr_optimizer has no guard. h-pdcfr+ has no numba control; it is checked against
    # the C++ control kernel only.
    LP13 = ('cfr+', 'dcfr+', 'pdcfr+', 'h-pdcfr+')
    MIA = ('cfr+', 'dcfr+', 'pdcfr+', 'h', 'b', 'bh')

    @classmethod
    def setUpClass(cls):
        from four_quadrant_cfr import materialized
        cls.lp13 = materialized('lp13')

    def test_lp13(self):
        for schedule in self.LP13:
            for nu in NUS:
                with self.subTest(schedule=schedule, nu=nu):
                    coverage = lp13_parity(schedule, nu, ROUNDS['lp13'], self.lp13)
                    print(f'lp13 {schedule:9} nu={nu:<3} {ROUNDS["lp13"]} rounds: EXACT {coverage}')
                    self.assertGreater(coverage.drops, 0)

    def test_mia(self):
        for mode in self.MIA:
            for nu in NUS:
                with self.subTest(mode=mode, nu=nu):
                    coverage, choices = mia_parity(mode, nu, ROUNDS['mia'])
                    print(f'mia {mode:6} nu={nu:<3} {ROUNDS["mia"]} steps: EXACT {coverage} choices {choices}')
                    self.assertGreater(coverage.drops, 0)

    @classmethod
    def tearDownClass(cls):
        print(f'sign-of-zero differences: {len(SIGNED_ZEROS)} {SIGNED_ZEROS[:5]}')


if __name__ == '__main__':
    unittest.main()
