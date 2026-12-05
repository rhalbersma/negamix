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


# Transactions and checkpoints (milestone 3).

TRANSACTION_SCHEDULES = ('cfr+', 'pdcfr+', 'b-pdcfr+', 'bh-pdcfr+')
# (rounds before the checkpoint, rounds after). Negative regret is transient in the matrix games,
# so they checkpoint early, while retained negatives are present.
CHECKPOINT_ROUNDS = dict(pennies=(1, 299), rps=(1, 299), perturbed=(1, 299), kuhn=(150, 150), kuhn13=(60, 60),
                         leduc=(60, 60), ld6=(6, 6))


def native_state(game):
    """Uniform start; matrix games start from a fixed random policy, since uniform is (near) their
    equilibrium and would leave nothing negative to retain."""
    info = game.info()
    shape = len(info['counts']), info['width']
    scores = np.random.default_rng(7).random(shape) if game.name in ('pennies', 'rps', 'perturbed') else np.zeros(shape)
    return (game.policy(scores), *(np.zeros(shape) for _ in range(3)))


def same_state(expected, actual, where, retained=(False, False)):
    """Compare four arrays; slot 1 is clipped first on the sides flagged as retained."""
    labels = ('policy', 'regret', 'average', 'innovation')
    for slot, (x, y) in enumerate(zip(expected, actual, strict=True)):
        if slot == 1:
            x = clipped(x) if retained[0] else x
            y = clipped(y) if retained[1] else y
        same(x, y, f'{where} {labels[slot]}')


class NativeRun:
    """One native strategic state advanced through the control (A) or the retained (C) entry point."""

    def __init__(self, name, schedule, nu=None, state=None, budget=None):
        self.game = native.Game(name, 'procedural' if name == 'ld6' else 'materialized')
        self.schedule, self.nu = schedule, nu
        self.state = state if state is not None else native_state(self.game)
        self.guarded = schedule.startswith('b')
        self.budget = budget if budget is not None else (native.PredictionBudget() if self.guarded else None)
        self.rounds = 0 if budget is None else budget.snapshot()[1]

    def advance(self, rounds, start=None):
        start = self.rounds if start is None else start
        if self.guarded:
            if self.nu is None:
                self.game.advance_guarded(*self.state, rounds, self.budget, self.schedule)
            else:
                self.game.advance_guarded_retained(*self.state, rounds, self.budget, self.schedule, self.nu)
        elif self.nu is None:
            self.game.advance(*self.state, start, start+rounds, self.schedule)
        else:
            self.game.advance_retained(*self.state, start, start+rounds, self.schedule, 0, 0, self.nu)
        self.rounds = start + rounds

    def snapshot(self):
        return self.budget.snapshot() if self.budget is not None else None


def restore_budget(meta_budget):
    return native.PredictionBudget.restore(*meta_budget) if meta_budget is not None else None


@unittest.skipIf(native is None, 'build the native backend first')
class RetainedTransactions(unittest.TestCase):
    def test_native_checkpoint(self):
        from tempfile import TemporaryDirectory
        from retained_checkpoint import load, save
        for name in native.games:
            half, rest = CHECKPOINT_ROUNDS[name]
            for schedule in TRANSACTION_SCHEDULES:
                for nu in NUS:
                    with self.subTest(game=name, schedule=schedule, nu=nu), TemporaryDirectory() as tmp:
                        where = f'{name} {schedule} nu={nu}'
                        control, retained = NativeRun(name, schedule), NativeRun(name, schedule, nu)
                        control.advance(half+rest)
                        retained.advance(half+rest)
                        same_state(control.state, retained.state, where, (False, True))
                        self.assertEqual(control.snapshot(), retained.snapshot())
                        # Retained save mid-run, restore into a fresh engine, continue.
                        first = NativeRun(name, schedule, nu)
                        first.advance(half)
                        negatives = int(np.sum(first.state[1] < 0.))
                        path = f'{tmp}/retained.npz'
                        save(path, first.state, nu=nu, schedule=schedule, rounds=half, budget=first.snapshot())
                        state, meta = load(path, nu=nu, schedule=schedule)
                        same_state(first.state, state, f'{where} round trip')  # signed regret included
                        resumed = NativeRun(name, schedule, nu, state, restore_budget(meta['budget']))
                        resumed.advance(rest, start=meta['rounds'])
                        same_state(retained.state, resumed.state, f'{where} resumed')
                        self.assertEqual(retained.snapshot(), resumed.snapshot())
                        with np.load(path) as data:  # control readers cannot pick up R~ as Q
                            self.assertRaises(KeyError, data.__getitem__, 'regret')
                            self.assertRaises(KeyError, data.__getitem__, 'arr_1')
                        with self.assertRaises(ValueError):
                            load(path, nu=1.5-nu)
                        # Old-format control checkpoint (np.savez(*state, budget...)) still loads in A.
                        old = NativeRun(name, schedule)
                        old.advance(half)
                        path_a = f'{tmp}/control.npz'
                        b = old.snapshot() or (0., half, half, [0, 0, 0], 0)
                        np.savez(path_a, *old.state, account=b[0], rt=b[1], at=b[2], accepted=b[3], mode=b[4])
                        with np.load(path_a) as data:
                            state_a = tuple(np.array(data[f'arr_{i}']) for i in range(4))
                            budget_a = (native.PredictionBudget.restore(data['account'].item(), data['rt'].item(),
                                                                        data['at'].item(), data['accepted'].tolist(),
                                                                        data['mode'].item())
                                        if old.guarded else None)
                        again = NativeRun(name, schedule, None, state_a, budget_a)
                        again.advance(rest, start=half)
                        same_state(control.state, again.state, f'{where} control resumed')
                        # A -> C: rejected by default, converted R~ := Q on request.
                        with self.assertRaises(ValueError):
                            load(path_a, nu=nu)
                        state_c, meta_c = load(path_a, nu=nu, convert_clipped=True)
                        self.assertFalse(np.any(state_c[1] < 0.))  # negative history is lost
                        converted = NativeRun(name, schedule, nu, state_c, budget_a and restore_budget(
                            [meta_c['account'], meta_c['rt'], meta_c['at'], meta_c['accepted'], meta_c['mode']]))
                        converted.advance(rest, start=half)
                        same_state(control.state, converted.state, f'{where} converted', (False, True))
                        self.assertEqual(control.snapshot(), converted.snapshot())
                        self.assertGreater(negatives, 0)
                        print(f'checkpoint {where:28} {half}+{rest} rounds: EXACT, {negatives} negatives saved')

    def test_mia_checkpoint_and_rollback(self):
        import copy
        from tempfile import TemporaryDirectory
        import mia_native
        from mia_autonomous import Learner
        from retained_checkpoint import load_mia, save_mia
        steps = ROUNDS['mia'] // 3
        for mode in ('cfr+', 'pdcfr+', 'b', 'bh'):
            for nu in NUS:
                with self.subTest(mode=mode, nu=nu), TemporaryDirectory() as tmp:
                    where = f'mia {mode} nu={nu}'
                    a = Learner(mode, 'depth-first', kernel=mia_native.advance)
                    c = Learner(mode, 'depth-first', kernel=mia_kernel(nu))
                    for end in range(1, 2*steps+1):
                        a.step(end)
                        c.step(end)
                    # Retained round trip.
                    first = Learner(mode, 'depth-first', kernel=mia_kernel(nu))
                    rejected = 0
                    for end in range(1, steps+1):
                        if end % 3 == 0:  # speculate one step, reject, restore
                            saved = copy.deepcopy({k: v for k, v in vars(first).items() if k != 'kernel'})
                            first.step(end)
                            vars(first).update(saved)
                            rejected += 1
                        first.step(end)
                    negatives = sum(int(np.sum(t[s] < 0.)) for t in first.tables.values() for s in (2, 3))
                    path = f'{tmp}/retained.npz'
                    save_mia(first, path, nu)
                    with self.assertRaises(ValueError):  # the control loader refuses a retained file
                        mia_native.load(path)
                    resumed = load_mia(path, nu, mia_kernel(nu))
                    for end in range(steps+1, 2*steps+1):
                        resumed.step(end)
                    for key in c.turns:
                        for slot in range(6):
                            same(c.tables[key][slot], resumed.tables[key][slot], f'{where} resumed {key} {slot}')
                    compare_mia(a, resumed, f'{where} resumed')
                    # Old-format control checkpoint loads in A unchanged; into C only by conversion.
                    old = Learner(mode, 'depth-first', kernel=mia_native.advance)
                    for end in range(1, steps+1):
                        old.step(end)
                    path_a = f'{tmp}/control.npz'
                    mia_native.save(old, path_a)
                    again = mia_native.load(path_a)
                    for end in range(steps+1, 2*steps+1):
                        again.step(end)
                    for key in a.turns:
                        for slot in range(6):
                            same(a.tables[key][slot], again.tables[key][slot], f'{where} control resumed {key}')
                    with self.assertRaises(ValueError):
                        load_mia(path_a, nu, mia_kernel(nu))
                    converted = load_mia(path_a, nu, mia_kernel(nu), convert_clipped=True)
                    for end in range(steps+1, 2*steps+1):
                        converted.step(end)
                    compare_mia(a, converted, f'{where} converted')
                    print(f'mia checkpoint {where:20} {steps}+{steps} steps: EXACT, {rejected} speculative steps '
                          f'rejected, {negatives} negatives saved')

    def test_lp13_checkpoint_and_rollback(self):
        from tempfile import TemporaryDirectory
        from four_quadrant_cfr import initial, materialized
        from generic_neural_tree import evaluate, forward, policy, realization
        from retained_checkpoint import load, save
        game = materialized('lp13')
        tree = game.data
        counts = np.ascontiguousarray(game.counts, dtype=np.int64)
        seats = np.ascontiguousarray(game.seats, dtype=np.int64)
        half = ROUNDS['lp13'] // 4

        def step(state, t, schedule, nu):
            for seat in (0, 1):
                reach = forward(state[0], tree)
                q, _ = evaluate(state[0], reach, tree, seat)
                weighted = realization(state[0], reach, tree)
                if nu is None:
                    native.retained.control_apply_seat(*state, q, weighted, counts, seats, seat, schedule, t, t)
                else:
                    native.retained.apply_seat(*state, q, weighted, counts, seats, seat, schedule, t, t, nu)

        for schedule in ('cfr+', 'pdcfr+'):
            for nu in NUS:
                with self.subTest(schedule=schedule, nu=nu), TemporaryDirectory() as tmp:
                    where = f'lp13 {schedule} nu={nu}'
                    a, c, d = (initial(counts, tree[-1]) for _ in range(3))
                    rejected = 0
                    for t in range(1, half+1):
                        if t % 3 == 0:  # speculate on a perturbed proposal, reject, restore
                            saved = tuple(x.copy() for x in d)
                            d[0][:] = policy(np.random.default_rng(t).random(d[0].shape), counts)
                            step(d, t, schedule, nu)
                            for x, y in zip(d, saved, strict=True):
                                x[:] = y
                            rejected += 1
                        step(a, t, schedule, None)
                        step(c, t, schedule, nu)
                        step(d, t, schedule, nu)
                        same_state(c, d, f'{where} rollback t={t}')
                    negatives = int(np.sum(c[1] < 0.))
                    self.assertGreater(negatives, 0)
                    path = f'{tmp}/retained.npz'
                    save(path, c, nu=nu, schedule=schedule, rounds=half)
                    state, meta = load(path, nu=nu, schedule=schedule)
                    # The control's four_quadrant_cfr.save layout: rejected, or converted R~ := Q.
                    path_a = f'{tmp}/control.npz'
                    np.savez(path_a, iteration=half, method=schedule, current=a[0], regret=a[1], average=a[2],
                             innovation=a[3])
                    with self.assertRaises(ValueError):
                        load(path_a, nu=nu)
                    converted, _ = load(path_a, nu=nu, convert_clipped=True)
                    for t in range(half+1, 2*half+1):
                        step(a, t, schedule, None)
                        step(c, t, schedule, nu)
                        step(state, t, schedule, nu)
                        step(converted, t, schedule, nu)
                    same_state(c, state, f'{where} resumed')
                    same_state(a, state, f'{where} resumed vs control', (False, True))
                    same_state(a, converted, f'{where} converted vs control', (False, True))
                    print(f'lp13 checkpoint {where:20} {half}+{half} rounds: EXACT, {rejected} speculative rounds '
                          f'rejected, {negatives} negatives saved')


if __name__ == '__main__':
    unittest.main()
