# SPDX-License-Identifier: BSL-1.0
"""Matched Phase A playing-head fits on P, B and BH tabular teachers."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import negamix_cpp
import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE
from nnue_loop import PlayingFitter, Setup, deployed_policy, snapshot_targets


SCHEDULES = ('pdcfr+', 'b-pdcfr+', 'bh-pdcfr+')


def digest(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def generate(name, checkpoints):
    game = negamix_cpp.Game(name, 'materialized')
    meta = game.info()
    shape = (len(meta['counts']), meta['width'])
    final = {}
    for mode in SCHEDULES:
        state = (game.policy(np.zeros(shape)), *(np.zeros(shape) for _ in range(3)))
        budget = negamix_cpp.PredictionBudget()
        previous, total = 0, 0.
        for t in checkpoints:
            since = perf_counter()
            if mode == 'pdcfr+':
                game.advance_reuse(*state, previous, t, mode)
            else:
                game.advance_guarded(*state, t-previous, budget, mode)
            total += perf_counter()-since
            accepted = budget.checkpoint() if mode != 'pdcfr+' else None
            previous = t
            average = game.policy(state[2])
            row = dict(kind='teacher', game=name, schedule=mode, rounds=t, seconds=total,
                       history_visits=int(t*meta['histories']*3), budget=accepted, state_sha256=digest(state),
                       current_native=game.exploit(state[0]), average_native=game.exploit(average))
            print(json.dumps(row), flush=True)
        final[mode] = (state[0].copy(), average)
    return game, final


def fitting(game, native, target, seed, fits, steps, path):
    factorized = getattr(game, 'independent_chance', False)
    setup = Setup('A', belief_input='factors' if factorized else 'joint')
    model = NegamixNNUE(len(game.features.vocabulary), game.channels, game.width,
                        joint_input=not factorized, independent_chance=factorized).double().initialize(30000+seed)
    fitter = PlayingFitter(game, model, setup)
    tensors = snapshot_targets(game, target, setup=setup).tensors(game)
    timer = perf_counter()
    for fit in range(fits+1):
        if fit:
            fitter.fit(tensors, 17*fit, steps)
        with torch.no_grad():
            diagnostics = {}
            for context in ('snapshot', 'own', 'learned'):
                p, _ = deployed_policy(game, model, context, tensors['ranges'])
                tv = .5*np.abs(p-target).sum(1)
                diagnostics[context] = dict(exploitability=native.exploit(p), mean_row_tv=float(tv.mean()),
                                            max_row_tv=float(tv.max()))
            _, terms, _ = fitter.losses(tensors)
        yield dict(fit=fit, adam_steps=fitter.adam_steps, train_seconds=fitter.seconds,
                   total_seconds=perf_counter()-timer, examples=int(len(target)),
                   heads={key: float(value) for key, value in terms.items()}, contexts=diagnostics)
    if path:
        torch.save(model.state_dict(), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', nargs='+', choices=('leduc', 'ld6'), default=('leduc', 'ld6'))
    parser.add_argument('--fits', type=int, default=2)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--teacher-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for name in args.games:
        native, teachers = generate(name, (3000, 30000) if name == 'leduc' else (300, 3000))
        if args.teacher_only:
            continue
        game = LD6Benchmark() if name == 'ld6' else Benchmark(name)
        np.testing.assert_array_equal(game.game.groups, native.info()['groups'])
        for index, kind in enumerate(('current', 'average')):
            for seed in (0, 42):
                trained = {}
                for schedule, policies in teachers.items():
                    target = policies[index]
                    signature = digest([target])
                    equivalent = signature in trained
                    if not equivalent:
                        path = args.save/f'{name}-{kind}-{seed}-{schedule}.pt' if args.save else None
                        trained[signature] = schedule, list(
                            fitting(game, native, target, seed, args.fits, args.steps, path))
                    trained_as, rows = trained[signature]
                    for row in rows:
                        print(json.dumps(dict(kind='fit', game=name, target=kind, schedule=schedule,
                                             seed=seed, trained_as=trained_as, target_hash=signature,
                                             reused_identical_target=equivalent,
                                             teacher_exploitability=native.exploit(target), **row)), flush=True)


if __name__ == '__main__':
    main()
