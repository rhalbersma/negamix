# SPDX-License-Identifier: BSL-1.0
"""Resumable, paired Phase A–E comparison of NNUE learning objectives."""
import argparse
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nnue_loop import Experiment, NNUELoop, Setup, deployed_policy, measure
from nnue_sog_loss import FORMULATIONS, WEIGHTS, StudyFitter
from nnue_objective_study import feature_rank

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc', 'ld6')
PHASES = 'ABCDE'


class StudyLoop(NNUELoop):
    def playing_proposal(self):
        if self.fitter.exact_ranges:
            return deployed_policy(self.game, self.playing, 'own')[0]
        return super().playing_proposal()

    def checkpoint_metrics(self):
        row = measure(self, interference=True)
        target = self.snapshot
        with torch.no_grad():
            _, _, out = self.fitter.losses(target.tensors(self.game))
            row.update(feature_rank(out['latent']))
            mask = target.value_mask
            error = (out['values'].numpy() - target.values)[mask]
            cfv_error = (out['values'].numpy() * target.cf_mass - target.cfv)[mask]
            row['typed_rmse_fit_context'] = float(np.sqrt(np.mean(error**2)))
            row['cfv_rmse_fit_context'] = float(np.sqrt(np.mean(cfv_error**2)))
            ids = self.game.row_obs, self.game.seat[self.game.row_obs], self.game.row_rank
            reach = np.exp(target.log_reach[ids])
            rare = reach <= np.quantile(reach, 0.1)
            p, q = target.policy_target, out['policy'].numpy()[ids]
            tv = .5 * np.abs(p - q).sum(axis=1)
            row['rare_type_tv_max'] = float(tv[rare].max())
            if target.action_values is not None:
                values, defined = target.action_values
                safe_values = np.where(np.isfinite(values), values, 0.)
                loss = np.sum((p - q) * safe_values, axis=1)
                row['rare_type_teacher_action_value_loss_max'] = float(loss[rare & defined].max(initial=0.))
        row['parameters'] = sum(p.numel() for p in self.playing.parameters())
        row['training_passes'] = self.training_passes
        row['training_seconds'] = self.training_seconds
        return row


def teacher(root, game):
    if game == 'ld6':
        path = root/'results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz'
        with np.load(path, allow_pickle=False) as data:
            state = tuple(data[key] for key in ('current', 'regret', 'average', 'innovation'))
            return state, int(data['iteration']), path.relative_to(root)
    path = root/f'results/four-quadrant-convergence/q1/{game}/first-micro.pt.gz'
    with gzip.open(path, 'rb') as stream:
        data = torch.load(stream, weights_only=False)
    return data['state'], data['progress'].get('rounds', data['progress'].get('iteration', 0)), path.relative_to(root)


def execute(root, output, game, seed, formulation, arm, fits, through='E'):
    path = output/game/f'{formulation}-{arm}'/str(seed)
    path.mkdir(parents=True, exist_ok=True)
    metadata = dict(game=game, seed=seed, formulation=formulation, arm=arm, fits_per_phase=fits,
                    objective=asdict(FORMULATIONS[formulation]), weights_bpv=WEIGHTS[arm])
    metadata_path = path/'configuration.json'
    encoded = json.dumps(metadata, sort_keys=True)
    if metadata_path.exists() and metadata_path.read_text() != encoded:
        raise ValueError(f'configuration differs for {path}')
    metadata_path.write_text(encoded)
    if (path/through/f'{fits:05d}.pt.gz').exists():
        return
    eps = 2.324e-4
    cfg = Experiment(game, seed, 'sparse', 128, adam='persistent')
    base = Setup('C', tremble=eps, perturbation='quantal', tau=.1, logspace=True,
                 belief_input='factors' if game == 'ld6' else 'joint')
    run = StudyLoop(cfg, base)
    cold = tuple(x.copy() for x in run.state)
    frozen, teacher_rounds, teacher_id = teacher(root, game)
    run.fitter = StudyFitter(run.game, run.playing, run.setup, FORMULATIONS[formulation], arm)
    for phase in PHASES[:PHASES.index(through) + 1]:
        stage = path/phase
        stage.mkdir(exist_ok=True)
        existing = sorted(stage.glob('*.pt.gz'))
        run.setup = run.fitter.setup = replace(base, phase=phase, freeze_teacher=(phase == 'A'))
        run.snapshot = run.last_deployed = None
        first = 0
        if existing:
            checkpoint = existing[-1]
            first = int(checkpoint.name.split('.')[0])
            data = run.restore(checkpoint)
            progress = data['progress']
            run.fitter.seconds = progress['fit_seconds']
            run.training_passes = progress['training_passes']
            run.training_seconds = progress['training_seconds']
            run.started = perf_counter()
        elif phase == 'A':
            run.state = tuple(x.copy() for x in frozen)
            run.rounds = teacher_rounds
        elif phase == 'B':
            # B begins an independent optimizer trajectory from the established cold state.
            run.state = tuple(x.copy() for x in cold)
            run.rounds = 0
        for fit in range(first + 1, fits + 1):
            run.update()
            row = run.checkpoint_metrics()
            row.update(metadata, phase=phase, phase_fit=fit, frozen_teacher=str(teacher_id),
                       uses_exact_ranges=run.fitter.exact_ranges or phase in 'ABC',
                       learned_range_kind=('no direct belief supervision' if WEIGHTS[arm][0] == 0
                                           else 'direct belief supervision'))
            record = stage/f'{fit:05d}.json'
            temp = record.with_suffix('.tmp')
            temp.write_text(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
            temp.replace(record)
            run.save(stage/f'{fit:05d}.pt.gz', row)
            print(game, seed, formulation, arm, phase, fit, row['deployed'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Pinned frozen teacher archive')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=GAMES, nargs='+', default=GAMES)
    parser.add_argument('--seed', choices=(0, 42), type=int, required=True)
    parser.add_argument('--formulation', choices=FORMULATIONS, nargs='+', default=('negamix', 'sog'))
    parser.add_argument('--arm', choices=WEIGHTS, nargs='+', default=tuple(WEIGHTS))
    parser.add_argument('--fits', type=int, default=1, help='Fits per phase, fixed for each run directory')
    parser.add_argument('--through', choices=tuple(PHASES), default='E')
    args = parser.parse_args()
    if args.fits < 1:
        parser.error('--fits must be positive')
    torch.set_num_threads(1)
    for game in args.game:
        for formulation in args.formulation:
            for arm in args.arm:
                execute(args.root, args.output, game, args.seed, formulation, arm, args.fits, args.through)


if __name__ == '__main__':
    main()
