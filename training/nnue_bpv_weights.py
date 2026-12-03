# SPDX-License-Identifier: BSL-1.0
"""Scale-controlled B/P/V weighting on frozen and autonomous NNUE targets."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from closed_loop_cfr import Experiment
from generic_neural_tree import policy
from nnue_loop import NNUELoop, PlayingFitter, Setup, deployed_policy, measure, snapshot_targets
from nnue_objective_study import read_checkpoint, save_tensor_hash, teacher

NAMES = ('belief', 'policy', 'value')
WEIGHTS = {
    'equal': (1., 1., 1.),
    'policy': (0., 1., 0.),
    'reduced-policy': (1., .1, 1.),
    'tiny-policy': (1., .01, 1.),
    'reduced-belief': (.1, 1., 1.),
    'reduced-value': (1., 1., .1),
    'policy-dominant': (.1, 1., .1),
}


def weighted(terms, weights):
    return sum(terms[name]*w for name, w in zip(NAMES, weights, strict=True) if w)


def trunk(model):
    return (*model.transform.parameters(), model.transform_bias, *model.shared.parameters())


def norm(loss, parameters):
    gradient = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return sum(g.square().sum() for g in gradient if g is not None).sqrt().item()


class WeightedFitter(PlayingFitter):
    """Fixed scale matches the initial public-trunk norm of the equal arm."""

    def __init__(self, game, model, setup, arm):
        super().__init__(game, model, setup)
        self.weights = WEIGHTS[arm]
        self.scale = 1.

    def calibrate(self, tensors):
        _, losses, _ = super().losses(tensors)
        baseline = norm(weighted(losses, WEIGHTS['equal']), trunk(self.net))
        candidate = norm(weighted(losses, self.weights), trunk(self.net))
        if not (np.isfinite(baseline) and np.isfinite(candidate) and min(baseline, candidate) > 0):
            raise ValueError('initial shared-trunk gradient is zero or nonfinite')
        self.scale = baseline/candidate
        return dict(reference_norm=baseline, nominal_norm=candidate,
                    effective_norm=self.scale*candidate, fixed_scale=self.scale)

    def effective(self):
        return dict(zip(NAMES, (self.scale*w for w in self.weights), strict=True))

    def losses(self, tensors):
        _, losses, out = super().losses(tensors)
        return self.scale*weighted(losses, self.weights), losses, out

    def interference(self, tensors):
        data = super().interference(tensors)
        weights = self.effective()
        for name in ('trunk', 'strategic'):
            report = data[name]
            report['weighted_grad_norm'] = {k: v*weights[k] for k, v in report['grad_norm'].items()}
        _, terms, _ = super().losses(tensors)
        data['combined_public_trunk_norm'] = norm(self.scale*weighted(terms, self.weights), trunk(self.net))
        return data


def ref_sigma(game, root):
    if game.name == 'ld6':
        path = root/'results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz'
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['groups'], game.game.groups)
            return tuple(data[k] for k in ('current', 'regret', 'average', 'innovation')), int(data['iteration'])
    path = root/'results/four-quadrant-convergence/q1/leduc/first-micro.pt.gz'
    run = read_checkpoint(path)
    return run['state'], run['progress']['rounds']


def losses(fitter, tensors):
    _, terms, _ = fitter.losses(tensors)
    return {name: x.item() for name, x in terms.items()}


def emit(stream, **row):
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def fit_a(run, args, tensors, validation, stream):
    for fit in range(args.fits+1):
        if fit:
            run.last_update = run.fitter.fit(tensors, 17*fit, run.setup.playing_steps)
        if fit in {0, 1, 2, 4, 8, 16, 32, args.fits}:
            row = measure(run, interference=True)
            row.update(kind='fit', phase='A', arm=args.arm, seed=args.seed, fit=fit, adam_steps=128*fit,
                       train_loss=losses(run.fitter, tensors), validation_loss=losses(run.fitter, validation))
            emit(stream, **row)
    run.fits_done = args.fits
    run.schedule_rounds = 17*args.fits
    return row


def fit_e(run, args, validation, stream):
    beginning = run.fits_done
    for completed in range(args.fits+1):
        if completed:
            run.update()
        if completed in {0, 1, 2, 4, 8, 16, 32, args.fits}:
            row = measure(run, interference=True)
            row.update(kind='fit', phase='E', arm=args.arm, seed=args.seed, fit=completed,
                       starting_fit=beginning, train_loss=losses(run.fitter, run.snapshot.tensors(run.game)),
                       validation_loss=losses(run.fitter, validation))
            emit(stream, **row)
    return row


def execute(args):
    cfg = Experiment(args.game, args.seed, 'sparse', 128, adam='persistent')
    base = Setup('A', tremble=args.tremble, belief_input='factors' if args.game == 'ld6' else 'joint')
    run = NNUELoop(cfg, base)
    run.state, run.rounds = ref_sigma(run.game, args.root)
    sigma = policy(run.state[2], run.game.game.counts)
    run.snapshot = snapshot_targets(run.game, sigma, base.tremble, base)
    tensors = run.snapshot.tensors(run.game)
    validation_setup = replace(base, tremble=2*base.tremble)
    validation = snapshot_targets(run.game, sigma, validation_setup.tremble, validation_setup).tensors(run.game)
    if args.phase == 'E':
        run.setup = replace(base, phase='E')
        run.fitter = WeightedFitter(run.game, run.playing, run.setup, args.arm)
        saved = run.restore(args.parent/'checkpoint.pt.gz', fork=True)
        meta = json.loads((args.parent/'config.json').read_text())
        if (meta['arm'], meta['teacher_sha256']) != (args.arm, save_tensor_hash(sigma)):
            raise ValueError('the continuation uses a different fixed-teacher run')
        run.fitter.scale = meta['calibration']['fixed_scale']
        run.fitter.seconds = saved['progress']['fit_seconds']
        calibration = meta['calibration']
    else:
        run.fitter = WeightedFitter(run.game, run.playing, base, args.arm)
        calibration = run.fitter.calibrate(tensors)
    meta = dict(phase=args.phase, game=args.game, seed=args.seed, arm=args.arm,
                weights_bpv=list(WEIGHTS[args.arm]), scale_control='initial-public-trunk-norm',
                calibration=calibration, effective_weight=run.fitter.effective(),
                teacher_sha256=save_tensor_hash(sigma), teacher_exploit_native=run.backend.exploit(run.snapshot.sigma),
                tremble=args.tremble, validation_tremble=validation_setup.tremble,
                parameters=sum(p.numel() for p in run.playing.parameters()),
                batches='full public batch', adam_steps_per_fit=128, fits=args.fits)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'config.json').write_text(json.dumps(meta, indent=2)+'\n')
    with (args.output/'trace.jsonl').open('x') as stream:
        emit(stream, kind='config', **meta)
        start = perf_counter()
        final = (fit_a(run, args, tensors, validation, stream) if args.phase=='A'
                 else fit_e(run, args, validation, stream))
        emit(stream, kind='done', phase=args.phase, arm=args.arm, seed=args.seed,
             measurement_seconds=perf_counter()-start)
    run.save(args.output/'checkpoint.pt.gz', final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('leduc', 'ld6'), default='leduc')
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--arm', choices=WEIGHTS, required=True)
    parser.add_argument('--phase', choices=('A','E'), default='A')
    parser.add_argument('--fits', type=int, default=32)
    parser.add_argument('--tremble', type=float, default=1e-4)
    parser.add_argument('--parent', type=Path)
    args = parser.parse_args()
    if args.fits < 1 or not 0. < args.tremble < .5:
        parser.error('fits and tremble must be positive, with twice the tremble below 1')
    if (args.phase == 'E') != (args.parent is not None):
        parser.error('Phase E starts from a completed matching Phase A checkpoint')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    execute(args)


if __name__ == '__main__':
    main()
