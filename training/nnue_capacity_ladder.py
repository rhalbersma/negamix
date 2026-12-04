# SPDX-License-Identifier: BSL-1.0
"""Geometric, checkpoint-resumable calibration of the three-headed NNUE."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import statistics
from time import perf_counter_ns, thread_time_ns

import numpy as np
import torch

from cfr_optimizer import state_from
from negamix_nnue import NegamixNNUE
from nnue_sog_loss import FORMULATIONS, WEIGHTS, StudyFitter
from nnue_sog_matrix import GAMES, PHASES, StudyLoop, teacher
from nnue_loop import Experiment, Setup, snapshot_targets

CONTROLS = (('negamix', 'equal'), ('negamix', 'policy10'), ('sum-only', 'equal'),
            ('sog', 'equal'), ('sog', 'sog-pv'))
WINNERS = {'pennies': (), 'rps': (), 'perturbed': (('negamix', 'policy'),),
           'kuhn': (), 'kuhn13': (), 'leduc': (),
           'ld6': (('sog', 'policy10'), ('sog', 'sog-pv-unsupervised')), 'lp13': ()}


def frozen_teacher(root, game, lp13):
    if game not in ('ld4', 'lp13'):
        return teacher(root, game)
    if lp13 is None:
        raise ValueError('LP13 requires the validated sequence-form teacher')
    with np.load(lp13, allow_pickle=False) as data:
        sigma = data['policy'] if game == 'lp13' else data['deployed']
        rounds = 0 if game == 'lp13' else int(data['iteration'])
    state = state_from(sigma, regret_mass=0.)
    state[2][:] = sigma
    return state, rounds, lp13


@torch.no_grad()
def cpu_inference(run):
    g = run.game
    t = run.snapshot.tensors(g)
    compat = t['compatibility']
    one = tuple(x[:1] for x in compat) if isinstance(compat, tuple) else compat[:1]
    features = g.features.subset(np.array([0]))
    args = (features, one, t['type_mask'][:1], t['legal'][:1], t['ranges'][:1])
    for _ in range(10):
        run.playing(*args, need_joint=False)
    wall, cpu = [], []
    for _ in range(7):
        start, start_cpu = perf_counter_ns(), thread_time_ns()
        for _ in range(64):
            run.playing(*args, need_joint=False)
        cpu.append((thread_time_ns()-start_cpu)/64)
        wall.append((perf_counter_ns()-start)/64)
    return dict(cpu_single_state_ns=statistics.median(wall),
                cpu_single_state_thread_ns=statistics.median(cpu))


def make_run(game, seed, width, formulation, arm, cfg):
    base = Setup('C', tremble=2.324e-4, perturbation='quantal', tau=.1, logspace=True,
                 belief_input='factors' if game in ('ld4', 'ld6') else 'joint')
    run = StudyLoop(cfg, base)
    if width != (256, 64):
        g = run.game
        run.playing = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width,
                                   accumulator=width[0], width=width[1], joint_input=base.belief_input == 'joint',
                                   independent_chance=getattr(g, 'independent_chance', False)).double()
        run.playing.initialize(30_000 + seed)
    run.fitter = StudyFitter(run.game, run.playing, base, FORMULATIONS[formulation], arm)
    return run, base


def setup_checkpoint(run, stage, phase, base, frozen, frozen_rounds, cold, replay=False):
    if replay:
        run.setup = run.fitter.setup = replace(base, freeze_teacher=True)
    else:
        run.setup = run.fitter.setup = replace(base, phase=phase, freeze_teacher=(phase == 'A'))
    run.snapshot = run.last_deployed = None
    existing = sorted(stage.glob('*.pt.gz'))
    if existing:
        path = existing[-1]
        saved = run.restore(path)['progress']
        for field in ('training_passes', 'training_seconds'):
            setattr(run, field, saved[field])
        run.fitter.seconds = saved['fit_seconds']
        return int(path.name.split('.')[0])
    if phase == 'A':
        run.state = tuple(x.copy() for x in frozen)
        run.rounds = frozen_rounds
    elif phase == 'B':
        run.state = tuple(x.copy() for x in cold)
        run.rounds = 0
    return 0


def execute(args, game, form, arm):
    width = (args.accumulator, args.hidden)
    path = args.output/game/f'{form}-{arm}'/f'{width[0]}-{width[1]}'/str(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    metadata = dict(game=game, seed=args.seed, formulation=form, arm=arm, width=width,
                    weights_bpv=WEIGHTS[arm], gate=args.gate)
    cfg = Experiment(game, args.seed, 'sparse', 128, adam='persistent')
    run, base = make_run(game, args.seed, width, form, arm, cfg)
    cold = tuple(x.copy() for x in run.state)
    frozen, teacher_rounds, source = frozen_teacher(args.root, 'leduc' if game == 'lp3' else game, args.lp13)
    metadata['teacher'] = str(source)
    if args.freeze_from:
        import gzip

        with gzip.open(args.freeze_from, 'rb') as stream:
            failed = torch.load(stream, weights_only=False)
        if failed['cfg']['game'] != game:
            raise ValueError('failed-phase checkpoint has a different game')
        base = Setup(**failed['setup'])
        frozen = failed['state']
        teacher_rounds = failed['progress']['rounds']
        metadata['failed_snapshot_sha256'] = sha256(args.freeze_from.read_bytes()).hexdigest()
        metadata['warm_replay'] = args.warm_replay
    manifest = path/'configuration.json'
    encoded = json.dumps(metadata, sort_keys=True)
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError(f'configuration differs for {path}')
    manifest.write_text(encoded)
    for phase in PHASES[:PHASES.index(args.through)+1]:
        stage = path/phase
        stage.mkdir(exist_ok=True)
        first = setup_checkpoint(run, stage, phase, base, frozen, teacher_rounds, cold,
                                 replay=args.freeze_from is not None)
        if args.warm_replay and first == 0:
            progress = run.restore(args.freeze_from, fork=True)['progress']
            run.fitter.seconds = progress['fit_seconds']
            run.training_passes = progress['training_passes']
            run.training_seconds = progress['training_seconds']
        later = PHASES[PHASES.index(phase) + 1:]
        if first > args.fits or (first < args.fits and any((path / p).exists() for p in later)):
            raise ValueError('changing an earlier phase horizon requires a new run directory')
        for fit in range(first+1, args.fits+1):
            run.update()
            # Geometric checkpoints plus four consecutive fits to test the terminal gate.
            if fit & (fit-1) and fit < args.fits-3:
                continue
            row = run.checkpoint_metrics()
            dense = (run.playing.shared, run.playing.belief, run.playing.strategic,
                     run.playing.value, run.playing.policy)
            row.update(metadata, phase=phase, phase_fit=fit,
                       dense_macs=sum(layer.weight.numel() for layer in dense),
                       weight_bytes=sum(p.numel()*p.element_size() for p in run.playing.parameters()),
                       **cpu_inference(run))
            row['seconds'] = max(row['seconds'], run.elapsed)
            if fit == args.fits or (fit >= args.checkpoint_min and fit & (fit-1) == 0):
                run.save(stage/f'{fit:06d}.pt.gz', row)
            record = stage/f'{fit:06d}.json'
            temporary = record.with_suffix('.tmp')
            temporary.write_text(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
            temporary.replace(record)
            print(game, args.seed, form, arm, width, phase, fit, row['autonomous_own'], flush=True)
        recent = [json.loads(p.read_bytes()) for p in sorted(stage.glob('*.json'))[-4:]]
        keys = ('autonomous_own',) if run.fitter.exact_ranges else ('autonomous_own', 'autonomous_learned')
        passed = (len(recent) == 4 and [r['phase_fit'] for r in recent] == list(range(args.fits-3,args.fits+1))
                  and max(r[k] for r in recent for k in keys) <= args.gate)
        (path/'gate.json').write_text(json.dumps(dict(phase=phase, passed=passed, gate=args.gate,
                                                     fields=keys, consecutive_measurements=len(recent)))+'\n')
        if not passed:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lp13', type=Path)
    parser.add_argument('--game', choices=(*GAMES, 'lp3', 'lp13'), nargs='+', required=True)
    parser.add_argument('--seed', choices=(0, 42), type=int, required=True)
    parser.add_argument('--formulation', choices=FORMULATIONS)
    parser.add_argument('--arm', choices=WEIGHTS)
    parser.add_argument('--accumulator', type=int, default=256)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--fits', type=int, default=32)
    parser.add_argument('--checkpoint-min', type=int, default=1)
    parser.add_argument('--gate', type=float, default=.001)
    parser.add_argument('--through', choices=tuple(PHASES), default='A')
    parser.add_argument('--freeze-from', type=Path)
    parser.add_argument('--warm-replay', action='store_true')
    args = parser.parse_args()
    if args.fits < 4 or args.gate <= 0 or min(args.accumulator,args.hidden,args.checkpoint_min) <= 0:
        parser.error('positive widths and gate and at least four fits are required')
    if bool(args.formulation) != bool(args.arm):
        parser.error('provide both loss selectors or use the game controls')
    if args.freeze_from and (args.through != 'A' or len(args.game) != 1 or not args.formulation):
        parser.error('snapshot diagnosis takes one game and loss and fits only a frozen stage')
    if args.warm_replay and not args.freeze_from:
        parser.error('--warm-replay requires --freeze-from')
    torch.set_num_threads(1)
    for game in args.game:
        controls = ((args.formulation,args.arm),) if args.formulation else (*CONTROLS, *WINNERS.get(game, ()))
        for form, arm in controls:
            execute(args, game, form, arm)


if __name__ == '__main__':
    main()
