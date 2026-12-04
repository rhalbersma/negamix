# SPDX-License-Identifier: BSL-1.0
"""Matched exact-feedback Phase B pilot, with published Phase A playing weights."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from calibration_native_teacher import SCHEDULES, attach
from calibration_state import component, load, verified, write
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment


def run_pilot(storage, output, game, limit):
    torch.set_num_threads(1)
    stage = load(storage / 'matrix.json')['games'][game]['A']
    if stage['status'] != 'Certified':
        raise ValueError('Phase A must be certified for matched Phase B pilots')
    cfg = stage['identity']['config']
    for seed, source in stage['seeds'].items():
        parent = verified(storage, source['artifact'])
        for schedule in SCHEDULES:
            seed_number = int(seed)
            run, setup = make_run(game, seed_number, tuple(cfg['width']), cfg['formulation'], cfg['arm'],
                                  Experiment(game, seed_number, 'sparse', 128, adam='persistent'))
            run.setup = run.fitter.setup = replace(setup, phase='B')
            teacher = attach(run, schedule)
            folder = output / seed / schedule
            folder.mkdir(parents=True, exist_ok=True)
            latest = folder / 'latest.json'
            fit = 0
            if latest.exists():
                entry = load(latest)
                if entry['parent'] != source['artifact']['sha256']:
                    raise ValueError('Phase A weights differ from the pilot lineage')
                saved = run.restore(verified(folder, entry['checkpoint']))['progress']
                run.fitter.seconds = saved['fit_seconds']
                run.training_passes = saved.get('training_passes', 0)
                run.training_seconds = saved.get('training_seconds', 0.)
                teacher.restore(entry['teacher'], run.rounds)
                fit = entry['fit']
                previous = entry['checkpoint']['path']
            else:
                cold = run.state
                run.restore(parent, fork=True)
                run.state, run.rounds = cold, 0
                previous = None
            for index in range(fit + 1, limit + 1):
                run.update()
                row = run.metrics()
                row.update(stage_fit=index, optimizer=schedule, seed=seed_number, teacher=teacher.snapshot(),
                           training_passes=run.training_passes, training_seconds=run.training_seconds)
                write(folder / f'fit-{index:06d}.json', row)
                if index == limit:
                    checkpoint = folder / f'{index:06d}.pt.gz'
                    run.save(checkpoint, row)
                    write(latest, dict(checkpoint=component(checkpoint, folder),
                                       parent=source['artifact']['sha256'], teacher=teacher.snapshot(), fit=index))
                    if previous is not None:
                        # Keep the published endpoints and the live cursor independent of one another.
                        print(f'{game} seed {seed} {schedule} resumed from {previous}', flush=True)
                print(game, seed, schedule, index, round(row['autonomous_own']*1000, 5), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('storage', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--game', default='lp3')
    parser.add_argument('--fits', type=int, default=8)
    args = parser.parse_args()
    run_pilot(args.storage, args.output, args.game, args.fits)
