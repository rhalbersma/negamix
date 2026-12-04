# SPDX-License-Identifier: BSL-1.0
"""Matched measured KP Phase B arm, with separate strategic and neural lineage."""
import argparse
from dataclasses import replace
from pathlib import Path
import resource
import sys
from time import perf_counter

import torch

from calibration_native_teacher import SCHEDULES, attach
from calibration_state import CONTEXTS, component, load, verified, window_result, write
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment


def experiment(storage,output,game,seed,schedule,limit):
    torch.set_num_threads(1)
    stage = load(storage/'matrix.json')['games'][game]['A']
    if stage['status'] != 'Certified':
        raise ValueError('Phase A must be certified')
    cfg = stage['identity']['config']
    evidence = stage['seeds'][str(seed)]['artifact']
    parent = verified(storage,evidence)
    run,setup = make_run(game,seed,tuple(cfg['width']),cfg['formulation'],cfg['arm'],
                         Experiment(game,seed,'sparse',128,adam='persistent'))
    run.setup = run.fitter.setup = replace(setup,phase='B')
    teacher = attach(run,schedule,require_measured=True)
    cold = run.state
    run.restore(parent,fork=True)
    run.state,run.rounds = cold,0
    origin = dict(fits=run.fits_done, schedule_rounds=run.schedule_rounds,
                  playing_adam_steps=run.fitter.adam_steps, strategic_rounds=0)
    output.mkdir(parents=True,exist_ok=True)
    progress = output/'latest.json'
    checkpoint = None
    forward_calls = 0

    def counted_forward(*_):
        nonlocal forward_calls
        forward_calls += 1

    hooks = [run.playing.register_forward_hook(counted_forward)]
    if run.current_net is not None:
        hooks.append(run.current_net.register_forward_hook(counted_forward))
    lifetime = dict(train_neural_calls=0, evaluation_neural_calls=0, phase_wall_seconds=0.)
    start_fit, rows = 0, []
    if progress.exists():
        entry = load(progress)
        if entry['parent']!=evidence or entry['phase_origin']!=origin:
            raise ValueError('checkpoint lineage differs')
        checkpoint = verified(output,entry['checkpoint'])
        report = run.restore(checkpoint)['progress']
        teacher.restore(entry['teacher'],run.rounds)
        run.fitter.seconds = report['fit_seconds']
        start_fit = report['fit']
        # Both optimizers and their clocks must come from the same atomic generation.
        if run.rounds != start_fit*run.cfg.batch or run.fitter.adam_steps != origin['playing_adam_steps']+start_fit*run.setup.playing_steps:
            raise ValueError('strategic and neural checkpoint clocks disagree')
        lifetime = {k: report[k] for k in lifetime}
        rows = [load(p) for p in sorted(output.glob('fit-*.json'))
                if int(p.stem.split('-')[-1])<=start_fit]

    for fit in range(start_fit+1,limit+1):
        tick = perf_counter()
        watch = forward_calls
        run.update()
        lifetime['train_neural_calls'] += forward_calls-watch
        watch = forward_calls
        row = run.metrics()
        lifetime['evaluation_neural_calls'] += forward_calls-watch
        lifetime['phase_wall_seconds'] += perf_counter()-tick
        high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row.update(lifetime,seed=seed,optimizer=schedule,fit=fit,phase_origin=origin,
                   phase_adam_steps=run.fitter.adam_steps-origin['playing_adam_steps'],
                   lifetime_fits=run.fits_done,phase_strategic_rounds=run.rounds,
                   native_work=teacher.snapshot()['work'],game_fingerprint=teacher.game_fingerprint,
                   attachment_error=teacher.attachment_error,
                   peak_rss_bytes=high_water if sys.platform=='darwin' else high_water*1024)
        write(output/f'fit-{fit:06d}.json',row)
        rows.append(row)
        if fit%8==0 or fit==limit:
            next_checkpoint = output/f'resume-{fit:06d}.pt.gz'
            run.save(next_checkpoint,row)
            write(progress,dict(checkpoint=component(next_checkpoint,output),parent=evidence,
                                phase_origin=origin,teacher=teacher.snapshot()))
            if checkpoint is not None and checkpoint != next_checkpoint:
                checkpoint.unlink()
            checkpoint = next_checkpoint
    for hook in hooks:
        hook.remove()
    summary = dict(source=evidence,phase_origin=origin,endpoint=rows[-1],
                   peak_rss_bytes=max(row['peak_rss_bytes'] for row in rows),
                   gate=window_result(rows,CONTEXTS,stage['identity']['threshold'],32))
    write(output/'summary.json',summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('storage', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--game', choices=('kuhn','kuhn13'), required=True)
    parser.add_argument('--seed', choices=(0,42), type=int, required=True)
    parser.add_argument('--optimizer', choices=tuple(SCHEDULES), required=True)
    parser.add_argument('--fits', type=int, default=32)
    args = parser.parse_args()
    result = experiment(args.storage,args.output,args.game,args.seed,args.optimizer,args.fits)
    print(args.game,args.seed,args.optimizer,result['gate'],flush=True)
