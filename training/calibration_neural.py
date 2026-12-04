# SPDX-License-Identifier: BSL-1.0
"""Resumable per-seed work on a single certified-dependency neural rung."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from calibration_state import component, identifier, load, window_result, write
from nnue_capacity_ladder import cpu_inference, frozen_teacher, make_run
from nnue_loop import Experiment


def traces(folder, last):
    return [load(p) for p in sorted(folder.glob('fit-*.json')) if int(p.stem.split('-')[-1]) <= last]


def resume_metadata(run, saved):
    run.fitter.seconds = saved['fit_seconds']
    run.training_passes = saved['training_passes']
    run.training_seconds = saved['training_seconds']
    run.started = perf_counter()


def run_seed(cfg, stage, seed, folder, artifact_root, teacher, parent, contexts, target,
             window, budget, identity, retreat=False):
    """Run one rung up to an absolute fit limit, keeping the previous stage immutable."""
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    metadata_path = folder/'input.json'
    if metadata_path.exists() and load(metadata_path) != identity:
        raise ValueError(f'configuration or dependency mismatch: {folder}')
    write(metadata_path, identity)
    journal = folder/'progress.json'
    checkpoint = folder/'resume.pt.gz'
    run, base = make_run(cfg['game'], seed, tuple(cfg['width']), cfg['formulation'], cfg['arm'],
                         Experiment(cfg['game'], seed, 'sparse', 128, adam='persistent'))
    cold = tuple(x.copy() for x in run.state)
    run.setup = run.fitter.setup = replace(base, phase=stage, freeze_teacher=(stage == 'A' or retreat))
    run.snapshot = run.last_deployed = None
    local_fit = 0
    if checkpoint.exists():
        saved = run.restore(checkpoint)['progress']
        if saved['identity'] != identifier(identity):
            raise ValueError('resume state has a different lineage')
        local_fit = saved['fit']
        write(folder/f'fit-{local_fit:06d}.json', saved)
        resume_metadata(run, saved)
    elif parent is not None:
        previous = run.restore(parent, fork=True)['progress']
        resume_metadata(run, previous)
        if stage == 'B' and not retreat:
            run.state = cold
            run.rounds = 0
    elif stage == 'A':
        state, rounds, _ = frozen_teacher(Path(cfg['teacher_root']),
                                           'leduc' if cfg['game']=='lp3' else cfg['game'],
                                           teacher if cfg['game'] in ('ld4', 'lp13') else None)
        run.state, run.rounds = tuple(x.copy() for x in state), rounds
    else:
        raise ValueError('no certified predecessor')
    records = traces(folder, local_fit)
    milestones = {2**power for power in range(budget.bit_length())}
    while local_fit < budget and not window_result(records, contexts, target, window)['passed']:
        run.update()
        local_fit += 1
        detail = local_fit in milestones or local_fit == budget
        row = run.checkpoint_metrics() if detail else run.metrics()
        row.update(seed=seed, stage=stage, fit=local_fit, identity=identifier(identity),
                   training_passes=run.training_passes, training_seconds=run.training_seconds)
        records.append(row)
        review = window_result(records, contexts, target, window)
        if detail or review['passed']:
            if not detail:
                detail_row = run.checkpoint_metrics()
                detail_row.update(row)
                row.update(detail_row)
            dense = (run.playing.shared, run.playing.belief, run.playing.strategic,
                     run.playing.value, run.playing.policy)
            row.update(cpu_inference(run))
            row.update(parameters=sum(p.numel() for p in run.playing.parameters()),
                       dense_macs=sum(layer.weight.numel() for layer in dense),
                       weight_bytes=sum(p.numel()*p.element_size() for p in run.playing.parameters()))
        if detail or review['passed'] or local_fit % 8 == 0:
            run.save(checkpoint, row)
        write(folder/f'fit-{local_fit:06d}.json', row)
        if detail or review['passed']:
            print(cfg['game'], stage, seed, local_fit, round(max(row[k] for k in contexts)*1000, 5),
                  'milli', flush=True)
        if review['passed']:
            break
    result = dict(artifact=component(checkpoint, artifact_root), fit=local_fit,
                  gate=window_result(records, contexts, target, window))
    write(journal, result)
    return result, records
