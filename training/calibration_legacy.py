# SPDX-License-Identifier: BSL-1.0
"""Revalidate the historical LP3 frozen-teacher window without rerunning training."""
import argparse
from dataclasses import asdict, replace
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from calibrate import NEURAL_FILES, ROOT
from calibration_state import (CONTEXTS, SEEDS, WINDOW, check_catalog_record, component, dependencies,
                               identifier, load, paired_gate, verified, write)
from nnue_capacity_ladder import frozen_teacher, make_run
from nnue_loop import Experiment, Setup, snapshot_targets

REVISION = 'f94731b1b58f8408cfb19f98d62aa703f5d5debc'


def source(repo, path):
    return subprocess.check_output(['git','-C',str(repo),'show',f'{REVISION}:{path}'])


def revalidate(args):
    torch.set_num_threads(1)
    games = load(args.evidence/'catalog.json')['games']['lp3']
    g0 = check_catalog_record(games['G0'],ROOT,args.evidence)
    g1 = check_catalog_record(games['G1'],ROOT,args.evidence,g0)
    if g0['status']!='Certified' or g1['status']!='Certified':
        raise ValueError('LP3 must have verified G0 and G1')
    ref = load(verified(args.evidence,g1['artifacts'][0]))
    verified(args.teacher_root,ref['teacher'])
    exact, teacher_rounds, _ = frozen_teacher(args.teacher_root,'leduc',None)
    cfg = dict(game='lp3',width=[256,64],formulation='negamix',arm='equal',optimizer='pdcfr+',
               teacher=ref['teacher'],dependencies=dependencies(ROOT,NEURAL_FILES))
    key = dict(config=cfg,stage='A',parent=identifier(g1),threshold=.001,window=WINDOW)
    out = args.output/'lp3'/identifier(cfg)[:16]/'A'
    traces, seeds = {},{}
    for seed in SEEDS:
        path = f'results/quantal-logspace/A4-quantal-log/leduc-{seed}'
        raw = source(args.repo,f'{path}/checkpoint.pt.gz')
        data = torch.load(BytesIO(gzip.decompress(raw)),weights_only=False)
        history = [json.loads(row) for row in gzip.decompress(source(args.repo,f'{path}/trace.jsonl.gz')).splitlines()]
        end = history[-1]['fit']
        if (end != 512 or data['adam_playing'] != 128*end or
                not all(np.array_equal(a,b) for a,b in zip(exact,data['state'],strict=True)) or
                data['progress']['rounds'] != teacher_rounds):
            raise ValueError('historical checkpoint has incompatible teacher or optimizer clock')
        experiment = Experiment('lp3',seed,'sparse',128,adam='persistent')
        if Experiment(**dict(data['cfg'],game='lp3')) != experiment or data['cfg']['game'] != 'leduc':
            raise ValueError('historical run configuration differs')
        run,base = make_run('lp3',seed,(256,64),'negamix','equal',experiment)
        if Setup(**data['setup']) != replace(base,phase='A'):
            raise ValueError('historical target or perturbation differs')
        run.setup = run.fitter.setup = replace(base,phase='A',freeze_teacher=True)
        data['cfg'] = asdict(experiment)
        data['setup'] = asdict(run.setup)
        # Historical phase_a fitted the frozen tensor batch directly with round = 17*k.
        data['fits_done'],data['schedule_rounds'] = end,17*end
        data['progress'].update(training_passes=0,training_seconds=0.)
        local = out/str(seed)
        local.mkdir(parents=True,exist_ok=True)
        checkpoint = local/'resume.pt.gz'
        with gzip.open(checkpoint,'wb',compresslevel=3) as stream:
            torch.save(data,stream)
        run.restore(checkpoint)
        run.snapshot = snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
        observed = run.metrics()
        np.testing.assert_allclose([observed[k] for k in CONTEXTS],[history[-1][k] for k in CONTEXTS],
                                   rtol=0.,atol=2e-12)
        traces[seed] = history[-WINDOW:]
        window = local/'window.json'
        write(window,traces[seed])
        seeds[str(seed)] = dict(artifact=component(checkpoint,args.output),
                                window_artifact=component(window,args.output),
                                work=dict(adam_steps=data['adam_playing'],fit_seconds=history[-1]['fit_seconds']),
                                source_revision=REVISION,source_path=path)
    gate = paired_gate(traces,CONTEXTS,.001)
    if not gate['passed']:
        raise ValueError('historical LP3 window does not pass')
    for seed,data in seeds.items():
        data['gate'] = gate['seeds'][seed]
    write(out/'certificate.json',dict(status='Certified',identity=key,seeds=seeds,
                                     reason='archived 32-fit windows and current endpoint reproduced',
                                     backend='PyTorch FP64 and Numba',certification_window=WINDOW))
    print('LP3 archived A certificate imported',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo','evidence','teacher-root','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    revalidate(parser.parse_args())


if __name__ == '__main__':
    main()
