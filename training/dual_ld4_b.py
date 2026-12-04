# SPDX-License-Identifier: BSL-1.0
"""Bounded moving-teacher continuation with fresh dual-range labels at LD4 observation 1."""
import argparse,hashlib,os
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from calibration_neural import resume_metadata
from calibration_state import CONTEXTS, component, load, window_result, write
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, snapshot_targets
from repair_ld4_a import OBS, Ref, RoutedLoss, action_data, deployment

def run(root,seed,arm,limit):
    start=root/'B'/str(seed)/'resume.pt.gz'
    certificate=load(root/'B'/'result.json')
    assert component(start,root)['sha256']==certificate['seeds'][str(seed)]['checkpoint']['sha256']
    dest=root/f'B-{arm}'/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    records=[load(p) for p in sorted(dest.glob('fit-*.json'))]
    run,base=make_run('ld4',seed,(256,64),'negamix','equal',Experiment('ld4',seed,'sparse',128,adam='persistent'))
    run.setup=run.fitter.setup=replace(base,phase='B')
    state=run.restore(dest/'resume.pt.gz' if records else start)['progress']
    resume_metadata(run,state)
    check_origin=component(start,root)['sha256']
    if records:
        assert records[-1]['origin']==check_origin and records[-1]['repair']==arm
    run.snapshot=run.last_deployed=None
    oracle=Ref(run.game)
    rows=oracle.rows[(0,)]
    saved_fit=run.fitter.fit
    telemetry={}
    def fit(tensors,clock,steps):
        if arm=='same':
            return saved_fit(tensors,clock,steps)
        snap=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
        before,_=deployment(run,snap,oracle)
        own=oracle.audit_posterior(before['autonomous_own'][0])
        teacher=oracle.audit_posterior(snap.sigma)
        routed=RoutedLoss(run,dict(own=own,teacher_policy_target=snap.policy_target[rows],
                                 teacher_continuation={'values':snap.values[OBS]}),'B',tensors)
        telemetry.update(own_range=own['ranges'].tolist(),teacher_range=teacher['ranges'].tolist(),
                         posterior_tv=float(.5*np.abs(own['joint']-teacher['joint']).sum()),
                         dual_gradient=routed.gradient())
        run.fitter.losses=routed
        try:
            return saved_fit(tensors,clock,steps)
        finally:
            run.fitter.losses=routed.base
    run.fitter.fit=fit
    begun=perf_counter()
    for i in range(len(records)+1,limit+1):
        previous=run.snapshot or snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
        run.update()
        evals,_=deployment(run,run.snapshot,oracle)
        row=run.metrics()
        assert max(abs(row[k]-evals[k][3]) for k in CONTEXTS)<2e-13
        row.update(seed=seed,fit=i,repair=arm,origin=check_origin,diagnostic=dict(telemetry),
                   training_passes=run.training_passes,training_seconds=run.training_seconds,
                   observation_target_drift=(.5*np.abs(run.snapshot.policy_target[rows]-
                                                      previous.policy_target[rows]).sum(1)).tolist())
        records.append(row)
        review=window_result(records,CONTEXTS,.001)
        run.save(dest/'resume.pt.gz',row)
        write(dest/f'fit-{i:06}.json',row)
        if review['passed']:
            break
    recent=records[-32:]
    last=recent[-1]
    result=dict(gate=window_result(records,CONTEXTS,.001),fit=last['fit'],
                endpoint={k:last[k]*1000 for k in CONTEXTS},
                window_max={k:max(r[k] for r in recent)*1000 for k in CONTEXTS},
                window_median={k:median(r[k] for r in recent)*1000 for k in CONTEXTS},
                rounds=last['rounds'],adam_steps=last['adam_steps'],seconds=perf_counter()-begun,
                checkpoint=component(dest/'resume.pt.gz',root))
    write(dest/'summary.json',result)
    print(seed,arm,result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=(0,42))
    p.add_argument('--arm',choices=('same','dual'),required=True)
    p.add_argument('--fits',type=int,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(Path(os.environ['LD_LATE']),a.seed,a.arm,a.fits)
