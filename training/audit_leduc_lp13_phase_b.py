# SPDX-License-Identifier: BSL-1.0
"""LP13 Phase B entry from a paired certified A3R exact-range window."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_leduc_priority import GATE,adjust,archive,cfg_for,evaluate,phase_snapshot,policy_mass,restore_archived
from calibration_neural import resume_metadata
from calibration_state import load
from nnue_loop import Targets,action_values,deployed_policy,deployed_policy_log


def certified(paths,end):
    evidence={}
    for seed,path in zip((0,42),paths,strict=True):
        candidates=[r for r in map(json.loads,path.read_text().splitlines()) if r.get('fit')]
        tail=[r for r in candidates if end-31<=r['fit']<=end]
        assert [r['fit'] for r in tail]==list(range(end-31,end+1))
        assert all(r['recipe']=='A3R' and r['autonomous_own']<GATE for r in tail)
        evidence[seed]=tail[-1]
    return evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('traces',type=Path,nargs=2)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--parent-fit',type=int,required=True)
    parser.add_argument('--fits',type=int,default=16)
    parser.add_argument('--resume-trace',type=Path)
    parser.add_argument('--warm-teacher-trace',type=Path)
    parser.add_argument('--warm-at',type=int,default=32)
    parser.add_argument('--freeze-replay',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    parent=certified(args.traces,args.parent_fit)[seed]
    record=load(args.matrix)['games']['lp13']['A']
    run,base=cfg_for(record['identity'],seed)
    cold=tuple(x.copy() for x in run.state)
    fit_start=0
    recipe='LP13-BR'
    teacher_parent=None
    warm=None
    if args.warm_teacher_trace is not None:
        row=next(r for r in map(json.loads,args.warm_teacher_trace.read_text().splitlines())
                 if r.get('fit')==args.warm_at and r.get('checkpoint'))
        run.setup=run.fitter.setup=replace(base,phase='B',freeze_teacher=False)
        restore_archived(run,row['checkpoint'])
        warm=(tuple(x.copy() for x in run.state),run.rounds)
        assert abs(evaluate(run)['exact_average']-row['exact_average'])<1e-12
        teacher_parent=row['checkpoint']
        recipe='LP13-BR-delayed'
    if args.resume_trace is None:
        run.setup=run.fitter.setup=replace(base,phase='A',freeze_teacher=True)
        source=restore_archived(run,parent['checkpoint'])
        resume_metadata(run,source['progress'])
        run.snapshot=phase_snapshot(run)
        parent_score=evaluate(run)
        assert abs(parent_score['autonomous_own']-parent['autonomous_own'])<1e-12
        denominator=source['calibration_experiment']['policy_denominator']
        # Preserve the established B reset of the independent teacher only.
        run.setup=run.fitter.setup=replace(base,phase='B',freeze_teacher=False)
        run.state,run.rounds=(cold,0) if warm is None else warm
        run.snapshot=phase_snapshot(run)
        progress=dict(game='lp13',recipe=recipe,seed=seed,checkpoint=parent['checkpoint'],
                      parent_fit=parent['fit'],starting_adam=run.fitter.adam_steps,
                      A_endpoint=parent_score,start=evaluate(run),teacher_parent=teacher_parent)
    else:
        saved=[r for r in map(json.loads,args.resume_trace.read_text().splitlines()) if r.get('fit') and r.get('checkpoint')]
        row=max(saved,key=lambda r:r['fit'])
        fit_start=row['fit']
        run.setup=run.fitter.setup=replace(base,phase='B',freeze_teacher=False)
        source=restore_archived(run,row['checkpoint'])
        resume_metadata(run,source['progress'])
        run.snapshot=phase_snapshot(run)
        assert abs(evaluate(run)['autonomous_own']-row['autonomous_own'])<1e-12
        meta=source['calibration_experiment']
        progress=meta['input']
        assert progress['checkpoint']==parent['checkpoint']
        denominator=meta['policy_denominator']
        recipe=meta['recipe']
        random.setstate(meta['rng']['python'])
        np.random.set_state(meta['rng']['numpy'])
        torch.set_rng_state(meta['rng']['torch'])
    if args.freeze_replay:
        assert args.resume_trace is not None
        run.setup=run.fitter.setup=replace(run.setup,freeze_teacher=True)
        recipe='LP13-BR-frozen'
        progress=dict(progress,recipe=recipe,frozen_at_teacher_round=run.rounds)
    print(json.dumps(dict(progress,resume_fit=fit_start),allow_nan=False),flush=True)
    last=run.snapshot
    for fit in range(fit_start+1,args.fits+1):
        t=perf_counter()
        fitter=run.fitter
        original=fitter.losses
        normal=fitter.fit
        def fitting(self,target,rounds,steps):
            snapshot=phase_snapshot(run)
            with torch.no_grad():
                q=action_values(run.game,deployed_policy(run.game,run.playing,'own')[0])
                own,_=deployed_policy_log(run.game,run.playing,'own',run.setup,values=q)
            ranges=torch.from_numpy(Targets(run.game,own).ranges)
            adjust(self,original,None,policy_mass(run.game,snapshot),None,denominator,ranges)
            try:
                return normal(target,rounds,steps)
            finally:
                self.losses=original
        fitter.fit=MethodType(fitting,fitter)
        try:
            run.update()
        finally:
            fitter.fit=normal
        projection_drift=.5*np.abs(last.policy_target-run.snapshot.policy_target).sum(-1)
        last=run.snapshot
        r=dict(**evaluate(run),teacher_drift_mean=float(projection_drift.mean()),
               teacher_drift_max=float(projection_drift.max()),game='lp13',recipe=recipe,seed=seed,fit=fit,adam=fitter.adam_steps,
               teacher_rounds=run.rounds,elapsed_s=perf_counter()-t)
        if fit%32==0 or fit==args.fits:
            r['checkpoint']=archive(run,'B',recipe,r,progress,None,denominator)
        print(json.dumps(r,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
