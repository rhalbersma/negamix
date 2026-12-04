# SPDX-License-Identifier: BSL-1.0
"""Versioned LP3 C–E transitions with paired predecessor checks."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_ld6_residual_factorial import deployed
from audit_leduc_priority import (CONTEXTS,GATE,adjust,archive,belief_mass,cfg_for,
                                  evaluate,phase_snapshot,policy_mass,restore_archived)
from calibration_neural import resume_metadata
from calibration_state import load
from nnue_loop import Targets


def paired(paths,end,parent_recipe):
    evidence={}
    for seed,path in zip((0,42),paths,strict=True):
        data=[r for r in map(json.loads,path.read_text().splitlines()) if r.get('fit')]
        tail=[r for r in data if end-31<=r['fit']<=end and r.get('recipe')==parent_recipe]
        assert [r['fit'] for r in tail]==list(range(end-31,end+1))
        assert all(r['recipe']==parent_recipe and max(r[k] for k in CONTEXTS)<GATE for r in tail),seed
        assert tail[-1]['checkpoint']['blob']
        evidence[seed]=tail[-1]
    return evidence


def experiment(parent,record,seed,fits,recipe,resume,stage,alpha=None):
    run,base=cfg_for(record['identity'],seed)
    if alpha is None:
        alpha=1 if recipe=='C-full' else 1/4096
    target_override='average' if recipe=='E-avg' else ''
    if resume is None:
        run.setup=run.fitter.setup=replace(base,phase=chr(ord(stage)-1))
        source=restore_archived(run,parent['checkpoint'])
        resume_metadata(run,source['progress'])
        run.snapshot=phase_snapshot(run)
        measured=evaluate(run)
        assert all(abs(measured[k]-parent[k])<1e-12 for k in CONTEXTS)
        run.setup=run.fitter.setup=replace(run.setup,phase=stage,target=target_override)
        bden=float(belief_mass(run.game,run.snapshot).sum())
        pden=float(policy_mass(run.game,run.snapshot).sum())
        progress=dict(checkpoint=parent['checkpoint'],recipe=recipe,seed=seed,parent_fit=parent['fit'],
                      frozen_teacher=False,game='lp3',starting_adam=run.fitter.adam_steps,
                      starting_rounds=run.rounds,baseline=measured,alpha=alpha)
        fit_start=0
    else:
        run.setup=run.fitter.setup=replace(base,phase=stage,target=target_override)
        source=restore_archived(run,resume['checkpoint'])
        metadata=source['calibration_experiment']
        progress=metadata['input']
        assert progress['checkpoint']==parent['checkpoint'] and metadata['recipe']==recipe
        resume_metadata(run,source['progress'])
        run.snapshot=phase_snapshot(run)
        measured=evaluate(run)
        assert all(abs(measured[k]-resume[k])<1e-12 for k in CONTEXTS)
        bden,pden=metadata['belief_denominator'],metadata['policy_denominator']
        random.setstate(metadata['rng']['python'])
        np.random.set_state(metadata['rng']['numpy'])
        torch.set_rng_state(metadata['rng']['torch'])
        fit_start=resume['fit']
    print(json.dumps(dict(progress,resume_fit=fit_start),allow_nan=False),flush=True)
    for fit in range(fit_start+1,fits+1):
        t=perf_counter()
        fitter=run.fitter
        original=fitter.losses
        perform=fitter.fit
        default_read=run.read
        exact=run.backend.exploit
        pre=run.state[0].copy()
        old_playing=run.playing_proposal
        proposed=old_playing() if stage=='E' else default_read(run.current_net)
        candidate=(1-alpha)*pre+alpha*proposed
        before=exact(pre)
        after=exact(candidate)
        full=exact(proposed)
        def read(net):
            if net is run.current_net:
                return candidate.copy()
            return default_read(net)
        def fitting(self,tensors,rounds,steps):
            snap=phase_snapshot(run)
            with torch.no_grad():
                own=deployed(run,snap,'own')
            extra=torch.from_numpy(Targets(run.game,own).ranges)
            adjust(self,original,belief_mass(run.game,snap),policy_mass(run.game,snap),bden,pden,extra)
            try:
                return perform(tensors,rounds,steps)
            finally:
                self.losses=original
        run.read=read
        if stage=='E':
            run.playing_proposal=lambda: candidate.copy()
        fitter.fit=MethodType(fitting,fitter)
        try:
            run.update()
        finally:
            run.read=default_read
            run.playing_proposal=old_playing
            fitter.fit=perform
        row=dict(**evaluate(run),fit=fit,recipe=recipe,game='lp3',seed=seed,adam=fitter.adam_steps,
                 proposal_adam=run.adam_steps,teacher_rounds=run.rounds,proposal_before=before,
                 proposal_after=after,raw_proposal_exploit=full,admitted=True,alpha=alpha,
                 admission_tv=float((.5*np.abs(pre-candidate).sum(1)).mean()),
                 teacher_drift_max=float((.5*np.abs(pre-run.state[0]).sum(1)).max()),
                 target_kind=run.setup.target_kind(), elapsed_s=perf_counter()-t)
        if fit in (16,32,fits) and recipe!='C-full':
            row['checkpoint']=archive(run,stage,recipe,row,progress,bden,pden)
        print(json.dumps(row,allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('traces',type=Path,nargs=2)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--parent-fit',type=int,required=True)
    parser.add_argument('--fits',type=int,default=4)
    parser.add_argument('--recipes',nargs='+',choices=('C-full','C-tiny','D-tiny','E-tiny','E-avg'))
    parser.add_argument('--resume-trace',type=Path)
    parser.add_argument('--stage',choices=('C','D','E'),default='C')
    args=parser.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    previous={'C':'B3R','D':'C-tiny','E':'D-tiny'}[args.stage]
    parent=paired(args.traces,args.parent_fit,previous)[seed]
    record=load(args.matrix)['games']['lp3']['B']
    recipes=args.recipes or (('C-full','C-tiny') if args.stage=='C' else (args.stage+'-tiny',))
    for recipe in recipes:
        resume=None
        if args.resume_trace is not None:
            rows=[row for row in map(json.loads,args.resume_trace.read_text().splitlines())
                  if row.get('recipe')==recipe and row.get('fit') and row.get('checkpoint')]
            resume=max(rows,key=lambda x:x['fit'])
        experiment(parent,record,seed,args.fits,recipe,resume,args.stage)


if __name__=='__main__':
    main()
