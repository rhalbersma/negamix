# SPDX-License-Identifier: BSL-1.0
"""Paired fixed-capacity LP3 and LP13 calibration diagnostics."""
import argparse
import base64
from dataclasses import asdict,replace
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_ld6_transition import digest, optimizers
from calibration_neural import resume_metadata
from calibration_state import load, verified
from closed_loop_cfr import Experiment
from generic_neural_tree import forward
from logspace import log_posterior
from negamix_nnue import distribution_kl
from nnue_capacity_ladder import make_run
from nnue_loop import Targets,action_values,deployed_policy,deployed_policy_log,snapshot_targets

CONTEXTS=('teacher_conditioned','autonomous_own','autonomous_learned')
GATE=.001


def belief_mass(game,snapshot):
    joint,lz,_=log_posterior(game,snapshot.log_reach)
    assert np.array_equal(snapshot.possible,np.isfinite(lz))
    assert np.allclose(joint,snapshot.joint,rtol=0,atol=1e-14)
    return torch.from_numpy(np.exp(lz))


def policy_mass(game,snapshot):
    _,owners,info,chance,*_=game.tree
    reach=forward(snapshot.sigma,game.tree)
    rows=owners>=0
    values=np.bincount(info[rows],weights=chance[rows]*reach[rows,owners[rows]],minlength=len(game.row_obs))
    padded=np.zeros((len(game.seat),2,game.channels))
    padded[game.row_obs,game.seat[game.row_obs],game.row_rank]=values
    return torch.from_numpy(padded)


def adjust(fitter,original,belief,policy,bd,pd,extra_ranges=None):
    def losses(self,target):
        total,terms,out=original(target)
        if belief is not None:
            factors=out['factors']
            exact=target['joint']
            if factors is None:
                rows=distribution_kl(exact.flatten(1),out['joint'].flatten(1))
            else:
                rows=distribution_kl(exact.sum(2),factors[0])+distribution_kl(exact.sum(1),factors[1])
            terms=dict(terms,belief=(rows*belief).sum()/bd)
        if policy is not None:
            rows=distribution_kl(target['policy'],out['policy'])*policy
            if extra_ranges is not None:
                alternate=self.net(self.game.features,target['compatibility'],target['type_mask'],
                                   target['legal'],extra_ranges,need_joint=False)
                alternate_rows=distribution_kl(target['policy'],alternate['policy'])*policy
                rows=.5*(rows+alternate_rows)
            terms=dict(terms,policy=rows.sum()/pd)
        if belief is None and policy is None:
            return total,terms,out
        return sum(self.weights[k]*v for k,v in terms.items()),terms,out
    fitter.losses=MethodType(losses,fitter)


def evaluate(run):
    result=run.metrics()
    keys=[*CONTEXTS,'exact_current','exact_average','teacher_average','teacher_untrembled',
          'belief_tv_max_teacher','belief_tv_weighted_teacher','belief_kl_mean_teacher',
          'policy_tv_mean_snapshot','policy_tv_max_snapshot','policy_kl_mean_snapshot']
    return {k:result[k] for k in keys if k in result}


def cfg_for(identity,seed):
    cfg=identity['config']
    return make_run(cfg['game'],seed,tuple(cfg['width']),cfg['formulation'],cfg['arm'],
                    Experiment(cfg['game'],seed,'sparse',128,adam='persistent'))


def phase_snapshot(run):
    return snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)


def archive(run,stage,recipe,record,progress,bd,pd):
    dst=io.BytesIO()
    with gzip.GzipFile(fileobj=dst,mode='wb',compresslevel=3,mtime=0) as f:
        torch.save(dict(cfg=asdict(run.cfg),setup=asdict(run.setup),state=run.state,
                        current=None if run.current_net is None else run.current_net.state_dict(),
                        playing=run.playing.state_dict(),
                        optimizers={label:{part:v.state_dict() for part,v in slots.items()}
                                    for label,slots in run.optimizers.items()},
                        playing_optimizers=optimizers(run)['playing'],
                        progress=dict(record,rounds=run.rounds,seconds=run.elapsed,
                                      proposal_adam_steps=run.adam_steps,adam_steps=run.adam_steps,
                                      fit_seconds=run.fitter.seconds,training_passes=run.training_passes,
                                      training_seconds=run.training_seconds),
                        adam_playing=run.fitter.adam_steps,fits_done=run.fits_done,
                        schedule_rounds=run.schedule_rounds,
                        calibration_experiment=dict(recipe=recipe,stage=stage,input=progress,
                            belief_denominator=bd,policy_denominator=pd,rng=dict(python=random.getstate(),
                                          numpy=np.random.get_state(),torch=torch.get_rng_state()))),f)
    data=dst.getvalue()
    payload=json.dumps(dict(content=base64.b64encode(data).decode('ascii'),encoding='base64')).encode()
    blob=json.loads(subprocess.check_output(['gh','api','repos/rhalbersma/negamix/git/blobs','--input','-'],input=payload))
    assert blob['sha']==hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    return dict(blob=blob['sha'],sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def restore_archived(run,artifact):
    cmd=['gh','api',f"repos/rhalbersma/negamix/git/blobs/{artifact['blob']}"]
    raw=json.loads(subprocess.check_output(cmd))
    data=base64.b64decode(raw['content'])
    assert hashlib.sha256(data).hexdigest()==artifact['sha256']
    fd=os.memfd_create('leduc-calibration-resume')
    try:
        with os.fdopen(os.dup(fd),'wb') as stream:
            stream.write(data)
        return run.restore(Path(f'/proc/self/fd/{fd}'))
    finally:
        os.close(fd)


def arm_run(record,seed,checkpoint,recipe,fits,archive_blobs,resume):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    run,base=cfg_for(record['identity'],seed)
    stage=record['identity']['stage']
    run.setup=run.fitter.setup=replace(base,phase=stage,freeze_teacher=(stage=='A'))
    fit_start=0
    source=record['seeds'][str(seed)]
    if resume is None:
        saved=run.restore(checkpoint)['progress']
        metadata=None
    else:
        saved_full=restore_archived(run,resume['checkpoint'])
        saved=saved_full['progress']
        metadata=saved_full['calibration_experiment']
        parent_recipe=recipe[:-1] if recipe in ('B3R','A3R') else recipe
        assert metadata['recipe'] in (parent_recipe,recipe) and metadata['stage']==stage
        assert metadata['input']['sha256']==source['artifact']['sha256']
        random.setstate(metadata['rng']['python'])
        np.random.set_state(metadata['rng']['numpy'])
        torch.set_rng_state(metadata['rng']['torch'])
        fit_start=resume['fit']
    resume_metadata(run,saved)
    start_snapshot=phase_snapshot(run)
    run.snapshot=start_snapshot
    old=evaluate(run)
    expected=source['gate']['final'] if resume is None else {k:resume[k] for k in CONTEXTS}
    assert all(abs(old[k]-v)<1e-12 for k,v in expected.items()),(recipe,old,expected)
    original=run.fitter.losses
    if metadata is None:
        bd=float(belief_mass(run.game,start_snapshot).sum()) if recipe in ('B2','B4') else None
        pw=policy_mass(run.game,start_snapshot) if recipe in ('B3','B4','A3') else None
        pd=float(pw.sum()) if pw is not None else None
        if pw is not None and run.fitter.objective.policy_reduction=='public-sum':
            valid=float(start_snapshot.tensors(run.game)['policy_weight'].sum())
            pd*=len(run.game.seat)/valid
        progress=dict(game=run.cfg.game,stage=stage,seed=seed,recipe=recipe,sha256=source['artifact']['sha256'],
                      initial_model=digest(run.playing.state_dict()),initial_adam=digest(optimizers(run)['playing']),
                      initial_rounds=run.rounds,initial_adam_steps=run.fitter.adam_steps,baseline=old,
                      belief_denominator=bd,policy_denominator=pd)
    else:
        bd,pd=metadata['belief_denominator'],metadata['policy_denominator']
        progress=dict(metadata['input'])
        if metadata['recipe']!=recipe:
            progress.update(recipe=recipe,previous_recipe=metadata['recipe'],fork_fit=fit_start)
    print(json.dumps(dict(progress,resume_fit=fit_start),allow_nan=False),flush=True)
    total=progress['initial_adam_steps']
    if recipe=='freeze':
        run.setup=run.fitter.setup=replace(run.setup,freeze_teacher=True)
    run.setup=run.fitter.setup=replace(run.setup,playing_steps=256 if recipe=='B1' else 128)
    previous=start_snapshot
    measures=[]
    for fit in range(fit_start+1,fits+1):
        t=perf_counter()
        stats={}
        native_fit=run.fitter.fit
        def fitted(self,target,rounds,steps):
            snapshot=phase_snapshot(run)
            weight_b=belief_mass(run.game,snapshot) if bd is not None else None
            weight_p=policy_mass(run.game,snapshot) if pd is not None else None
            alternate=None
            if recipe in ('B3R','A3R'):
                from audit_ld6_residual_factorial import deployed
                with torch.no_grad():
                    if self.exact_ranges and run.setup.q_source=='self':
                        values=action_values(run.game,deployed_policy(run.game,run.playing,'own')[0])
                        own,_=deployed_policy_log(run.game,run.playing,'own',run.setup,values=values)
                    else:
                        own=deployed(run,snapshot,'own')
                alternate=torch.from_numpy(Targets(run.game,own).ranges)
            adjust(self,original,weight_b,weight_p,bd,pd,alternate)
            try:
                if fit in (1,4,8,fits):
                    stats['gradient']=self.interference(target)
                return native_fit(target,rounds,steps)
            finally:
                self.losses=original
        run.fitter.fit=MethodType(fitted,run.fitter)
        try:
            run.update()
        finally:
            run.fitter.fit=native_fit
        new=run.snapshot
        tv=.5*np.abs(new.policy_target-previous.policy_target).sum(-1)
        previous=new
        stats.update(evaluate(run))
        stats.update(fit=fit,teacher_rounds=run.rounds,adam=run.fitter.adam_steps,
                     new_adam=run.fitter.adam_steps-total,teacher_drift_mean=float(tv.mean()),
                     teacher_drift_max=float(tv.max()),elapsed_s=perf_counter()-t)
        measures.append(stats)
        if archive_blobs and (fit%32==0 or fit==fits):
            stats['checkpoint']=archive(run,stage,recipe,stats,progress,bd,pd)
        print(json.dumps(dict(**stats,recipe=recipe,game=run.cfg.game,seed=seed),allow_nan=False),flush=True)
    contexts=CONTEXTS if not run.fitter.exact_ranges else ('autonomous_own',)
    window=measures[-32:]
    certified=len(window)==32 and all(max(x[k] for k in contexts)<GATE for x in window)
    return dict(certified=certified)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('--game',choices=('lp3','lp13'),required=True)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--recipes',nargs='+',required=True)
    parser.add_argument('--fits',type=int,required=True)
    parser.add_argument('--archive-blobs',action='store_true')
    parser.add_argument('--resume-evidence',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage='B' if args.game=='lp3' else 'A'
    seed=args.seed
    record=load(args.matrix)['games'][args.game][stage]
    info=record['seeds'][str(seed)]['artifact']
    checkpoint=verified(args.runs,info)
    for recipe in args.recipes:
        resume=None
        if args.resume_evidence is not None:
            parent_recipe=recipe[:-1] if recipe in ('B3R','A3R') else recipe
            options=[row for row in map(json.loads,args.resume_evidence.read_text().splitlines())
                     if row.get('recipe') in (parent_recipe,recipe) and row.get('seed')==seed and row.get('checkpoint')]
            resume=max(options,key=lambda row:(row['fit'],row['recipe']==recipe))
        arm_run(record,seed,checkpoint,recipe,args.fits,args.archive_blobs,resume)
    verified(args.runs,info)


if __name__=='__main__':
    main()
