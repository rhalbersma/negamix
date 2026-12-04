# SPDX-License-Identifier: BSL-1.0
"""Paired bounded moving-teacher audit of own-reach-weighted supervision."""
import argparse
import base64
from dataclasses import asdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from audit_ld6_belief_conditioning import mass, route
from audit_ld6_exact_fit_admission import BUDGET,CONTEXTS,fingerprint,realization_weights,restore_slice,snap,strategic_loss
from audit_ld6_target_sensitivity import ALPHA,teacher_target
from audit_ld6_transition import digest,metrics,restored
from calibration_neural import resume_metadata
from calibration_state import load, verified
from nnue_loop import ClosedLoop


def archive(run,fit,scores,artifact,mass_denom,policy_denom,recipe="own-realization-policy-mass-belief-v1"):
    """Serialize a standard loop checkpoint plus versioned experiment metadata."""
    from audit_ld6_transition import optimizers

    buffer=io.BytesIO()
    with gzip.GzipFile(fileobj=buffer,mode='wb',compresslevel=3,mtime=0) as compressed:
        torch.save(dict(cfg=asdict(run.cfg),setup=asdict(run.setup),state=run.state,
                        current=run.current_net.state_dict(),playing=run.playing.state_dict(),
                        optimizers={label:{part:optimizer.state_dict() for part,optimizer in pair.items()}
                                    for label,pair in run.optimizers.items()},
                        playing_optimizers=optimizers(run)['playing'],
                        progress=dict(scores,rounds=run.rounds,seconds=run.elapsed,
                                      proposal_adam_steps=run.adam_steps,adam_steps=run.adam_steps,
                                      fit_seconds=run.fitter.seconds,training_passes=run.training_passes,
                                      training_seconds=run.training_seconds),
                        adam_playing=run.fitter.adam_steps,fits_done=run.fits_done,
                        schedule_rounds=run.schedule_rounds,
                        experiment=dict(recipe=recipe,phase=run.setup.phase,
                                        alpha=ALPHA,check_after_fit=fit,threshold=BUDGET,parent=artifact,
                                        belief_denominator=mass_denom,policy_denominator=policy_denom,
                                        random_state=random.getstate(),numpy_state=np.random.get_state(),
                                        torch_state=torch.get_rng_state())),compressed)
    data=buffer.getvalue()
    payload=json.dumps(dict(content=base64.b64encode(data).decode('ascii'),encoding='base64')).encode()
    cmd=['gh','api','repos/rhalbersma/negamix/git/blobs','--input','-']
    response=json.loads(subprocess.check_output(cmd,input=payload))
    assert response['sha']==hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    return dict(blob=response['sha'],sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),fit=fit)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('guard',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--fits',type=int,choices=(4,8,16,32),default=4)
    parser.add_argument('--archive-blobs',action='store_true')
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--resume-sha256')
    args=parser.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    stage=load(args.matrix)['games']['ld6']['B']
    artifact=stage['seeds'][str(seed)]['artifact']
    path=verified(args.runs,artifact)
    run,_,_=restored(stage['identity']['config'],seed,'C',path)
    initial_round=run.rounds
    fit_start=0
    if args.resume_checkpoint is None:
        prior=tuple(a.copy() for a in run.state)
        initial_proposal=run.read(run.current_net)
        b=teacher_target(run,initial_round,prior,initial_proposal,'exact')
        mass_denom=float(mass(run.game,b).sum())
        policy_denom=float(realization_weights(run.game,b.sigma).sum())
        run.state=tuple(a.copy() for a in prior)
        run.rounds=initial_round
    else:
        with args.resume_checkpoint.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==args.resume_sha256
        restored_data=run.restore(args.resume_checkpoint)
        resume_metadata(run,restored_data['progress'])
        identity=restored_data['experiment']
        assert identity['recipe']=='own-realization-policy-mass-belief-v1'
        assert identity['parent']==artifact and identity['alpha']==ALPHA and identity['threshold']==BUDGET
        mass_denom,policy_denom=identity['belief_denominator'],identity['policy_denominator']
        random.setstate(identity['random_state'])
        np.random.set_state(identity['numpy_state'])
        torch.set_rng_state(identity['torch_state'])
        fit_start=identity['check_after_fit']
    grid={r['seed']:r for r in map(json.loads,args.guard.read_text().splitlines())}
    reference=next(x for x in grid[seed]['results']['tests'] if x['alpha']==ALPHA)
    for fit in range(fit_start+1,args.fits+1):
        begun=perf_counter()
        round0=run.rounds
        proposal=run.read(run.current_net)
        c=teacher_target(run,round0,run.state,proposal,'played')
        if fit==1:
            assert [digest(x) for x in run.state]==reference['trace']['teacher_state']
        run.snapshot=c
        incumbent=snap(run)
        incumbent_score=metrics(run)
        run.fits_done+=1
        run.schedule_rounds+=run.cfg.batch
        ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        target=c.tensors(run.game)
        old,_=route(run.fitter,'mass',mass(run.game,c),mass_denom,1.)
        strategic_loss(run.fitter,run.fitter.losses,realization_weights(run.game,c.sigma),policy_denom)
        try:
            t=perf_counter()
            score0=float(run.fitter.losses(target)[1]['policy'].detach())
            displacement=run.fitter.fit(target,run.schedule_rounds,128)
            fit_s=perf_counter()-t
            score1=float(run.fitter.losses(target)[1]['policy'].detach())
        finally:
            run.fitter.losses=old
        t=perf_counter()
        scores=metrics(run)
        verify_s=perf_counter()-t
        accepted=max(scores[k] for k in CONTEXTS)<BUDGET and score1<score0
        if not accepted:
            restore_slice(run,incumbent)
            assert fingerprint(snap(run))==fingerprint(incumbent)
        stored=None
        if args.archive_blobs and (fit in (4,8,16,args.fits) or not accepted):
            stored=archive(run,fit,scores if accepted else incumbent_score,artifact,mass_denom,policy_denom)
        print(json.dumps(dict(seed=seed,fit=fit,alpha=ALPHA,checkpoint=artifact,accepted=accepted,
                              incumbent_before=incumbent_score,deployment=scores,
                              starting_proposal_digest=digest(proposal),fit_seconds=fit_s,
                              verification_seconds=verify_s,elapsed_s=perf_counter()-begun,
                              merit_before=score0,merit_after=score1,parameter_displacement=displacement,
                              strategic_rounds=run.rounds-initial_round,proposal_adam_steps=run.adam_steps,
                              attempted_playing_adam=128*fit,incumbent_after=fingerprint(snap(run)),saved_checkpoint=stored),
                         allow_nan=False),flush=True)
        if args.fits==32 and not accepted:
            break
    verified(args.runs,artifact)


if __name__=='__main__':
    main()
