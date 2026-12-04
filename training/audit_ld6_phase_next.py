# SPDX-License-Identifier: BSL-1.0
"""Guarded consecutive LD6 D and E calibration from paired certificates."""
import argparse
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from audit_ld6_belief_conditioning import mass, route
from audit_ld6_exact_fit_admission import BUDGET,CONTEXTS,fingerprint,realization_weights,restore_slice,snap,strategic_loss
from audit_ld6_strategic_moving import archive
from audit_ld6_target_sensitivity import ALPHA,teacher_target
from audit_ld6_transition import digest,metrics,restored
from calibration_neural import resume_metadata
from calibration_state import load,verified
from nnue_loop import ClosedLoop, action_values, deployed_policy_log
from closed_loop_cfr import policy


def read_rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def check_pair(paths,stage):
    rows={}
    for seed,source in zip((0,42),paths,strict=True):
        group=read_rows(source)
        assert [r['fit'] for r in group]==list(range(1,33)),source
        assert all(r['seed']==seed and r['accepted'] and max(r['deployment'][k] for k in CONTEXTS)<BUDGET
                   for r in group)
        current=group[-1]
        assert current['saved_checkpoint'] and current['saved_checkpoint']['fit']==32
        if stage=='D':
            assert current.get('phase','C')=='C'
        else:
            assert current['phase']=='D'
        rows[seed]=current
    return rows


def restore_blob(run,info):
    raw=json.loads(subprocess.check_output(['gh','api',f"repos/rhalbersma/negamix/git/blobs/{info['blob']}"]))
    data=base64.b64decode(raw['content'])
    assert hashlib.sha256(data).hexdigest()==info['sha256']
    fd=os.memfd_create('negamix-ld6-dice-stage')
    try:
        with os.fdopen(os.dup(fd),'wb') as f:
            f.write(data)
        return run.restore(Path(f'/proc/self/fd/{fd}'))
    finally:
        os.close(fd)


def score(run,snapshot):
    """Same exact deployment strategies as metrics(), without repeated TV tensors."""
    game,net,setup=run.game,run.playing,run.setup
    ranges=torch.from_numpy(snapshot.ranges)
    teacher_q=snapshot.action_values
    _,raw=deployed_policy_log(game,net,'learned',setup,values=teacher_q)
    auto_q=action_values(game,np.exp(raw['log_policy_rows'])) if setup.q_source=='self' else teacher_q
    scores={}
    for name,mode,q in zip(CONTEXTS,('snapshot','own','learned'),(teacher_q,auto_q,auto_q),strict=True):
        strategy,_=deployed_policy_log(game,net,mode,setup,ranges,values=q)
        scores[name]=run.backend.exploit(strategy)
    scores.update(exact_current=run.backend.exploit(run.state[0]),
                  exact_average=run.backend.exploit(policy(run.state[2],game.game.counts)),
                  teacher_average=run.backend.exploit(snapshot.sigma),
                  teacher_untrembled=run.backend.exploit(snapshot.policy_target))
    return scores


def phase(args,stage_record,parent,artifact,source,recipe,end):
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    previous='C' if args.stage=='D' else 'D'
    run,_,_=restored(stage_record['identity']['config'],seed,previous,source)
    if args.resume is None:
        saved=restore_blob(run,parent['saved_checkpoint'])
        manifest=saved['experiment']
        assert manifest['check_after_fit']==32 and manifest['phase']==previous
        got=metrics(run)
        assert all(abs(got[k]-parent['deployment'][k])<1e-12 for k in CONTEXTS)
        start=0
        rounds0=run.rounds
        adam0=run.fitter.adam_steps
        proposal0=run.adam_steps
    else:
        prefix=read_rows(args.resume)
        checkpoint=prefix[-1]
        run.setup=run.fitter.setup=replace(run.setup,phase=args.stage,target='average' if recipe=='E-avg' else '')
        saved=restore_blob(run,checkpoint['saved_checkpoint'])
        manifest=saved['experiment']
        assert manifest['recipe']==recipe and manifest['phase']==args.stage
        assert checkpoint['parent_checkpoint']==parent['saved_checkpoint']
        assert all(r['accepted'] for r in prefix)
        start=checkpoint['fit']
        rounds0=checkpoint['rounds0']
        adam0=checkpoint['adam0']
        proposal0=checkpoint['proposal0']
    assert manifest['alpha']==ALPHA and manifest['threshold']==BUDGET and manifest['parent']==artifact
    resume_metadata(run,saved['progress'])
    mass_denom=manifest['belief_denominator']
    policy_denom=manifest['policy_denominator']
    torch.set_rng_state(manifest['torch_state'])
    np.random.set_state(manifest['numpy_state'])
    random.setstate(manifest['random_state'])
    run.setup=run.fitter.setup=replace(run.setup,phase=args.stage,target='average' if recipe=='E-avg' else '')
    for fit in range(start+1,end+1):
        tick=perf_counter()
        before=run.state[0].copy()
        proposal=run.read(run.current_net) if args.stage=='D' else run.playing_proposal()
        candidate=(1-ALPHA)*before+ALPHA*proposal
        pre=run.backend.exploit(before)
        inserted=run.backend.exploit(candidate)
        raw=run.backend.exploit(proposal)
        movement=.5*np.abs(before-candidate).sum(1)
        c=teacher_target(run,run.rounds,run.state,proposal,'played')
        run.training_passes+=run.cfg.batch*run.backend.passes_per_round
        run.snapshot=c
        incumbent=snap(run)
        run.fits_done+=1
        run.schedule_rounds+=run.cfg.batch
        if args.stage=='D':
            ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        target=c.tensors(run.game)
        prior,_=route(run.fitter,'mass',mass(run.game,c),mass_denom,1.)
        strategic_loss(run.fitter,run.fitter.losses,realization_weights(run.game,c.sigma),policy_denom)
        try:
            t=perf_counter()
            score0=float(run.fitter.losses(target)[1]['policy'].detach())
            displacement=run.fitter.fit(target,run.schedule_rounds,128)
            fit_s=perf_counter()-t
            score1=float(run.fitter.losses(target)[1]['policy'].detach())
        finally:
            run.fitter.losses=prior
        t=perf_counter()
        scores=score(run,c)
        if fit==start+1:
            reference=metrics(run)
            assert all(abs(scores[k]-v)<1e-12 for k,v in reference.items()),(scores,reference)
        check=perf_counter()-t
        accepted=max(scores[k] for k in CONTEXTS)<BUDGET and score1<score0
        if not accepted:
            restore_slice(run,incumbent)
            assert fingerprint(snap(run))==fingerprint(incumbent)
        stored=None
        if fit%8==0 or fit==end or not accepted:
            stored=archive(run,fit,scores if accepted else score(run,c),artifact,mass_denom,policy_denom,recipe)
        print(json.dumps(dict(seed=seed,phase=args.stage,recipe=recipe,fit=fit,alpha=ALPHA,
                              target_kind=run.setup.target_kind(),accepted=accepted,deployment=scores,
                              parent_checkpoint=parent['saved_checkpoint'],proposal_admitted=True,
                              proposal_nc_before=pre,proposal_nc_after=inserted,raw_proposal_nc=raw,
                              proposal_tv_mean=float(movement.mean()),proposal_tv_max=float(movement.max()),
                              proposal_sha=digest(proposal),fit_seconds=fit_s,verification_seconds=check,
                              elapsed_s=perf_counter()-tick,parameter_displacement=displacement,
                              merit_before=score0,merit_after=score1,teacher_rounds=run.rounds,
                              playing_adam_steps=run.fitter.adam_steps,proposal_adam_steps=run.adam_steps,
                              rounds0=rounds0,adam0=adam0,proposal0=proposal0,
                              saved_checkpoint=stored),allow_nan=False),flush=True)
        if not accepted:
            break
    verified(args.runs,artifact)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('parents',type=Path,nargs=2)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--stage',choices=('D','E'),required=True)
    parser.add_argument('--fits',type=int,choices=(4,8,16,24,32),default=32)
    parser.add_argument('--current-control',action='store_true')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage_record=load(args.matrix)['games']['ld6']['B']
    artifact=stage_record['seeds'][str(args.seed)]['artifact']
    source=verified(args.runs,artifact)
    parent=check_pair(args.parents,args.stage)[args.seed]
    recipe='D-tiny' if args.stage=='D' else ('E-current' if args.current_control else 'E-avg')
    phase(args,stage_record,parent,artifact,source,recipe,args.fits)


if __name__=='__main__':
    main()
