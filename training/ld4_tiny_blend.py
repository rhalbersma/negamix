# SPDX-License-Identifier: BSL-1.0
"""Transfer LD6's accumulator-preserving Played recipe to LD4."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_ld6_belief_conditioning import mass, route
from audit_ld6_exact_fit_admission import BUDGET, realization_weights, restore_slice, snap, strategic_loss
from audit_ld6_phase_next import score
from audit_ld6_target_sensitivity import ALPHA, teacher_target
from calibration_neural import resume_metadata, traces
from calibration_state import CONTEXTS, WINDOW, component, identifier, load, window_result, write
from nnue_capacity_ladder import make_run
from nnue_loop import ClosedLoop, Experiment


def run_tiny(config, stage, seed, directory, artifact_root, parent, identity):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=True)
    request = directory/'input.json'
    if request.exists() and load(request)!=identity:
        raise ValueError(f'configuration or dependency mismatch: {directory}')
    write(request,identity)
    key = identifier(identity)
    run, base = make_run('ld4',seed,tuple(config['width']),config['formulation'],config['arm'],
                         Experiment('ld4',seed,'sparse',128,adam='persistent'))
    run.setup = run.fitter.setup = replace(base,phase=stage,target='average')
    checkpoint = directory/'resume.pt.gz'
    if checkpoint.exists():
        old = run.restore(checkpoint)['progress']
        if old['identity']!=key:
            raise ValueError('resume checkpoint has a different lineage')
        resume_metadata(run,old)
        start = old['fit']
        if not (directory/f'fit-{start:06d}.json').exists():
            write(directory/f'fit-{start:06d}.json',old)
    elif parent:
        old = run.restore(parent,fork=True)['progress']
        resume_metadata(run,old)
        start = 0
    else:
        raise ValueError('requires a certified predecessor')
    if 'torch_rng' in old:
        torch.set_rng_state(torch.tensor(list(bytes.fromhex(old['torch_rng'])),dtype=torch.uint8))
    run.snapshot = run.last_deployed = None
    if stage=='C' and not start:
        saved, clock = run.state, run.rounds
        teacher = teacher_target(run,clock,saved,run.read(run.current_net),'exact')
        belief_denominator = float(mass(run.game,teacher).sum())
        policy_denominator = float(realization_weights(run.game,teacher.sigma).sum())
        run.state, run.rounds = saved, clock
    else:
        belief_denominator,policy_denominator = old['denominators']
    records = traces(directory,start)
    for fit in range(start+1,WINDOW+1):
        if records and not records[-1]['accepted']:
            break
        started = perf_counter()
        exact = run.state[0].copy()
        proposal = run.playing_proposal() if stage=='E' else run.read(run.current_net)
        inserted = (1-ALPHA)*exact+ALPHA*proposal
        movement = .5*np.abs(inserted-exact).sum(axis=1)
        pre, post, raw = (run.backend.exploit(p) for p in (exact,inserted,proposal))
        begun = perf_counter()
        teacher = teacher_target(run,run.rounds,run.state,proposal,'played')
        run.training_seconds += perf_counter()-begun
        run.training_passes += run.cfg.batch*run.backend.passes_per_round
        incumbent = snap(run)
        run.fits_done += 1
        run.schedule_rounds += run.cfg.batch
        if stage in ('C','D'):
            ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        tensors = teacher.tensors(run.game)
        losses,_ = route(run.fitter,'mass',mass(run.game,teacher),belief_denominator,1.)
        strategic_loss(run.fitter,run.fitter.losses,realization_weights(run.game,teacher.sigma),policy_denominator)
        weighted = run.fitter.losses
        mixture = config['weighted_loss_fraction']
        def blended(t):
            plain, pterms, output = losses(t)
            weighted_loss, wterms, _ = weighted(t)
            return ((1-mixture)*plain+mixture*weighted_loss,
                    {k:(1-mixture)*pterms[k]+mixture*wterms[k] for k in pterms}, output)
        run.fitter.losses = blended if mixture else losses
        try:
            before = float(run.fitter.losses(tensors)[1]['policy'].detach())
            run.fitter.fit(tensors,run.schedule_rounds if config['weighted_loss_fraction']<1 else 16*run.schedule_rounds+240,128)
            after = float(run.fitter.losses(tensors)[1]['policy'].detach())
        finally:
            run.fitter.losses = losses
        scores = score(run,teacher)
        accepted = after<before and max(scores[k] for k in CONTEXTS)<BUDGET
        row = dict(scores,seed=seed,stage=stage,fit=fit,identity=key,rounds=run.rounds,
                   seconds=run.elapsed+perf_counter()-run.started,fit_seconds=run.fitter.seconds,
                   training_seconds=run.training_seconds,training_passes=run.training_passes,
                   adam_steps=run.fitter.adam_steps,proposal_adam_steps=run.adam_steps,
                   accepted=accepted,policy_merit_before=before,policy_merit_after=after,
                   alpha=ALPHA,proposal_gain_before=pre,proposal_gain_after=post,raw_proposal=raw,
                   proposal_tv_mean=float(movement.mean()),proposal_tv_max=float(movement.max()),
                   denominators=[belief_denominator,policy_denominator],elapsed_s=perf_counter()-started,
                   torch_rng=torch.get_rng_state().numpy().tobytes().hex())
        if not accepted:
            run.save(directory/'rejected-candidate.pt.gz',row)
            restore_slice(run,incumbent)
        if fit%8==0 or not accepted:
            run.save(checkpoint,row)
        write(directory/f'fit-{fit:06d}.json',row)
        records.append(row)
        if fit%8==0 or not accepted:
            print('ld4',stage,seed,fit,max(scores[k] for k in CONTEXTS)*1000,accepted,flush=True)
    return dict(artifact=component(checkpoint,artifact_root),fit=records[-1]['fit'],
                gate=window_result(records,CONTEXTS,BUDGET)),records
