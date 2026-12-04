# SPDX-License-Identifier: BSL-1.0
"""LD4 tiny-admission C/D/E with one-factor recipe switches (G2 completion campaign).

Defaults reproduce ld4_tiny.run_tiny exactly; config keys:
  belief_route: 'mass' (default) | 'original'
  policy_weight: 'realization' (default) | 'plain'
  lr_clock: 'schedule' (default) | 'x16'  (16*rounds+240, the archived C-blend-1.0 clock)
  steps: playing Adam steps per fit (default 128)
  dual_obs1: add B-dual's observation-1 own-range teacher labels (default False)
  learned_policy: weight of an extra realization-weighted policy KL under learned ranges (default 0)
  belief_scale: multiplier on the (mass-routed) belief loss term (default 1)
"""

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


_REF = None


def run_tiny(config, stage, seed, directory, artifact_root, parent, identity):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=True)
    request = directory/'input.json'
    if request.exists() and load(request)!=identity:
        raise ValueError(f'configuration or dependency mismatch: {directory}')
    write(request,identity)
    key = identifier(identity)
    run, base = make_run(config['game'],seed,tuple(config['width']),config['formulation'],config['arm'],
                         Experiment(config['game'],seed,'sparse',128,adam='persistent'))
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
        losses,_ = route(run.fitter,config.get('belief_route','mass'),mass(run.game,teacher),belief_denominator,1.)
        if config.get('policy_weight','realization')=='realization':
            strategic_loss(run.fitter,run.fitter.losses,realization_weights(run.game,teacher.sigma),policy_denominator)
        if config.get('belief_scale',1.)!=1.:
            inner, k = run.fitter.losses, config['belief_scale']
            def scaled(t, inner=inner, k=k):
                _, terms, out = inner(t)
                terms = dict(terms, belief=k*terms['belief'])
                return sum(w*terms[n] for n, w in run.fitter.weights.items()), terms, out
            run.fitter.losses = scaled
        if config.get('learned_policy',0.):
            # one-factor arm: also supervise the realization-weighted policy KL under the belief head's own ranges
            from audit_ld6_exact_fit_admission import distribution_kl
            inner2, lam = run.fitter.losses, config['learned_policy']
            rw, net, gm = realization_weights(run.game,teacher.sigma), run.playing, run.game
            def with_learned(t, inner2=inner2, lam=lam, rw=rw):
                total, terms, out = inner2(t)
                lo = net(gm.features, t['compatibility'], t['type_mask'], t['legal'], None, need_joint=False)
                lp = (distribution_kl(t['policy'], lo['policy'])*rw).sum()/policy_denominator
                w = run.fitter.weights['policy']
                return total + lam*w*lp, dict(terms, learned_policy=lp), out
            run.fitter.losses = with_learned
        if config.get('dual_obs1'):
            # B-dual's certified observation-1 dual-range labels (repair_ld4_a.RoutedLoss, arm 'B'), added to C:
            # the teacher's own rows and continuation values at obs 1, supervised at the network's own Bayes ranges.
            global _REF
            from repair_ld4_a import OBS, Ref, RoutedLoss, deployment
            if _REF is None:
                _REF = Ref(run.game)
            before,_ = deployment(run,teacher,_REF)
            own = _REF.audit_posterior(before['autonomous_own'][0])
            rows = _REF.rows[(0,)]
            run.fitter.losses = RoutedLoss(run,dict(own=own,teacher_policy_target=teacher.policy_target[rows],
                                                    teacher_continuation={'values':teacher.values[OBS]}),'B',tensors)
        try:
            before = float(run.fitter.losses(tensors)[1]['policy'].detach())
            clock = run.schedule_rounds if config.get('lr_clock','schedule')=='schedule' else 16*run.schedule_rounds+240
            run.fitter.fit(tensors,clock,config.get('steps',128))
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
