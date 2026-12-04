# SPDX-License-Identifier: BSL-1.0
"""LD6 residual target factorial with fixed mass-weighted C belief loss."""
import argparse
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from audit_ld6_belief_conditioning import mass, route, moment_snapshot, moment_delta, strategy, routed_belief_strata
from audit_ld6_target_factorial import hybrid
from audit_ld6_target_sensitivity import ALPHA, teacher_target
from audit_ld6_transition import digest,metrics,optimizers,restored
from calibration_state import load,verified
from generic_neural_tree import forward
from nnue_loop import action_values, deployed_policy_log, snapshot_targets

CONTEXTS=('teacher_conditioned','autonomous_own','autonomous_learned')
BUDGET=1e-3


def policy_rows(game,model_output):
    return model_output[game.row_obs,game.seat[game.row_obs],game.row_rank]


def named(name):
    return name.split('.')[0]


def fit_diagnostics(fitter,target,rounds,optimizer_choice):
    net=fitter.net
    names={p:n for n,p in net.named_parameters()}
    prior={k:moment_snapshot(getattr(fitter,k)) for k in ('full','sparse')}
    measured={}
    counts={k:0 for k in prior}
    # The current optimizers, including their moments, are untouched before the primary fit.
    def inspect(adam,args,kwargs):
        which='full' if adam is fitter.full else 'sparse'
        counts[which]+=1
        k=counts[which]
        if k not in (1,32,63):
            return
        group=adam.param_groups[0]
        beta1,beta2=group['betas']
        row={}
        for p in group['params']:
            if p.grad is None:
                continue
            s=adam.state[p]
            clock=float(s['step'])
            rate=group['lr']/((s['exp_avg_sq']/(1-beta2**clock)).sqrt()+group['eps'])
            update=rate*(s['exp_avg']/(1-beta1**clock))
            values=rate.flatten()
            q=torch.quantile(values,values.new_tensor([0.,.5,.9,1.]))
            norm=float(update.norm())
            grad=float(p.grad.norm())
            row[names[p]]=dict(rate=q.tolist(),grad_norm=grad,update_norm=norm,
                               update_gradient_norm_ratio=norm/grad if grad else None)
        measured[f'{which}_{k}']=row
    if optimizer_choice=='native':
        hooks=[getattr(fitter,k).register_step_post_hook(inspect) for k in prior]
    else:
        raise ValueError(optimizer_choice)
    started=perf_counter()
    try:
        moves=fitter.fit(target,rounds,128)
    finally:
        for handle in hooks:
            handle.remove()
    assert counts==dict(full=64,sparse=64)
    elapsed=perf_counter()-started
    return dict(adam_samples=measured,net_displacement=moves,fit_wall_s=elapsed,
                moment_delta={k:moment_delta(getattr(fitter,k),prior[k],names) for k in prior})


def deployed(run, snapshot, mode):
    game,net,setup=run.game,run.playing,run.setup
    q=snapshot.action_values
    if mode!='snapshot' and setup.q_source=='self':
        _,probe=deployed_policy_log(game,net,'learned',setup,values=q)
        q=action_values(game,np.exp(probe['log_policy_rows']))
    p,_=deployed_policy_log(game,net,mode,setup,snapshot.tensors(game)['ranges'],values=q)
    return p


def groups(values, mask=None):
    if mask is None:
        mask=np.ones(len(values),dtype=bool)
    low,high=np.quantile(values[mask],[.25,.75])
    return (values<=low,(values>low)&(values<=high),values>high)


def row_statistics(run,b,c,before,after):
    game=run.game
    r=(game.row_obs,game.seat[game.row_obs],game.row_rank)
    start=policy_rows(game,before)
    end=policy_rows(game,after)
    tv=.5*np.abs(start-end).sum(1)
    observed=game.posterior(game.inputs(b.sigma))[1][game.row_obs]
    counter=b.cf_mass[r]
    q,valid=b.action_values
    legal=game.legal[game.row_obs]
    lo=np.where(legal,q,np.inf).min(1)
    hi=np.where(legal,q,-np.inf).max(1)
    span=np.subtract(hi,lo,out=np.zeros(len(q)),where=valid & np.isfinite(lo) & np.isfinite(hi))
    importance=counter*span
    metrics={}
    for name,values in dict(public_reach=observed,cf_mass=counter,strategic_importance=importance).items():
        metrics[name]=[dict(rows=int(s.sum()),mean_tv=float(tv[s].mean()) if s.any() else None,
                            max_tv=float(tv[s].max()) if s.any() else None) for s in groups(values)]
    return dict(metrics=metrics,policy_label_tv=float((.5*np.abs(b.policy_target-c.policy_target).sum(1)).mean()),
                sparse_active=float(np.count_nonzero(run.fitter.token_mask.numpy())/len(run.fitter.token_mask)))


def observe(run,target):
    _,_,o=run.fitter.losses(target)
    return {key:dict(zero=float((o[key]==0).double().mean()),one=float((o[key]==1).double().mean()))
            for key in ('latent','strategic_latent')}


def exact_teacher(run, played):
    run.snapshot=played
    score=metrics(run)
    return {k:score[k] for k in ('exact_current','exact_average','teacher_average','teacher_untrembled')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('guard',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--routes',action='store_true')
    parser.add_argument('--repeat-matched',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    stage=load(args.matrix)['games']['ld6']['B']
    ref=stage['seeds'][str(seed)]['artifact']
    checkpoint=verified(args.runs,ref)
    archived={r['seed']:r for r in map(json.loads,args.guard.read_text().splitlines())}
    entry=next(r for r in archived[seed]['results']['tests'] if r['alpha']==ALPHA)
    run,_,_=restored(stage['identity']['config'],seed,'C',checkpoint)
    if args.routes:
        from audit_ld6_residual_routes import attribute
    cfg=run.cfg
    start=run.rounds
    saved=tuple(x.copy() for x in run.state)
    initial_snapshot=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    initial_teacher=exact_teacher(run,initial_snapshot)
    baseline={mode:deployed(run,initial_snapshot,mode) for mode in ('own','learned')} if args.routes else {}
    b=teacher_target(run,start,saved,run.read(run.current_net),'exact')
    b_teacher=exact_teacher(run,b)
    c=teacher_target(run,start,saved,run.read(run.current_net),'played')
    teacher=tuple(x.copy() for x in run.state)
    assert [digest(x) for x in teacher]==entry['trace']['teacher_state']
    c_teacher=exact_teacher(run,c)
    print(json.dumps(dict(seed=seed,status='setup',checkpoint=ref,clock=start,config=stage['identity']['config'],
                          teacher_start=initial_teacher,teacher_b=b_teacher,teacher_c=c_teacher)),flush=True)
    fixed_mass=mass(run.game,c)
    denominator=float(mass(run.game,b).sum())
    bt,ct=b.tensors(run.game),c.tensors(run.game)
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
    screens={} if args.repeat_matched is None else {(r['pv'],r['c_ranges']):r for r in
             map(json.loads,args.repeat_matched.read_text().splitlines()) if r.get('label')=='C' and r['recipe']=='mass'}
    captured={}
    for p,v,i in product((False,True),repeat=3):
        t0=perf_counter()
        run.snapshot=run.last_deployed=None
        run.restore(checkpoint,fork=True)
        run.state=tuple(x.copy() for x in teacher)
        run.rounds=start+cfg.batch
        run.fits_done+=1
        run.schedule_rounds+=cfg.batch
        torch.set_rng_state(rng[0]); np.random.set_state(rng[1]); random.setstate(rng[2])
        fitter=run.fitter
        model_digest=digest(run.playing.state_dict())
        adam_digest=digest(optimizers(run)['playing'])
        expected=screens.get((p,i)) if p==v else None
        if expected is not None:
            assert model_digest==expected['initial_model'] and adam_digest==expected['initial_adam']
        target=hybrid(bt,ct,(p,True,v),i)
        original,handle=route(fitter,'mass',fixed_mass,denominator,1.)
        assert handle is None
        try:
            before=strategy(fitter,target)
            initial=fitter.interference(target)
            activations=observe(run,target)
            detail=fit_diagnostics(fitter,target,run.schedule_rounds,'native')
            after=strategy(fitter,target)
            final=fitter.interference(target)
            row_stats=row_statistics(run,b,c,before,after)
        finally:
            fitter.losses=original
        run.snapshot=c
        scores=metrics(run)
        if expected is not None:
            assert all(abs(scores[k]-expected['deployment'][k])<1e-14 for k in CONTEXTS)
        if args.routes and (p,v,i) in ((False,False,False),(True,True,True)):
            captured[(p,v,i)]={mode:deployed(run,c,mode) for mode in ('own','learned')}
        print(json.dumps(dict(seed=seed,targets=[p,v,i],deployment=scores,initial=initial,final=final,
                              initial_model=model_digest,initial_adam=adam_digest,
                              activations=activations,row_stats=row_stats,fit=detail,
                              cell_wall_s=perf_counter()-t0,archived_endpoint_reproduced=expected is not None),
                         allow_nan=False),flush=True)
    if args.routes:
        for mode,incumbent in baseline.items():
            profiles=dict(B_network=incumbent,B_teacher=initial_snapshot.sigma,C_teacher=c.sigma,
                          isolated=captured[(False,False,False)][mode],full=captured[(True,True,True)][mode])
            print(json.dumps(dict(seed=seed,route_context=mode,routes=attribute(run,b,profiles)),
                             allow_nan=False),flush=True)
    verified(args.runs,ref)


if __name__=='__main__':
    main()
