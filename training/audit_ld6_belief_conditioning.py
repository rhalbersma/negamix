# SPDX-License-Identifier: BSL-1.0
"""LD6 Phase C belief-mass and gradient-routing interventions."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_ld6_target_factorial import hybrid, strata
from audit_ld6_target_sensitivity import teacher_target
from audit_ld6_transition import digest, metrics, optimizers, restored
from calibration_state import load, verified
from logspace import log_posterior
from negamix_nnue import distribution_kl

RECIPES = ('original', 'mass', 'isolated', 'combined', 'matched')
CONTEXTS = ('teacher_conditioned', 'autonomous_own', 'autonomous_learned')


def row_loss(out, target):
    joint = target['joint']
    return sum(distribution_kl(f, p) for f,p in
               zip((joint.sum(2), joint.sum(1)), out['factors'], strict=True))


def squared_norm(tensors):
    return sum(float(x.detach().square().sum()) for x in tensors if x is not None)


def mass(game, snapshot):
    joint, log_z, _ = log_posterior(game, snapshot.log_reach)
    assert np.array_equal(snapshot.possible, np.isfinite(log_z))
    assert np.allclose(joint, snapshot.joint, rtol=0, atol=1e-14)
    return torch.from_numpy(np.exp(log_z))


def route(fitter, case, mass_weights, denominator, multiplier):
    original = fitter.losses
    handle = None
    if case in ('isolated', 'combined'):
        handle = fitter.net.belief.register_forward_pre_hook(lambda module, args: (args[0].detach(),))
    if case != 'original' and case != 'isolated':
        def losses(self, target):
            total, terms, out = original(target)
            updated = row_loss(out,target) @ mass_weights / denominator if case in ('mass','combined') else multiplier*terms['belief']
            components = dict(terms, belief=updated)
            return sum(weight*components[k] for k,weight in self.weights.items()), components, out
        fitter.losses = MethodType(losses, fitter)
    return original,handle


def belief_input_diagnostics(fitter, explicit, target, weights, denominator):
    with torch.no_grad():
        _, terms, learned = fitter.losses(target)
        network = fitter.net
        exact = network(fitter.game.features, explicit['compatibility'], explicit['type_mask'],
                        explicit['legal'], explicit['ranges'], need_joint=False)
        # Compare actual learned posterior and exact override against the same target.
        j=target['joint']
        truth=(j.sum(2), j.sum(1))
        q0,q1=learned['factors']
        p0,p1=truth
        tv = 0.5*(p0[:,:,None]*p1[:,None,:]-q0[:,:,None]*q1[:,None,:]).abs().sum((1,2))
        tv = tv * target['belief_weight']
        return dict(learned_kl_uniform=float(row_loss(learned,target).sum()/target['belief_weight'].sum()),
                    learned_kl_fixed_mass=float(row_loss(learned,target) @ weights / denominator),
                    learned_joint_tv_mean=float(tv.sum()/target['belief_weight'].sum()),
                    learned_joint_tv_fixed_mass=float(tv @ weights / denominator),
                    learned_joint_tv_max=float(tv.max()),
                    exact_input_override_kl=float(row_loss(exact,target).sum()/target['belief_weight'].sum()))


def moment_snapshot(adam):
    return {p:{k:v.detach().clone() for k,v in s.items() if k in ('exp_avg','exp_avg_sq')}
            for p,s in adam.state.items()}


def moment_delta(adam, before, names):
    groups={}
    for p,s in adam.state.items():
        name=names[p].partition('.')[0]
        record=groups.setdefault(name,{})
        for k,base in before.get(p,{}).items():
            record[k]=record.get(k,0.)+s[k].detach().sub(base).square().sum().item()
    return {g:{k:v**.5 for k,v in vals.items()} for g,vals in groups.items()}


def best_response_rows(game, profile, opening_only=False):
    """Fixed-teacher best-response counterfactual reach at defender rows."""
    from generic_neural_tree import forward
    _, owners, info, chance, payoff, seq, _, parent, counts, seats, width = game.tree
    terminal = owners == -1
    reach = forward(profile, game.tree)
    result = np.zeros(len(counts))
    playing = owners >= 0
    for seat in (0,1):
        weighted = np.zeros((len(counts),width))
        rows,actions = seq[seat,terminal].T
        val = (1-2*seat)*chance[terminal]*reach[terminal,1-seat]*payoff[terminal]
        valid = rows >= 0
        np.add.at(weighted,(rows[valid],actions[valid]),val[valid])
        responding = profile.copy()
        for row in np.flatnonzero(seats==seat)[::-1]:
            chosen = int(np.argmax(weighted[row,:counts[row]]))
            responding[row].fill(0)
            responding[row,chosen] = 1.
            previous, action = parent[row]
            if previous >= 0:
                weighted[previous,action] += weighted[row,chosen]
        respond_reach = forward(responding,game.tree)
        defender = playing & (owners==1-seat)
        np.add.at(result,info[defender],chance[defender]*respond_reach[defender,seat])
        if seat==0 and opening_only:
            initial=np.flatnonzero((seats==0)&(game.row_obs==0))
            assert len(initial)==6 and np.all(parent[initial,0]==-1)
            return 6*np.array([weighted[i,1:counts[i]].max()-weighted[i,0] for i in initial])
    return result


def routed_belief_strata(fitter,target,b,weights,denom,case,multiplier):
    """Record pre-fit/final contributions using exactly the arm's scaling."""
    _,_,out=fitter.losses(target)
    raw=row_loss(out,target)
    game=fitter.game
    params=(fitter.net.transform.weight,fitter.net.transform_bias,fitter.net.shared.weight,fitter.net.shared.bias)
    q,defined=b.action_values
    legal=game.legal[game.row_obs]
    low=np.min(np.where(legal,q,np.inf),axis=1)
    high=np.max(np.where(legal,q,-np.inf),axis=1)
    spread=np.subtract(high,low,out=np.zeros(len(q)),where=defined & np.isfinite(low) & np.isfinite(high))
    key=game.row_obs,game.seat[game.row_obs],game.row_rank
    importance=np.abs(b.cfv).copy()
    importance[key]=b.cf_mass[key]*spread
    if case not in ('mass','combined'):
        weights=target['belief_weight']
        denom=float(weights.sum())
    factor=fitter.weights['belief']*(multiplier if case=='matched' else 1.)
    public=game.posterior(game.inputs(b.sigma))[1]
    result={}
    for axis,values in dict(reach=public,counterfactual_mass=b.cf_mass.max(axis=(1,2)),
                            importance=importance.max(axis=(1,2))).items():
        lo,hi=np.quantile(values[target['belief_weight'].numpy()>0],[.25,.75])
        masks=(values<=lo,(values>lo)&(values<=hi),values>hi)
        result[axis]=[]
        for select in masks:
            contribution=(raw*weights*torch.from_numpy(select)).sum()*factor/denom
            gradients=torch.autograd.grad(contribution,params,retain_graph=True,allow_unused=True)
            result[axis].append(dict(rows=int(select.sum()),weighted_loss=float(contribution.detach()),
                                     trunk_norm=squared_norm(gradients)**.5))
    return result


def policy_comparison(game, before, after, b, response_reach):
    key=game.row_obs,game.seat[game.row_obs],game.row_rank
    delta=.5*np.abs(before[key]-after[key]).sum(-1)
    if b.action_values is None:
        span=np.ones(len(delta))
    else:
        q,defined=b.action_values
        legal=game.legal[game.row_obs]
        low=np.min(np.where(legal,q,np.inf),axis=1)
        high=np.max(np.where(legal,q,-np.inf),axis=1)
        span=np.subtract(high,low,out=np.zeros(len(q)),where=defined & np.isfinite(low) & np.isfinite(high))
    importance=b.cf_mass[key]*span
    important=(importance>=np.quantile(importance[importance>0],.75))
    reach=game.posterior(game.inputs(b.sigma))[1][game.row_obs]
    low_reach=reach<=np.quantile(reach,.25)
    potential_deterrence=low_reach & important
    br_cut=np.quantile(response_reach[response_reach>0],.75)
    forced=(response_reach>=br_cut) & low_reach
    worst=np.argsort(delta)[-8:][::-1]
    result={}
    for label,mask in dict(all=np.ones(len(delta),bool),high_importance=important,
                           low_reach_high_importance=potential_deterrence,
                           low_reach_high_best_response_reach=forced).items():
        result[label]=dict(rows=int(mask.sum()),mean_tv=float(delta[mask].mean()) if mask.any() else None,
                           max_tv=float(delta[mask].max()) if mask.any() else None)
    result['worst']=[dict(row=int(i),observation=int(game.row_obs[i]),tv=float(delta[i]),
                          importance=float(importance[i]),public_reach=float(reach[i])) for i in worst]
    obs2 = np.flatnonzero(game.row_obs==2)
    result['obs2'] = dict(row_tv=delta[obs2].tolist(),
                          opening_margin_before=best_response_rows(game,before[key],True).tolist(),
                          opening_margin_after=best_response_rows(game,after[key],True).tolist())
    return result


def strategy(fitter,target):
    with torch.no_grad():
        return fitter.losses(target)[2]['policy'].numpy()


def one_seed(cfg, seed, checkpoint, expected, archived, stage, recipes, c_only):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    run,_,_=restored(cfg,seed,'C',checkpoint)
    saved=tuple(a.copy() for a in run.state)
    clock=run.rounds
    proposal=run.read(run.current_net)
    b=teacher_target(run,clock,saved,proposal,'exact')
    c=teacher_target(run,clock,saved,proposal,'played')
    teacher=tuple(a.copy() for a in run.state)
    assert [digest(a) for a in teacher]==expected['teacher_state']
    bt,ct=b.tensors(run.game),c.tensors(run.game)
    masses=dict(B=mass(run.game,b),C=mass(run.game,c))
    denominator=float(masses['B'].sum())
    assert denominator>0
    c_target=hybrid(bt,ct,(0,1,0),0)
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
    fitter=run.fitter
    response_reach=best_response_rows(run.game,b.sigma)
    semantic=dict(B_mass=denominator,C_mass=float(masses['C'].sum()),
                  B_zero=int((masses['B']==0).sum()),C_zero=int((masses['C']==0).sum()),
                  numerator_l1=float(np.abs(b.joint*masses['B'].numpy()[:,None,None]-
                                            c.joint*masses['C'].numpy()[:,None,None]).sum()))
    belief_params=tuple(p for name,p in fitter.net.named_parameters() if name.startswith(('transform','shared','belief')))
    _,terms,out=fitter.losses(c_target)
    original_norm=squared_norm(torch.autograd.grad(terms['belief'],belief_params,retain_graph=True))**.5
    mass_norm=squared_norm(torch.autograd.grad(row_loss(out,c_target) @ masses['C']/denominator,belief_params))**.5
    multiplier=mass_norm/original_norm
    del terms,out
    print(json.dumps(dict(seed=seed,status='setup',semantic=semantic,matching_scale=multiplier,
                          original_gradient=original_norm,mass_gradient=mass_norm)),flush=True)
    regimes=[(label,case,False,False) for label in ('B','C') for case in recipes]
    if stage=='full':
        regimes=[('C',case,True,ranges) for case in recipes for ranges in ((True,) if c_only else (False,True))]
    for label,case,pv,c_range in regimes:
        tick=perf_counter()
        run.snapshot=run.last_deployed=None
        run.restore(checkpoint,fork=True)
        run.state=tuple(a.copy() for a in teacher)
        run.rounds=clock+run.cfg.batch
        run.fits_done+=1
        run.schedule_rounds+=run.cfg.batch
        torch.set_rng_state(rng[0]); np.random.set_state(rng[1]); random.setstate(rng[2])
        initial_adam=digest(optimizers(run)['playing'])
        initial_model=digest(run.playing.state_dict())
        target=hybrid(bt,ct,(pv,label=='C',pv),int(c_range))
        fitter=run.fitter
        current_params=dict(fitter.net.named_parameters())
        names={p:n for n,p in current_params.items()}
        original,handle=route(fitter,case,masses[label],denominator,multiplier)
        try:
            before=strategy(fitter,target)
            initial=fitter.interference(target)
            initial_strata=routed_belief_strata(fitter,target,b,masses[label],denominator,case,multiplier)
            _,loss,_=fitter.losses(target)
            g=torch.autograd.grad(loss['belief'],(fitter.net.belief.weight, fitter.net.shared.weight),
                                  allow_unused=True)
            assert g[0] is not None
            assert (g[1] is None)==(case in ('isolated','combined'))
            prior={k:moment_snapshot(getattr(fitter,k)) for k in ('full','sparse')}
            sample={}
            def inspect_step(adam,args,kwargs):
                parameter = fitter.net.transform.weight
                state = adam.state[parameter]
                which='full' if adam is fitter.full else 'sparse'
                counts[which]+=1
                local=counts[which]
                if which=='full' and local==64:
                    sample['after_joint']=fitter.interference(target)
                if local in (1,32,63):
                    beta1,beta2=adam.param_groups[0]['betas']
                    lr=adam.param_groups[0]['lr']
                    actual_step=float(state['step'])
                    estimate=lr*(state['exp_avg']/(1-beta1**actual_step))/(
                        (state['exp_avg_sq']/(1-beta2**actual_step)).sqrt()+adam.param_groups[0]['eps'])
                    sample[f'{which}_{local}']=dict(embedding_effective_step_norm=float(estimate.norm()),lr=lr)
            counts=dict(full=0,sparse=0)
            hooks=[adam.register_step_post_hook(inspect_step) for adam in (fitter.full,fitter.sparse)]
            t0=perf_counter()
            try:
                norm=fitter.fit(target,run.schedule_rounds,128)
            finally:
                for hook in hooks:
                    hook.remove()
            fit_s=perf_counter()-t0
            assert counts==dict(full=64,sparse=64)
            if stage=='isolated' and case=='original':
                row=next(row for row in archived['rows'] if row['ranges_from_c']==0 and row['targets_from_c']==[0,int(label=='C'),0])
                assert row['initial_adam_digest']==initial_adam and row['initial_playing_digest']==initial_model
            final=fitter.interference(target)
            evidence={}
            for inp in ('B','C'):
                evidence[inp]={}
                for observed_label in ('B','C'):
                    observed=hybrid(bt,ct,(0,observed_label=='C',0),int(inp=='C'))
                    evidence[inp][observed_label]=belief_input_diagnostics(fitter, observed, observed,
                                                                         masses[observed_label],denominator)
            after=strategy(fitter,target)
            run.snapshot=c
            deployment=metrics(run)
            if case=='original':
                row=next(row for row in archived['rows'] if row['ranges_from_c']==int(c_range)
                         and row['targets_from_c']==[int(pv),int(label=='C'),int(pv)])
                assert all(abs(deployment[k]-row['deployment'][k])<=1.e-14 for k in CONTEXTS)
            run.snapshot=b
            b_deploy=metrics(run)
            shift=policy_comparison(run.game,before,after,b,response_reach)
            sensitivity=strata(run,target,c if label=='C' else b,b)
            moment={k:moment_delta(getattr(fitter,k),prior[k],names) for k in prior}
        finally:
            fitter.losses=original
            if handle is not None:
                handle.remove()
        print(json.dumps(dict(seed=seed,stage=stage,label=label,recipe=case,pv=pv,c_ranges=c_range,
                              initial_model=initial_model,initial_adam=initial_adam,initial=initial,
                              subsequent=sample,final=final,displacement=norm,adam_moment_delta=moment,
                              deployment=deployment,deployment_b_conditioned=b_deploy['teacher_conditioned'],
                              beliefs=evidence,fit_wall_s=fit_s,total_wall_s=perf_counter()-tick,
                              policy_shift=shift,strata_uniform_conditional=sensitivity,
                              initial_routed_belief_strata=initial_strata,
                              adam_steps=128),allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('guard',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42))
    parser.add_argument('--stage',choices=('isolated','full'),default='isolated')
    parser.add_argument('--recipes', nargs='+', choices=RECIPES, default=RECIPES)
    parser.add_argument('--c-input-only', action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage=load(args.matrix)['games']['ld6']['B']
    assert stage['status']=='Certified'
    guard={r['seed']:r for r in map(json.loads,args.guard.read_text().splitlines())}
    archived={r['seed']:r for r in map(json.loads,args.archive.read_text().splitlines())}
    for seed in ((args.seed,) if args.seed is not None else (0,42)):
        source=stage['seeds'][str(seed)]['artifact']
        assert source==archived[seed]['source']
        checkpoint=verified(args.runs,source)
        c=next(t for t in guard[seed]['results']['tests'] if t['alpha']==1/4096)
        one_seed(stage['identity']['config'],seed,checkpoint,c['trace'],archived[seed],args.stage,args.recipes,args.c_input_only)
        verified(args.runs,source)


if __name__=='__main__':
    main()
