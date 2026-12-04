# SPDX-License-Identifier: BSL-1.0
"""Bounded LD6 optimizer controls and exact transactional fit admission."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_ld6_belief_conditioning import mass, route
from audit_ld6_target_factorial import hybrid
from audit_ld6_target_sensitivity import teacher_target
from audit_ld6_transition import digest,metrics,optimizers,restored
from calibration_state import load, verified
from generic_neural_tree import forward
from negamix_nnue import distribution_kl

CONTEXTS=('teacher_conditioned','autonomous_own','autonomous_learned')
BUDGET=.001


def l2(parts):
    return sum(float(p.detach().square().sum()) for p in parts)**.5


def next_adam(p,state,group,eps):
    beta1,beta2=group['betas']
    step=float(state['step'])+1
    m=(state['exp_avg']*beta1+p.grad*(1-beta1))/(1-beta1**step)
    v=(state['exp_avg_sq']*beta2+p.grad.square()*(1-beta2))/(1-beta2**step)
    return m/(v.sqrt()+eps)


def optimize(run,target,kind,steps):
    fitter=run.fitter
    adam=fitter.full
    group=adam.param_groups[0]
    params=group['params']
    initial=[x.detach().clone() for x in params]
    lr=1e-3*(1.+run.schedule_rounds/16.)**-.5
    old_eps=group['eps']
    beta2=group['betas'][1]
    fixed={p:(adam.state[p]['exp_avg_sq']/(1-beta2**float(adam.state[p]['step']))).sqrt()+old_eps
           for p in params} if kind=='fixed_rms' else {}
    ratios=[]
    scale=None
    start=perf_counter()
    for k in range(steps):
        adam.zero_grad(set_to_none=True)
        loss,_,_=fitter.losses(target)
        loss.backward()
        active=[p for p in params if p.grad is not None]
        if kind in ('adam','eps_1e-4'):
            eps=old_eps if kind=='adam' else 1e-4
            direction=[next_adam(p,adam.state[p],group,eps) for p in active]
        elif kind=='sgd':
            direction=[p.grad for p in active]
        elif kind=='fixed_rms':
            direction=[p.grad/fixed[p] for p in active]
        else:
            raise ValueError(kind)
        if scale is None:
            reference=l2([next_adam(p,adam.state[p],group,old_eps) for p in active])
            scale=reference/max(l2(direction),1e-300)
        decay=.5*(1+np.cos(np.pi*k/63))
        eta=lr*scale*decay
        count=eta*l2(direction)
        grad=l2([p.grad for p in active])
        ratios.append(dict(grad=grad,update=count,ratio=count/grad if grad else None))
        if kind in ('adam','eps_1e-4'):
            group['lr']=eta
            group['eps']=eps
            adam.step()
        else:
            with torch.no_grad():
                for p,step in zip(active,direction,strict=True):
                    p.add_(step,alpha=-eta)
        fitter.adam_steps+=1
    group['eps']=old_eps
    return dict(scale=scale,steps=steps,loss=float(loss.detach()),updates=ratios,
                displacement=l2([p-start for p,start in zip(params,initial,strict=True)]),
                elapsed_s=perf_counter()-start)


def low_mass(run,target,weights,denom,b):
    fitter=run.fitter
    net=fitter.net
    _,_,out=fitter.losses(target)
    named=list(net.named_parameters()); params=[p for _,p in named]
    median=np.quantile(mass(run.game,b).numpy(),.25)
    low=mass(run.game,b)<=median
    p0,p1=target['joint'].sum(2),target['joint'].sum(1)
    q0,q1=out['factors']
    kl=distribution_kl(p0,q0)+distribution_kl(p1,q1)
    vector=(kl*weights)/denom*fitter.weights['belief']
    parts=[torch.autograd.grad(vector[mask].sum(),params,retain_graph=True,allow_unused=True) for mask in (low,~low)]
    report={}
    for (name,p),a,z in zip(named,*parts,strict=True):
        if a is None:
            continue
        active=(a!=0)|(z!=0)
        low_dom=a.abs()>z.abs()
        rates={}
        for tag,mask in [('lower_reach_dominated',low_dom),('other_active',active & ~low_dom)]:
            v=fitter.full.state[p]
            inverse=1./((v['exp_avg_sq']/(1-fitter.full.param_groups[0]['betas'][1]**float(v['step']))).sqrt()
                         +fitter.full.param_groups[0]['eps'])
            rates[tag]=dict(params=int(mask.sum()),mean_inverse_denominator=float(inverse[mask].mean()) if mask.any() else None,
                            max_inverse_denominator=float(inverse[mask].max()) if mask.any() else None)
        report[name]=dict(low_norm=float(a.norm()),rest_norm=float(z.norm()),groups=rates)
    return report


def realization_weights(game,reference):
    _,owners,info,chance,*_=game.tree
    reach=forward(reference,game.tree)
    rows=owners>=0
    weight=np.bincount(info[rows],weights=(chance[rows]*reach[rows,owners[rows]]),minlength=len(reference))
    padded=np.zeros((len(game.seat),2,game.channels))
    padded[game.row_obs,game.seat[game.row_obs],game.row_rank]=weight
    return torch.from_numpy(padded)


def strategic_loss(fitter,original,weight,denom):
    def losses(self,target):
        full,parts,out=original(target)
        kl=distribution_kl(target['policy'],out['policy'])
        updated=(kl*weight).sum()/denom
        terms=dict(parts,policy=updated)
        return sum(terms[k]*v for k,v in self.weights.items()),terms,out
    fitter.losses=MethodType(losses,fitter)


def snap(run):
    return deepcopy((run.playing.state_dict(),optimizers(run)['playing'],run.fitter.adam_steps,
                     run.fitter.seconds,run.fits_done,run.schedule_rounds))


def restore_slice(run,saved):
    weights,state,steps,time,fits,schedule=saved
    run.playing.load_state_dict(weights)
    for k,v in state.items():
        getattr(run.fitter,k).load_state_dict(deepcopy(v))
    run.fitter.adam_steps=steps
    run.fitter.seconds=time
    run.fits_done=fits
    run.schedule_rounds=schedule


def fingerprint(state):
    return digest((state[0],state[1],state[2],state[4],state[5]))


def constrained(run,target):
    incumbent=snap(run)
    base=metrics(run)
    report=[]
    for budget in (8,4,2,1):
        restore_slice(run,incumbent)
        start=perf_counter()
        _,loss,_=run.fitter.losses(target)
        merit_start=float(loss['policy'].detach())
        attempt=optimize(run,target,'adam',budget)
        t=perf_counter()
        candidate=metrics(run)
        evaluation=perf_counter()-t
        _,loss,_=run.fitter.losses(target)
        merit_end=float(loss['policy'].detach())
        feasible=max(candidate[k] for k in CONTEXTS)<BUDGET
        accepted=feasible and merit_end<merit_start
        if accepted:
            incumbent=snap(run)
        else:
            restore_slice(run,incumbent)
            assert fingerprint(snap(run))==fingerprint(incumbent)
        report.append(dict(attempt=budget,training=attempt,verification_s=evaluation,
                           candidate=candidate,accepted=accepted,feasible=feasible,
                           merit_before=merit_start,merit_after=merit_end,
                           incumbent=fingerprint(incumbent),elapsed=perf_counter()-start))
    restore_slice(run,incumbent)
    return dict(baseline=base,endpoint=metrics(run),trace=report)


def score_certificate(run, snapshot, baseline):
    from audit_ld6_residual_factorial import deployed
    from audit_native_policy_certificates import span_certificate
    from generic_neural_tree import best_responses

    out={}
    for mode in ('snapshot','own','learned'):
        before=baseline[mode]
        candidate=deployed(run,snapshot,mode)
        base_best=best_responses(before,run.game.tree)
        score=float(run.backend.exploit(candidate))
        incumbent=float(base_best.sum()/2)
        bound=span_certificate(run.game.tree,before,candidate,base_best)
        assert score-incumbent<=bound['bound']+1e-12
        out[mode]=dict(incumbent=incumbent,candidate=score,exact_pass=score<BUDGET,
                       certified_pass=incumbent+bound['bound']<BUDGET,certificate=bound)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--track',choices=('adam','admission','certificate'),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    stage=load(args.matrix)['games']['ld6']['B']
    ref=stage['seeds'][str(seed)]['artifact']
    ckpt=verified(args.runs,ref)
    run,_,_=restored(stage['identity']['config'],seed,'C',ckpt)
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
    start=run.rounds
    saved=tuple(x.copy() for x in run.state)
    initial_proposal=run.read(run.current_net)
    b=teacher_target(run,start,saved,initial_proposal,'exact')
    c=teacher_target(run,start,saved,initial_proposal,'played')
    teacher=tuple(x.copy() for x in run.state)
    bt,ct=b.tensors(run.game),c.tensors(run.game)
    denominator=float(mass(run.game,b).sum())
    variants=[(label,method) for label in ('B','isolated','full')
              for method in ('adam','eps_1e-4','sgd','fixed_rms')]
    if args.track=='admission':
        variants=[('full','mass128'),('full','own_reach128'),('full','oracle')]
    if args.track=='certificate':
        from audit_ld6_residual_factorial import deployed
        run.snapshot=c
        baseline={mode:deployed(run,c,mode) for mode in ('snapshot','own','learned')}
        variants=[('full','mass128'),('full','own_reach128')]
    for label,method in variants:
        run.snapshot=run.last_deployed=None
        run.restore(ckpt,fork=True)
        run.state=tuple(x.copy() for x in teacher)
        run.rounds=start+run.cfg.batch
        run.schedule_rounds+=run.cfg.batch
        torch.set_rng_state(rng[0]); np.random.set_state(rng[1]); random.setstate(rng[2])
        run.snapshot=c
        target=hybrid(bt,ct,(label=='full',label!='B',label=='full'),label=='full')
        masses=mass(run.game,c if label!='B' else b)
        restore_loss,_=route(run.fitter,'mass',masses,denominator,1.)
        try:
            if args.track=='adam':
                strata=low_mass(run,target,masses,denominator,b) if method=='adam' else None
                detail=optimize(run,target,method,16)
                detail['group_low_mass']=strata
            else:
                own=realization_weights(run.game,c.sigma)
                denom=float(realization_weights(run.game,b.sigma).sum())
                if method!='mass128':
                    strategic_loss(run.fitter,run.fitter.losses,own,denom)
                if method=='oracle':
                    detail=constrained(run,target)
                else:
                    t=perf_counter()
                    _,parts,_=run.fitter.losses(target)
                    initial_loss=float(parts['policy'].detach())
                    moves=run.fitter.fit(target,run.schedule_rounds,128)
                    _,parts,_=run.fitter.losses(target)
                    detail=dict(displacement=moves,elapsed_s=perf_counter()-t,
                                policy_loss_initial=initial_loss,policy_loss_final=float(parts['policy'].detach()))
                    if args.track=='certificate':
                        detail['S_str']=score_certificate(run,c,baseline)
            output=dict(seed=seed,targets=label,optimizer=method,checkpoint=ref,detail=detail,deployment=metrics(run))
        finally:
            run.fitter.losses=restore_loss
        print(json.dumps(output,allow_nan=False),flush=True)
    verified(args.runs,ref)


if __name__=='__main__':
    main()
