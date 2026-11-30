"""Neural Kuhn perturbations of exact moving-magnet MMD. BSL-1.0."""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import null_space, schur
from scipy.special import expit, logsumexp
import torch
from torch.nn import functional as F

from kuhn_ladder import KuhnNet, metric, reply, tree
from spectral_control import coupled, kuhn_face, summary


PUBLISHED = (.1, 1., .05)
TUNED = (148.4125557941952,.5257872498450953,.49420627881086054)


def geometry(params, bluff=.1):
    p, active, u, advantages, K, _, _, _ = kuhn_face(bluff)
    tangent = np.linalg.svd(K)[2][-1]
    Q = null_space(np.tile(tangent,2)[None])
    J = Q.T @ coupled(K,*params) @ Q
    radius = max(abs(np.linalg.eigvals(J)))
    _, left, dim = schur(J.T,output='complex',sort=lambda e: abs(e) >= .995*radius)
    powers = [np.linalg.matrix_power(J,k) for k in range(65)]
    return p,active,u,advantages,Q,J,left[:,:dim],powers


def validate(params):
    _,_,u,advantages,Q,J,_,powers = geometry(params)
    eta,alpha,gamma=params
    fixed=np.tile(u,2)
    rng=np.random.default_rng(71)
    forcings=rng.normal(size=(64,len(fixed)))
    forcings[:,len(u):]=0
    errors=[]
    for epsilon in (1e-5,1e-6,1e-7):
        state=fixed.copy()
        linear=np.zeros(J.shape[0])
        largest=0.
        for forcing in forcings:
            p,m=np.split(state,2)
            target=(p+eta*(alpha*m+advantages(p)[geometry_active()]))/(1+eta*alpha)
            next_m=(1-gamma)*m+gamma*target
            state=np.r_[target,next_m]+epsilon*forcing
            linear=J@linear+epsilon*(Q.T@forcing)
            largest=max(largest,np.linalg.norm(Q.T@(state-fixed)-linear))
        errors.append([epsilon,largest])
    jordan=np.array([[.7,1.],[0.,.7]])
    assert np.isclose(np.linalg.matrix_power(jordan,12)[0,1],12*.7**11)
    return dict(radius=float(max(abs(np.linalg.eigvals(J)))),peak_power=float(max(np.linalg.norm(x,2) for x in powers)),
                sum_power=float(sum(np.linalg.norm(x,2) for x in powers)),forced_remainder=errors)


def geometry_active():
    from kuhn_ladder import EQUILIBRIUM
    return (EQUILIBRIUM>0)&(EQUILIBRIUM<1)


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True,exist_ok=False)
    params=TUNED if args.tuned else PUBLISHED
    eta,alpha,gamma=params
    dtype=torch.float64 if args.double else torch.float32
    model=KuhnNet('joint' if args.joint else 'residual').to(dtype)
    if args.residual_only or args.solver=='exact-residual':
        model.requires_grad_(False)
        model.shortcut.requires_grad_(True)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(parameters,lr=.003)
    anchor=np.full((4,3,2),-np.log(2.))
    fixed,active,u,_,Q,J,left,powers=geometry(params,args.bluff)
    scores=np.empty(args.steps+1)
    clock=time.perf_counter()
    evaluations=0
    with gzip.open(args.output/'curve.csv.gz','wt',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['step','before','target','projected','strategic_delta','projection_delta',
                         'logit_l2','logit_max','policy_tv','policy_max_tv','forward_kl','reverse_kl',
                         'local_active_distance','inactive_mass','slow_forcing_fraction','peak_impulse',
                         'optimizer_evaluations','tolerance','fit_met','seconds','pre_correction_logit_max'])
        for t in range(args.steps):
            with torch.no_grad():
                old=model()[0].double().numpy()
            policy=expit(old)
            before=metric(policy)
            q,reach,belief,cfv,mass,v,_=tree(policy)
            q=np.divide(q,reach[...,None],out=np.zeros_like(q),where=reach[...,None]>0)
            old_log=np.stack((-np.logaddexp(0,old),-np.logaddexp(0,-old)),axis=-1)
            target_log=(old_log+eta*(alpha*anchor+q))/(1+eta*alpha)
            target_log-=logsumexp(target_log,axis=-1,keepdims=True)
            target_odds=target_log[...,1]-target_log[...,0]
            target=metric(np.exp(target_log[...,1]))
            anchor=(1-gamma)*anchor+gamma*target_log
            anchor-=logsumexp(anchor,axis=-1,keepdims=True)
            labels=torch.tensor(np.exp(target_log[...,1]),dtype=dtype)
            labels_log=torch.tensor(target_log,dtype=dtype)
            w=belief.sum(-1)
            belief=np.divide(belief,w[:,None],out=np.zeros_like(belief),where=w[:,None]>0)
            cfv=np.divide(cfv,mass,out=np.zeros_like(cfv),where=mass>0)
            v=np.divide(v,w,out=np.zeros_like(v),where=w>0)
            b,c,value=[torch.tensor(x,dtype=dtype) for x in (belief,cfv,v)]
            tolerance=max(1e-14,min(1e-5,1e-3*before**2)) if args.tighten else 1e-5
            def loss():
                logits,joint,cfv_hat,v_hat=model()
                if args.logit_fit:
                    error=(logits-torch.as_tensor(target_odds,dtype=dtype)).square().mean()
                elif args.reverse:
                    nn_log=torch.stack((F.logsigmoid(-logits),F.logsigmoid(logits)),-1)
                    error=(nn_log.exp()*(nn_log-labels_log)).sum(-1).mean()
                else:
                    error=F.binary_cross_entropy_with_logits(logits,labels)
                if args.joint:
                    error=error-.1*(b*joint).sum(-1).mean()+2*F.mse_loss(cfv_hat,c)+F.mse_loss(v_hat,value)
                return error
            if args.solver=='exact-residual':
                with torch.no_grad():
                    model.shortcut.add_(torch.tensor(target_odds-old,dtype=dtype))
            elif args.solver=='lbfgs':
                opt=torch.optim.LBFGS(parameters,lr=1,max_iter=args.inner,
                                      tolerance_grad=max(1e-15,tolerance*1e-2),
                                      tolerance_change=max(1e-16,tolerance*1e-3),
                                      line_search_fn='strong_wolfe')
                def closure():
                    nonlocal evaluations
                    opt.zero_grad()
                    f=loss()
                    f.backward()
                    evaluations+=1
                    return f
                opt.step(closure)
            else:
                optimizer.param_groups[0]['lr']=.003*(min(1.,1000/(t+1)) if args.anneal else 1.)
                for _ in range(args.inner):
                    optimizer.zero_grad()
                    loss().backward()
                    optimizer.step()
                    evaluations+=1
            with torch.no_grad():
                after=model()[0].double().numpy()
                pre_correction=float(abs(after-target_odds).max())
                if args.correct:
                    model.shortcut.add_(torch.tensor(target_odds-after,dtype=dtype))
                    after=model()[0].double().numpy()
            predicted=expit(after)
            projected=metric(predicted)
            scores[t]=before
            after_logs=np.stack((-np.logaddexp(0,after),-np.logaddexp(0,-after)),axis=-1)
            fk=float(np.mean(np.sum(np.exp(target_log)*(target_log-after_logs),axis=-1)))
            rk=float(np.mean(np.sum(np.exp(after_logs)*(after_logs-target_log),axis=-1)))
            error=after-target_odds
            impulse=Q.T@np.r_[error[active],np.zeros(active.sum())]
            projection=np.linalg.norm(left.conj().T@impulse)/max(np.linalg.norm(impulse),1e-30)
            writer.writerow([t,before,target,projected,target-before,projected-target,np.linalg.norm(error),
                             abs(error).max(),abs(predicted-labels.double().numpy()).mean(),
                             abs(predicted-labels.double().numpy()).max(),fk,rk,np.linalg.norm(old[active]-u),
                             np.max(abs(policy[~active]-fixed[~active])),projection,
                             max(np.linalg.norm(M@impulse) for M in powers),evaluations,tolerance,
                             fk<=tolerance,time.perf_counter()-clock,pre_correction])
            if (t+1)%500==0:
                torch.save(dict(model=model.state_dict(),adam=optimizer.state_dict(),magnet=anchor),
                           args.output/f'checkpoint-{t+1}.pt')
    scores[-1]=projected
    torch.save(dict(model=model.state_dict(),adam=optimizer.state_dict(),magnet=anchor),
               args.output/'final.pt')
    np.savez_compressed(args.output/'plans.npz',policy=predicted,
                        ivey0=reply(predicted,0)[0],ivey1=reply(predicted,1)[0])
    cfg={k:v for k,v in vars(args).items() if k!='output'}
    inject=Q.T[:,:active.sum()]
    isotropic=(np.linalg.norm(left.conj().T@inject)**2/np.linalg.norm(inject)**2)
    out=dict(config=cfg,parameters=params,linear=validate(params),evaluations=evaluations,
             mode_geometry=dict(slow_dimension=left.shape[1],transverse_dimension=len(J),
                                isotropic_policy_impulse_fraction_squared=float(isotropic)),
             **summary(scores,time.perf_counter()-clock,2*args.steps))
    (args.output/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['final'],out['sustained'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--solver',choices=['adam','lbfgs','exact-residual'],default='adam')
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--inner',type=int,default=16)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--bluff',type=float,default=.1)
    for name in ('tuned','double','anneal','tighten','joint','residual-only','reverse','logit-fit','correct'):
        p.add_argument(f'--{name}',action='store_true')
    run(p.parse_args())


if __name__=='__main__':
    main()
