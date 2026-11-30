"""Fixed-target width-64 diagnostics. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from neural_only import A, SCALE, Game
from neural_selfplay_restart import Work, enumerate_network, exploit, norm_error, policy_tv
from neural_strategic import (REGRET_UNIT, INITIAL_REGRET, UNIFORM_MIX, CappedCritic,
                              StrategicNet, cfr_targets)
from sequence_mmd import behavior_from_plan


def fixed_inputs(game, policy):
    def frozen(ids, features, mass, mask):
        logits = torch.as_tensor(policy[ids]).log()
        return None,None,logits
    return game.policy(None,frozen,uniform_mix=UNIFORM_MIX)


def from_plans(game,critic,plans):
    p = np.zeros((game.N,3,A))
    for rows,plan,(h,a,s) in zip(critic.rows,plans,critic.entries):
        p[h,:,a] = behavior_from_plan(rows,plan)[s]
    return p


def collect_targets(game,critic,nash,target_steps):
    mask = np.arange(A)[None,:]<np.array([len(x) for x in game.ch])[:,None]
    legal = mask[:,None,:]
    p = legal / np.maximum(legal.sum(-1,keepdims=True),1)
    p = np.repeat(p,3,axis=1)
    regrets = np.where(np.broadcast_to(legal,p.shape),INITIAL_REGRET,0.)
    owners = np.asarray(game.owner)
    for _ in range(target_steps):
        for seat in (0,1):
            ids = np.flatnonzero(owners==seat)
            q = critic.action_values(p,(seat,))
            regrets[ids],p[ids] = cfr_targets(regrets[ids],p[ids],q[ids],legal[ids],False)
    p = fixed_inputs(game,p)
    eq = fixed_inputs(game,from_plans(game,critic,nash))
    q = critic.action_values(p[0],(0,1))
    next_regret,optimistic = cfr_targets(regrets,p[0],q,legal,True)
    return (eq,p,next_regret,optimistic)


def diagnostic(game,critic,prepared,dtype,seed,steps):
    eq,orbit,next_regret,opt_target = prepared
    work = Work()
    teacher_scores = { 'equilibrium_micro_bb':exploit(critic,eq[0],work),
                       'optimistic_teacher_micro_bb':exploit(critic,opt_target,work)}
    reports = {}
    ids = game.ids
    for label,profile,policy,regret in (
            ('equilibrium',eq,eq[0],None),('optimistic',orbit,opt_target,next_regret)):
        torch.manual_seed(seed)
        model = StrategicNet().to(dtype)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        _,reach,f,m,mask,_ = profile
        # Same exact critic used to label the historic value and CFV heads.
        v,_ = game.targets(profile[0],reach,m,mask,0.,0.,profile[0])
        v = v[ids]/SCALE
        f,m,y,p = [torch.as_tensor(x,dtype=dtype) for x in (f[ids],m[ids],v,policy[ids])]
        mask = torch.from_numpy(mask[ids])
        legal = mask[:,None,:]
        r = None if regret is None else torch.as_tensor(regret[ids]/REGRET_UNIT,dtype=dtype)
        for _ in range(steps):
            value,cfv,l,rr = model(f,m,mask)
            logp = l.log_softmax(-1).masked_fill(~legal,0.)
            loss = -(p*logp).sum(-1).mean()+2*(cfv-y).square().mean()
            loss = loss+(value-(y[:,0]*m[:,0]).sum(-1)).square().mean()
            if r is not None:
                loss = loss+torch.where(legal,rr-r,0.).square().sum()/legal.sum()/3
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            value,cfv,l,rr = model(f,m,mask)
            pred = l.softmax(-1).numpy()
            report = dict(teacher_feature_policy_tv=policy_tv(pred,p.numpy()),
                          cfv_rmse_bb=float((cfv-y).square().mean().sqrt())*SCALE,
                          value_rmse_bb=float((value-(y[:,0]*m[:,0]).sum(-1)).square().mean().sqrt())*SCALE)
            if regret is not None:
                fit = rr.clamp_min(0).masked_fill(~legal,0.).numpy()*REGRET_UNIT
                report.update(regret_rmse_bb=float(np.mean((fit-regret[ids])**2)**.5),
                              regret_norm_relative_error=norm_error(regret[ids],fit))
        frozen = policy.copy()
        frozen[ids] = pred
        fitted = enumerate_network(game,model,'optimism',work)[0]
        report.update(teacher_feature_exploit_micro_bb=exploit(critic,frozen,work),
                      rollout_exploit_micro_bb=exploit(critic,fitted,work))
        reports[label] = report
    return dict(seed=seed,precision=str(dtype),fit_steps_per_fit=steps,
                examples_per_fit=steps*len(ids),teacher=teacher_scores,results=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash',type=Path,required=True)
    parser.add_argument('--fit-steps',type=int,default=32)
    parser.add_argument('--teacher-steps',type=int,default=64)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    clock = perf_counter()
    game = Game(16)
    critic = CappedCritic(game)
    with np.load(args.nash) as f:
        nash = f['x'],f['y']
    prepared = collect_targets(game,critic,nash,args.teacher_steps)
    teacher_seconds = perf_counter()-clock
    runs = []
    for dtype in (torch.float32,torch.float64):
        for seed in (0,42,43):
            clock = perf_counter()
            result = diagnostic(game,critic,prepared,dtype,seed,args.fit_steps)
            result['seconds'] = perf_counter()-clock
            runs.append(result)
    print(json.dumps(dict(teacher_updates=args.teacher_steps,teacher_seconds=teacher_seconds,
                          teacher_critic_seats=2*args.teacher_steps+2,runs=runs),separators=(',',':')))


if __name__=='__main__':
    main()
