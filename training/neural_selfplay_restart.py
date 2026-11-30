"""Controlled neural-only capped Leduc pilots. SPDX-License-Identifier: BSL-1.0."""
import argparse
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from neural_only import A, Game
from neural_strategic import (ALGORITHMS, REGRET_UNIT, UNIFORM_MIX, CappedCritic,
                              StrategicNet, cfr_targets, ireg_targets)
from tabular_leduc import best_response


@dataclass
class Work:
    critic_seats: int = 0
    br_seats: int = 0
    traversal_calls: int = 0
    online_forward: int = 0
    online_forward_histories: int = 0
    fit_forward: int = 0
    backward: int = 0
    fit_examples: int = 0
    optimizer_steps: int = 0
    optimizer_examples: int = 0
    diagnostic_forward: int = 0
    diagnostic_histories: int = 0


def exploit(critic, policy, work):
    x,y = critic.plans(critic.vectors(policy))
    left = best_response(critic.rows[0],critic.game.matrix@y)
    right = best_response(critic.rows[1],-(critic.transpose@x))
    work.br_seats += 2
    return max(0.,float(left+right))*250_000.


def enumerate_network(game, model, algorithm, work):
    regret = np.zeros((game.N,3,A))

    def readout(ids, features, mass, mask):
        work.online_forward += 1
        work.online_forward_histories += len(ids)
        value,cfv,logits,raw = model(features,mass,mask)
        positive = raw.clamp_min(0.).masked_fill(~mask[:,None,:],0.)
        regret[ids] = (REGRET_UNIT*positive).numpy()
        if algorithm!='optimism':
            positive = torch.where(positive.sum(-1,keepdim=True)>0.,
                                   positive,mask[:,None,:].to(positive.dtype))
            logits = positive.log()
        return value,cfv,logits

    work.traversal_calls += 1
    policy,_,features,mass,mask,_ = game.policy(None,readout,uniform_mix=UNIFORM_MIX)
    return policy,regret,features,mass,mask


def fit(model, optimizer, work, features, mass, mask, regret, policy, steps):
    dtype = model.ft.weight.dtype
    f,m,ma,r,p = [torch.as_tensor(x,dtype=dtype) for x in
                  (features,mass,mask,regret/REGRET_UNIT,policy)]
    legal = ma.bool()
    support = legal[:,None,:]

    def forward():
        work.fit_forward += 1
        work.fit_examples += len(f)
        _,_,logits,raw = model(f,m,legal)
        residual = torch.where(support,raw-r,0.)
        return logits,residual

    with torch.no_grad():
        _,before = forward()
        before = float(before.square().sum()/support.sum()/3)
    for _ in range(steps):
        logits,residual = forward()
        regret_error = residual.square().sum()/support.sum()/3
        logpolicy = logits.log_softmax(-1).masked_fill(~support,0.)
        policy_loss = -torch.sum(p*logpolicy)/(3*len(f))
        loss = regret_error+.25*policy_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        work.backward += 1
        work.optimizer_steps += 1
        work.optimizer_examples += len(f)
    with torch.no_grad():
        logits,after = forward()
        error = float(after.square().sum()/support.sum()/3)
        tv = float((logits.softmax(-1)-p).abs().sum(-1).mean()/2)
    return dict(regret_rmse_bb_before=before**.5*REGRET_UNIT,
                regret_rmse_bb=error**.5*REGRET_UNIT,policy_head_tv=tv)


def policy_tv(x,y):
    return float(.5*np.abs(x-y).sum(axis=-1).mean())


def norm_error(p,q):
    norms = np.linalg.norm(p,axis=-1)
    diff = np.linalg.norm(q,axis=-1)-norms
    return float(np.linalg.norm(diff)/max(np.linalg.norm(norms),1e-15))



@torch.no_grad()
def frozen_readout(model, algorithm, features, mass, mask, work):
    f,m,legal = map(torch.from_numpy,(features,mass,mask))
    _,_,logits,raw = model(f,m,legal)
    if algorithm!='optimism':
        positive = raw.clamp_min(0.).masked_fill(~legal[:,None,:],0.)
        positive = torch.where(positive.sum(-1,keepdim=True)>0.,
                               positive,legal[:,None,:].to(positive.dtype))
        logits = positive.log()
    p = logits.softmax(-1).numpy().astype(float)
    p = (1-UNIFORM_MIX)*p+UNIFORM_MIX*mask[:,None,:]/mask.sum(-1)[:,None,None]
    work.diagnostic_forward += 1
    work.diagnostic_histories += len(p)
    return p/p.sum(-1,keepdims=True)


def save_checkpoint(path,state):
    tmp = path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def learn(game,critic,algorithm,seed,epochs,fit_steps,output,resume=False):
    wall_start = clock = perf_counter()
    torch.manual_seed(seed)
    model = StrategicNet()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    config = dict(algorithm=algorithm,seed=seed,fit_steps=fit_steps,
                  width=64,uniform_mix=UNIFORM_MIX)
    output.mkdir(parents=True,exist_ok=resume)
    checkpoint = output/'resume.pt'
    start = 0
    work = Work()
    records = []
    elapsed_training = elapsed_eval = 0.
    if resume:
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['config']!=config:
            raise ValueError('checkpoint configuration mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        work = Work(**state['work'])
        start = state['epoch']
        records = state['records']
        elapsed_training = state['training_seconds']
        elapsed_eval = state['evaluation_seconds']
    profile = enumerate_network(game,model,algorithm,work)
    elapsed_training += perf_counter()-clock
    streak = int(records[-1]['streak']) if records else 0
    confirmation = next((r['epoch'] for r in records if r['streak']==100),None)
    if not resume:
        tick = perf_counter()
        score = exploit(critic,profile[0],work)
        elapsed_eval += perf_counter()-tick
        records.append(dict(epoch=0,exploit_micro_bb=score,streak=int(score<1.),
                            training_seconds=elapsed_training,evaluation_seconds=elapsed_eval,
                            **asdict(work)))

    owners = np.asarray(game.owner)
    for epoch in range(start+1, epochs+1):
        clock = perf_counter()
        diagnostics = []
        seats = (-1,) if algorithm=='ireg' else (0,1)
        for seat in seats:
            policy,regret,features,mass,mask = profile
            ids = game.ids if seat<0 else np.flatnonzero(owners==seat)
            if seat<0:
                target,readout = ireg_targets(critic,regret,policy,mask)
                work.critic_seats += 4
            else:
                q = critic.action_values(policy,(seat,))
                work.critic_seats += 1
                target,readout = cfr_targets(regret[ids],policy[ids],q[ids],
                                             mask[ids,None,:],algorithm=='optimism')
            target_rows = target[ids] if seat<0 else target
            policy_rows = readout[ids] if seat<0 else readout
            fit_info = fit(model,optimizer,work,features[ids],mass[ids],mask[ids],
                           target_rows,policy_rows,fit_steps)
            profile = enumerate_network(game,model,algorithm,work)
            fit_info.update(seat=seat,projected_policy_tv=policy_tv(profile[0][ids],policy_rows),
                            projected_regret_norm_error=norm_error(target_rows,profile[1][ids]))
            if seat>=0:
                opponent = np.flatnonzero(owners==1-seat)
                frozen = frozen_readout(model,algorithm,features[opponent],mass[opponent],
                                        mask[opponent],work)
                fit_info.update(other_seat_frozen_feature_tv=policy_tv(policy[opponent],frozen),
                                other_seat_tv=policy_tv(policy[opponent],profile[0][opponent]),
                                other_seat_norm_error=norm_error(regret[opponent],profile[1][opponent]))
            diagnostics.append(fit_info)
        elapsed_training += perf_counter()-clock
        tick = perf_counter()
        score = exploit(critic,profile[0],work)
        elapsed_eval += perf_counter()-tick
        streak = streak+1 if score<1. else 0
        confirmation = epoch if streak==100 and confirmation is None else confirmation
        records.append(dict(epoch=epoch,exploit_micro_bb=score,streak=streak,
                            training_seconds=elapsed_training,evaluation_seconds=elapsed_eval,
                            projection=diagnostics,**asdict(work)))
        save_checkpoint(checkpoint,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                        rng=torch.get_rng_state(),config=config,epoch=epoch,
                                        records=records,work=asdict(work),training_seconds=elapsed_training,
                                        evaluation_seconds=elapsed_eval))
    return dict(config=config,records=records,gate_confirmed_epoch=confirmation,
                process_wall_seconds=perf_counter()-wall_start,
                persistent_parameters=sum(p.numel() for p in model.parameters()),
                parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                optimizer_tensor_bytes=sum(v.numel()*v.element_size() for d in optimizer.state.values()
                                           for v in d.values() if isinstance(v,torch.Tensor)),
                persisted_tabular_bytes=0,checkpoint_bytes=checkpoint.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--fit-steps',type=int,default=4)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42,43])
    parser.add_argument('--methods',nargs='+',choices=ALGORITHMS,default=ALGORITHMS)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if min(args.epochs,args.fit_steps,args.threads)<1:
        parser.error('positive budgets and threads required')
    args.output.mkdir(parents=True,exist_ok=args.resume)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    tick = perf_counter()
    game = Game(16)
    critic = CappedCritic(game)
    setup_seconds = perf_counter()-tick
    runs = []
    for seed in args.seeds:
        for algorithm in args.methods:
            result = learn(game,critic,algorithm,seed,args.epochs,args.fit_steps,
                           args.output/f'{algorithm}-{seed}',args.resume)
            runs.append(result)
            print(algorithm,seed,result['records'][-1],flush=True)
    with gzip.open(args.output/'pilots.json.gz','wt') as f:
        json.dump(dict(setup_seconds=setup_seconds,threads=args.threads,
                       tree='capped 8 BB Leduc',runs=runs),f,separators=(',',':'))


if __name__=='__main__':
    main()
