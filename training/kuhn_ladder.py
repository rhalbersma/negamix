"""Enumerated Kuhn controls for the convergence ladder. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from matrix_ladder import THRESHOLDS, log_normalize


OWNERS = np.array([0, 1, 1, 0])
NEXT = np.array([[1, 2], [4, 3], [5, 6], [7, 8]])
DEALS = np.array([(x, y) for x, y in product(range(3), repeat=2) if x != y])
EQUILIBRIUM = np.array([[.1, 0., .3], [1/3, 0., 1.], [0., 1/3, 1.], [0., 1/3+.1, 1.]])


@njit
def tree(policy):
    q = np.zeros((4, 3, 2))
    belief = np.zeros((4, 6))
    cfv = np.zeros((4, 2, 3))
    mass = np.zeros((4, 2, 3))
    counterfactual = np.zeros((4, 3))
    values = np.zeros(4)
    root = 0.
    for d in range(len(DEALS)):
        r0, r1 = DEALS[d]
        show = 1 if r0 > r1 else -1
        continuation = np.array([0., 0., 0., 0., show, 1., 2.*show, -1., 2.*show])
        reach = np.ones((9, 2))
        for h in range(4):
            seat = OWNERS[h]
            rank = r0 if seat == 0 else r1
            for a in range(2):
                child = NEXT[h, a]
                reach[child] = reach[h]
                probability = policy[h, rank] if a else 1 - policy[h, rank]
                reach[child, seat] *= probability
        for h in range(3, -1, -1):
            seat = OWNERS[h]
            rank = r0 if seat == 0 else r1
            sign = 1 - 2*seat
            p = policy[h, rank]
            a0, a1 = continuation[NEXT[h, 0]], continuation[NEXT[h, 1]]
            continuation[h] = (1-p)*a0+p*a1
            w = reach[h, 1-seat] / 6
            counterfactual[h, rank] += w
            q[h, rank, 0] += sign*w*a0
            q[h, rank, 1] += sign*w*a1
            joint = reach[h, 0]*reach[h, 1]/6
            belief[h, d] = joint
            values[h] += joint*sign*continuation[h]
            for side in range(2):
                player = seat if side == 0 else 1-seat
                r = r0 if player == 0 else r1
                mass[h, side, r] += joint
                cfv[h, side, r] += joint*(1-2*player)*continuation[h]
        root += continuation[0]/6
    return q, counterfactual, belief, cfv, mass, values, root


@njit
def reply(policy, seat):
    found = policy.copy()
    q = tree(found)[0]
    if seat == 0:
        for rank in range(3):
            found[3, rank] = q[3, rank, 1] > q[3, rank, 0]
        q = tree(found)[0]
        for rank in range(3):
            found[0, rank] = q[0, rank, 1] > q[0, rank, 0]
    else:
        for h in (1, 2):
            for rank in range(3):
                found[h, rank] = q[h, rank, 1] > q[h, rank, 0]
    return found, tree(found)[-1]*(1-2*seat)


@njit
def metric(policy):
    return max(0., (reply(policy, 0)[1]+reply(policy, 1)[1])/2)


@njit
def moving_update(policy, log_policy, log_magnet, step, method):
    q, reach = tree(policy)[:2]
    eta, alpha = (.1, 1.) if method == 'moving' else (1/np.sqrt(step), 1/np.sqrt(step))
    target = log_policy.copy()
    for h in range(4):
        for r in range(3):
            if reach[h, r] <= 0:
                continue
            logits = (log_policy[h,r]+eta*(q[h,r]/reach[h,r]+alpha*log_magnet[h,r]))/(1+eta*alpha)
            target[h,r] = log_normalize(logits)
    return target


@njit
def cfr_update(policy, regret):
    result = policy.copy()
    for seat in (0,1):
        q = tree(result)[0]
        for h in range(4):
            if OWNERS[h] != seat:
                continue
            for r in range(3):
                p = result[h,r]
                v = (1-p)*q[h,r,0]+p*q[h,r,1]
                regret[h,r] = np.maximum(0., regret[h,r]+q[h,r]-v)
                mass = regret[h,r].sum()
                result[h,r] = regret[h,r,1]/mass if mass else .5
    return result


@njit
def own_reach(policy):
    w = np.ones((4,3))
    w[3] = 1-policy[0]
    return w


class KuhnNet(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        if architecture in ('policy', 'residual'):
            self.torso = nn.Linear(7,32)
            self.policy = nn.Linear(32,1)
            if architecture == 'residual':
                self.shortcut = nn.Parameter(torch.zeros(4,3))
        else:
            self.torso = nn.Linear(4,32)
            self.belief = nn.Linear(32,6)
            self.dense = nn.Linear(38,32)
            self.policy = nn.Linear(32,3)
            self.cfv = nn.Linear(32,6) if architecture in ('cfv', 'joint') else None
            self.value = nn.Linear(32,1) if architecture == 'joint' else None
            self.shortcut = nn.Parameter(torch.zeros(4,3))
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)

    def forward(self, detach=False):
        device = self.torso.weight
        histories = torch.eye(4, dtype=device.dtype)
        if self.architecture in ('policy','residual'):
            rank = torch.eye(3, dtype=device.dtype)
            features = torch.cat((histories[:,None].expand(4,3,4),rank[None].expand(4,3,3)),dim=-1)
            logits = self.policy(self.torso(features).tanh()).squeeze(-1)
            if self.architecture == 'residual':
                logits = logits + self.shortcut
            return logits,None,None,None
        z = self.torso(histories).tanh()
        belief = self.belief(z).log_softmax(-1)
        posterior = belief.exp()
        z = self.dense(torch.cat((z,posterior.detach() if detach else posterior),-1)).tanh()
        cfv = self.cfv(z).reshape(4,2,3) if self.cfv is not None else None
        value = self.value(z).squeeze(-1) if self.value is not None else None
        return self.policy(z)+self.shortcut,belief,cfv,value


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    p = np.full((4,3),.5)
    log_p = np.full((4,3,2),np.log(.5))
    log_m = log_p.copy()
    regret = np.zeros((4,3,2))
    sum_policy, sum_reach = np.zeros_like(p),np.zeros_like(p)
    neural = args.architecture != 'tabular'
    model = KuhnNet(args.architecture).double() if neural else None
    optimizer = torch.optim.Adam(model.parameters(),lr=.003) if neural else None
    args.output.mkdir(parents=True,exist_ok=False)
    before = target_ivey = metric(p)
    first = np.full((2,6),-1)
    last_violation = first.copy()
    best = np.full(2,np.inf)
    trailing = np.zeros(2)
    step_times = np.zeros((2,6))
    projection = (0.,0.,0.,0.)
    auxiliary = ('','','')
    gradient_norm = {}
    elapsed = 0.
    clock = time.perf_counter()
    with (args.output/'curve.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['iteration','traversals','seconds','current_ante','average_ante','current_bb',
                         'average_bb','current_nashconv_ante','average_nashconv_ante',
                         'current_nashconv_bb','average_nashconv_bb',
                         'before_ante','target_ante','forward_kl','reverse_kl','max_error','mean_error',
                         'belief_kl','cfv_mse','value_mse','gradient_norm'])
        for t in range(args.steps+1):
            own = own_reach(p)
            weight = t+1 if args.algorithm=='cfr+' else 1
            sum_policy += weight*own*p
            sum_reach += weight*own
            average = np.divide(sum_policy,sum_reach,out=np.full_like(p,.5),where=sum_reach>0)
            current_ante, average_ante = metric(p),metric(average)
            bb = np.array([current_ante,average_ante])/args.antes_per_bb
            best = np.minimum(best,bb)
            reached = bb[:,None] <= THRESHOLDS
            elapsed = time.perf_counter()-clock
            new = (first<0)&reached
            first[new] = t
            step_times[new] = elapsed
            last_violation[~reached] = t
            if t>=args.steps-min(1000,args.steps//4):
                trailing = np.maximum(trailing,bb)
            if neural or t%max(1,args.steps//100)==0 or t==args.steps:
                writer.writerow([t,2*t,elapsed,current_ante,average_ante,*bb,2*current_ante,
                                 2*average_ante,*(2*bb),before,target_ivey,*projection,*auxiliary,
                                 json.dumps(gradient_norm) if t else ''])
            if t == args.steps:
                break
            before = current_ante
            if args.algorithm=='cfr+':
                target = cfr_update(p,regret)
            else:
                target_log = moving_update(p,log_p,log_m,t+1,args.algorithm)
                target = np.exp(target_log[...,1])
            target_ivey = metric(target) if neural else 0.
            if neural:
                labels = torch.from_numpy(target)
                _,_,b,cfv,mass,v,_ = tree(p)
                w = b.sum(-1)
                b = np.divide(b,w[:,None],out=np.zeros_like(b),where=w[:,None]>0)
                cfv = np.divide(cfv,mass,out=np.zeros_like(cfv),where=mass>0)
                v = np.divide(v,w,out=np.zeros_like(v),where=w>0)
                b,cfv,v = map(torch.from_numpy,(b,cfv,v))
                if args.anneal_adam:
                    optimizer.param_groups[0]['lr'] = .003*min(1.,1000/(t+1))
                for _ in range(16 if args.architecture in ('policy','residual') else 8):
                    logits,belief,cfv_pred,value = model(args.detach)
                    if args.reverse_kl and args.algorithm!='cfr+':
                        current = logits.sigmoid()
                        tgt = labels.clamp(1e-15,1-1e-15)
                        eps = 1e-15
                        loss = (current*(current.clamp_min(eps).log()-tgt.log())
                                +(1-current)*((1-current).clamp_min(eps).log()-(1-tgt).log())).mean()
                    else:
                        loss = F.binary_cross_entropy_with_logits(logits,labels)
                    if belief is not None:
                        loss = loss-.1*(b*belief).sum(-1).mean()
                        if args.architecture in ('cfv','joint'):
                            loss = loss+2*F.mse_loss(cfv_pred,cfv)
                        if args.architecture=='joint':
                            loss = loss+F.mse_loss(value,v)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    logits,belief,cfv_pred,value = model(args.detach)
                    p = logits.sigmoid().numpy()
                    log_p = torch.stack((F.logsigmoid(-logits),F.logsigmoid(logits)),-1).numpy()
                    tclip = np.clip(target,1e-15,1-1e-15)
                    pc = np.clip(p,1e-15,1-1e-15)
                    forward = (tclip*np.log(tclip/pc)+(1-tclip)*np.log((1-tclip)/(1-pc))).mean()
                    reverse = (pc*np.log(pc/tclip)+(1-pc)*np.log((1-pc)/(1-tclip))).mean()
                    projection=(forward,reverse,np.abs(p-target).max(),np.abs(p-target).mean())
                    if belief is not None:
                        auxiliary=(float((b*(b.clamp_min(1e-300).log()-belief)).sum(-1).mean()),
                                   float(F.mse_loss(cfv_pred,cfv)) if cfv_pred is not None else '',
                                   float(F.mse_loss(value,v)) if value is not None else '')
                    gradient_norm={name:float(param.grad.norm()) for name,param in model.named_parameters()
                                   if param.grad is not None}
            else:
                p = target
                if args.algorithm!='cfr+':
                    log_p = target_log
            if args.algorithm=='moving':
                updated = .95*log_m+.05*target_log
                for h in range(4):
                    for r in range(3):
                        log_m[h,r]=log_normalize(updated[h,r])
    deployed_average=None
    if neural:
        with torch.no_grad():
            torch.save(model.state_dict(),args.output/'current.pt')
        if args.algorithm=='cfr+':
            average_model=KuhnNet('residual').double()
            with torch.no_grad():
                for p0 in average_model.parameters():
                    p0.zero_()
                probs=torch.from_numpy(average).clamp(1e-15,1-1e-15)
                average_model.shortcut.copy_(torch.logit(probs))
                deployed_average=metric(average_model()[0].sigmoid().detach().numpy())/args.antes_per_bb
            torch.save(average_model.state_dict(),args.output/'average.pt')
    np.savez_compressed(args.output/'plans.npz',current=p,average=average,magnet=np.exp(log_m[...,1]),
                        reader0=reply(p,0)[0],reader1=reply(p,1)[0],
                        average_reader0=reply(average,0)[0],average_reader1=reply(average,1)[0])
    result=dict(algorithm=args.algorithm,architecture=args.architecture,seed=args.seed,
                steps=args.steps,antes_per_bb=args.antes_per_bb,final_bb=bb.tolist(),
                best_bb=best.tolist(),trailing_max_bb=trailing.tolist(),first=first.tolist(),
                last_violation=last_violation.tolist(),first_seconds=step_times.tolist(),
                seconds=elapsed,trainable_parameters=sum(p.numel() for p in model.parameters()) if neural else 0,
                deployed_average_bb=deployed_average,anneal_adam=args.anneal_adam,detach=args.detach,
                reverse_kl=args.reverse_kl)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algorithm',choices=['moving','anneal','cfr+'])
    parser.add_argument('--architecture',choices=['tabular','policy','residual','belief','cfv','joint'],default='tabular')
    parser.add_argument('--anneal-adam',action='store_true')
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--reverse-kl',action='store_true')
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--antes-per-bb',type=float,default=1.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    train(args)


if __name__=='__main__':
    main()
