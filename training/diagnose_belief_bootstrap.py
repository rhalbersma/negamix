"""Audit support, clipping, gradients and belief shifts. BSL-1.0."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import forecast, load, losses, model
from belief_bootstrap_net import rollout
from generic_neural_tree import policy


def summarize(path):
    checkpoint=load(path)
    cfg=checkpoint['cfg']
    game=Benchmark(cfg['game'])
    net=model(game,cfg,False)
    net.load_state_dict(checkpoint['net'],strict=True)
    teacher=game.exact_policy()
    targets=game.targets(teacher)
    context=game.feature_ranges(game.inputs(teacher))
    params=[net.transform.weight,net.dense1.weight,net.dense2.weight]
    l0=losses(game,net,context,targets,teacher,False,False)
    l1=losses(game,net,context,targets,teacher,True,False)
    gp=torch.cat([g.ravel() for g in torch.autograd.grad(l0,params,retain_graph=True)])
    ga=torch.cat([g.ravel() for g in torch.autograd.grad(l1-l0,params)])
    n1,n2=gp.norm().item(),ga.norm().item()
    p,_,ctx,b=rollout(game,net)
    own=targets.weight[game.row_obs]
    ghost=np.sum(p*(teacher==0.),axis=1)
    with torch.no_grad():
        x=forecast(game,net,ctx,targets.joint)
        first=net.dense1(torch.cat((net.accumulators(game.features).reshape(-1,512),
                                   torch.from_numpy(ctx)),dim=1)).clamp(0,1)
        clipped=dict(first_low=float((first<=0.).double().mean()),
                     first_high=float((first>=1.).double().mean()),
                     second_low=float((x.hidden<=0.).double().mean()),
                     second_high=float((x.hidden>=1.).double().mean()))
        shifts=[]
        neutral=policy(np.ones_like(teacher),game.game.counts)
        for t in (0.,.01,.1,.25,.5):
            mix=(1-t)*teacher+t*neutral
            exact=game.targets(mix)
            rng=game.feature_ranges(game.inputs(mix))
            pp=forecast(game,net,rng,exact.joint)
            br=pp.log_belief.exp().numpy()
            tv=.5*np.abs(br-exact.joint).sum(1)
            shifts.append(dict(uniform_fraction=t,belief_tv=float(tv[exact.reachable].mean())))
    return dict(file=path.name,policy_gradient_norm=n1,aux_gradient_norm=n2,
                gradient_cosine=float(torch.dot(gp,ga))/(n1*n2) if n1*n2 else None,
                direct_exploit=game.exploit(p),support_leak_max=float(ghost.max()),
                reachable_leak_mean=float(ghost[own>0].mean()),
                zero_reach_leak_mean=float(ghost[own==0].mean()) if np.any(own==0) else None,
                saturation=clipped,off_distribution=shifts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1)
    records=[summarize(path) for path in a.paths]
    a.output.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
