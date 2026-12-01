"""Frozen-network auxiliary corruption and scalar oracle sensitivity. BSL-1.0."""

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import forecast, save
from generic_neural_tree import forward
from nnue_recovery_hybrids import belief_cfv
from residual_repair import greedy
from run_residual_repair import Evaluator, cases, write


def value_proxy(game,p,public):
    tree=game.tree
    children,actor,info,chance=tree[:4]
    reach=forward(p,tree)
    backup=np.zeros(len(actor))
    for h in range(len(actor)-1,-1,-1):
        if actor[h]==-1:
            backup[h]=tree[4][h]
        elif actor[h]==-2:
            live=children[h][children[h]>=0]
            backup[h]=np.dot(backup[live],chance[live]/chance[h])
        else:
            backup[h]=public[game.row_obs[info[h]]]
    result=np.zeros_like(p)
    for h in np.flatnonzero(actor>=0):
        i=info[h]
        n=game.game.counts[i]
        result[i,:n] += (1-2*actor[h])*chance[h]*reach[h,1-actor[h]]*backup[children[h,:n]]
    return result


def perturb(base, mask, rng, rms):
    noise=rng.normal(size=base.shape)*mask
    scale=np.sqrt(np.mean(noise[mask]**2))
    return base+noise*(rms/max(scale,1e-300))


def belief_critic(game,p,posterior):
    ranges=game.inputs(p)
    q=game.targets(p).cfv[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
    result=np.zeros_like(q)
    for s in (0,1):
        estimated,_=belief_cfv(game,p,ranges,posterior,q,s)
        rows=game.game.seats==s
        result[rows]=estimated[rows]
    return result


@torch.no_grad()
def coherent(game,model,seed):
    candidate=deepcopy(model)
    rng=np.random.default_rng(seed)
    tensors=(candidate.dense2.bias,candidate.dense2.weight,candidate.belief.bias)
    saved=[p.clone() for p in tensors]
    delta=[torch.as_tensor(rng.normal(size=p.shape))*max(.025,float(p.std())) for p in tensors]

    def at(t):
        for p,a,b in zip(tensors,saved,delta):
            p.copy_(a+t*b)
        return rollout(game,candidate,True)[0]

    for hi in np.geomspace(1e-5,1.,22):
        if game.exploit(at(hi))>=1e-3:
            low=0.
            for _ in range(28):
                t=(low+hi)/2
                if game.exploit(at(t)) >= 1e-3:
                    hi=t
                else:
                    low=t
            return candidate,at(hi),float(hi)
    return candidate,at(1.),None


def execute(game,seed,folder,output):
    rng=np.random.default_rng(seed)
    assessor=Evaluator(game)
    kept={}
    with gzip.open(output/f'aux-{seed}.jsonl.gz','wt') as stream:
        for net,original,damaged,labels,_,inference in cases(game,seed,folder,2):
            name=f'{labels["family"]}-{labels["location"]}'
            if name not in ('local-0','distributed-0','natural-0'):
                continue
            clean=damaged if name=='natural-0' else original
            r=game.inputs(clean)
            with torch.no_grad():
                out=forecast(game,net,game.feature_ranges(r),None)
            with torch.no_grad():
                altered=forecast(game,net,game.feature_ranges(game.inputs(damaged)),None)
            policy_readout=altered.cfv.numpy()[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
            saved=out.cfv.numpy()[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
            v=out.value.numpy()*game.scale
            log=out.log_belief.numpy()
            posterior=np.exp(log)
            mask=game.legal[game.row_obs]
            corrupted=perturb(saved,mask,rng,.03)
            joint_cfv=perturb(policy_readout,mask,rng,.03)
            damaged_value=perturb(v,np.ones_like(v,dtype=bool),rng,.15)
            valid=game.valid.reshape(-1,9)
            shifted=torch.from_numpy(perturb(log,valid,rng,1.5)).softmax(1).numpy()
            assert np.all(shifted[~valid]==0.)
            cn,cp,amount=coherent(game,net,seed+7)
            with torch.no_grad():
                co=forecast(game,cn,game.feature_ranges(game.inputs(cp)),None)
            cq=co.cfv.numpy()[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
            variants=[
                ('policy-only',damaged,lambda:policy_readout,{},0),
                ('value-clean',clean,lambda:value_proxy(game,clean,v),{},2),
                ('value-only',clean,lambda:value_proxy(game,clean,damaged_value),{'value_rms':.15},2),
                ('cfv-only',clean,lambda:corrupted,{'cfv_rms':.03},0),
                ('belief-clean',clean,lambda:belief_critic(game,clean,posterior),{},11),
                ('belief-only',clean,lambda:belief_critic(game,clean,shifted),
                 {'belief_tv':float(.5*np.abs(shifted-posterior).sum(1).mean())},11),
                ('policy-and-cfv',damaged,lambda:joint_cfv,{'cfv_rms':.03},0),
                ('coherent-weight',cp,lambda:cq,{'perturbation':amount},0)]
            save(output/f'coherent-{seed}-{name}.pt.gz',cn,None,
                 dict(game=game.name,variant='D',width=64,seed=seed,case=name),
                 dict(scale=amount,exploit=game.exploit(cp)))
            kept[f'{name}/coherent-policy']=cp
            kept[f'{name}/coherent-cfv']=cq
            for tag,p,readout,evidence,extra_sweeps in variants:
                clock=perf_counter()
                q=readout()
                proxy_seconds=perf_counter()-clock
                start=assessor.evaluate(p)
                for k,raw,deploy,work,_ in greedy(game,p,'row',critic=q,seed=seed):
                    if k not in (0,1,2,4,8,16,32):
                        continue
                    write(stream,dict(seed=seed,case=name,method=tag,budget=k,head_error=evidence,
                          original=start,raw=assessor.evaluate(raw),deployed=assessor.evaluate(deploy),
                          work=dict(work,seconds=work['seconds']+inference+proxy_seconds,
                                    tree_passes=work['tree_passes']+extra_sweeps)))
    np.savez_compressed(output/f'aux-{seed}-overlays.npz',**kept)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    for seed in (0,42):
        execute(Benchmark('leduc'),seed,args.checkpoints,args.output)


if __name__=='__main__':
    main()
