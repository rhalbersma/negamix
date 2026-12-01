"""Stationary and recurrent conditioning tests on archived strategic states. BSL-1.0."""

from copy import deepcopy
from dataclasses import asdict, replace
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model, save
from generic_neural_tree import evaluate, forward, policy
from nnue_cfr_optimizer import decode as old_decode
from strategic_memory import (AVERAGES, REPRESENTATIONS, Codec, Encoding, FittingTarget, State,
                              conditional_innovation, initialize_chart, read_memory, rho, strategic)


GATES=(1e-2,1e-3,1e-4,1e-5,1e-6)


def dump(stream,row):
    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


def config(seed):
    return dict(seed=seed,variant='D',width=64,init_bias=.08)


def anchors(game,seed,folder):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if game.name=='leduc':
        for gate in GATES:
            p=folder/f'nnue-leduc-{seed}-pdcfr+-gate-{gate:g}.pt.gz'
            old=load(p)
            net=model(game,old['cfg'],True)
            net.load_state_dict(old['net'])
            m=old['stats']
            s=old_decode(game,net,m['regret_scale'],m['average_mass'])
            yield gate,State(*s,m['iteration'],m['average_mass']), net,dict(
                anchor=p.name,sha256=sha256(p.read_bytes()).hexdigest())
    else:
        net=model(game,config(seed),True)
        p=rollout(game,net)[0]
        s=State(p,.1*p,np.zeros_like(p),0,0.)
        remaining=list(GATES)
        while remaining:
            s,_=strategic(game,s,1)
            e=game.exploit(policy(s.average,game.game.counts))
            while remaining and e<=remaining[0]:
                yield remaining.pop(0),s,net,dict(anchor='matched KP-3 analytic replay')
            if s.clock>8192:
                break


def pack_evaluation(game,result,exact,prior,extra=False):
    counts=game.game.counts
    q=policy(result.average,counts)
    tq=policy(exact.average,counts)
    r=result.regret-exact.regret
    # Compare clock-normalized numerator trajectories. Changing clock
    # alone is an irrelevant overall scaling of an average strategy.
    target=exact.average/max(exact.mass,1e-12)
    start=prior.average/max(prior.mass,1e-12)
    error=result.average/max(result.mass,1e-12)-target
    pr=policy(result.regret,counts)
    er=policy(exact.regret,counts)
    tv=.5*np.abs(pr-er).sum(1)
    real=exact.regret.sum(1)
    small=(real>1e-12)&(real<=np.quantile(real[real>1e-12],.1)) if np.any(real>1e-12) else real>1e-12
    active=exact.regret>1e-9
    found=result.regret>1e-9
    k=dict(current=game.exploit(result.p),average_exploit=game.exploit(q),
           current_target=game.exploit(exact.p),average_target=game.exploit(tq),
           rm_tv=float(tv.mean()),max_rm_tv=float(tv.max()),
           small_mass_rm_tv=float(tv[small].mean()) if small.any() else None,
           current_tv=float(.5*np.abs(result.p-exact.p).sum(1).mean()),
           average_tv=float(.5*np.abs(q-tq).sum(1).mean()),
           regret_rmse=float(np.sqrt((r*r).mean())),avg_rmse=float(np.sqrt((error*error).mean())),
           regret_relative_step=float(np.linalg.norm(r)/max(1e-14,np.linalg.norm(exact.regret-prior.regret))),
           average_relative_step=float(np.linalg.norm(error)/max(1e-14,np.linalg.norm(target-start))),
           missing=int(np.count_nonzero(active&~found)),spurious=int(np.count_nonzero(found&~active)))
    if extra:
        next_state,_=strategic(game,result,1)
        next_exact,_=strategic(game,exact,1)
        k.update(next_predictive=game.exploit(next_state.p),next_target=game.exploit(next_exact.p),
                 next_predictive_tv=float(.5*np.abs(next_state.p-next_exact.p).sum(1).mean()))
    return k


def distribution(v):
    x=np.abs(np.asarray(v)).flatten()
    y=x[x>1e-15]
    return dict(max=float(x.max(initial=0.)),rms=float(np.sqrt((x*x).mean())),
                minimum=float(y.min()) if len(y) else 0.,
                q10=float(np.quantile(y,.1)) if len(y) else 0.,zero=int(np.count_nonzero(x<=1e-15)))


def conditioning(game,net,prior,target,innovation,emit,raw):
    mask=game.legal[game.row_obs]
    c,conditional,measured=conditional_innovation(game,strategic(game,prior,16)[0])
    if not np.allclose(measured,innovation,rtol=0.,atol=2e-15):
        raise RuntimeError('conditional increment observer is out of sync')
    obs=game.targets(target.p)
    inp=torch.from_numpy(game.feature_ranges(game.inputs(target.p)))
    with torch.no_grad():
        o=net(game.features,inp)
        bag=net.accumulators(game.features)
        one=net.dense1(torch.cat((bag.reshape(len(inp),-1),inp),1)).clamp(0,1)
    spec=np.linalg.svd(np.column_stack((o.hidden.numpy(),np.ones(len(inp)))),compute_uv=False)
    nonzero=spec[spec>spec[0]*1e-12]
    raw.update(p=target.p,regret=target.regret,average=target.average,conditional=conditional,
               instant=innovation,reach=c,own_reach=forward(target.p,game.tree)[game.tree[6],game.game.seats],
               belief=obs.joint,cfv=obs.cfv,value=obs.value,feature_singular_values=spec)
    emit(dict(kind='conditioning',anchor_clock=prior.clock,anchor_exploit=game.exploit(
        policy(prior.average,game.game.counts)),regret=distribution(target.regret[mask]),
        positive_mass=distribution(target.regret.sum(1)),average_mass=distribution(target.average.sum(1)),
        counterfactual=distribution(innovation[mask]),conditional=distribution(conditional[mask]),
        active_counterfactual=distribution(innovation[mask & (target.regret>1e-9)]),
        rho=distribution(c),own_reach=distribution(raw['own_reach']),
        belief=distribution(obs.joint),cfv=distribution(obs.cfv[obs.cfv_mask]),value=distribution(obs.value),
        saturation=[float(((z<1e-12)|(z>1-1e-12)).double().mean()) for z in (bag,one,o.hidden)],
        head_design_rank=len(nonzero),head_design_condition=float(nonzero[0]/nonzero[-1]),
        background_to_update=float(np.linalg.norm(target.regret)/max(1e-14,np.linalg.norm(target.regret-prior.regret)))))


def gradients(net,task):
    v={}
    for name,value in task.components(net).items():
        grad,=torch.autograd.grad(value,net.dense1.weight,retain_graph=True)
        v[name]=grad.detach().flatten()
    norms={n:float(g.norm()) for n,g in v.items()}
    cos={n:float(torch.dot(g,v['regret']))/max(1e-300,norms[n]*norms['regret'])
         for n,g in v.items() if n!='regret'}
    return dict(grad_norm=norms,grad_cos_to_regret=cos)


def zero_heads(net):
    with torch.no_grad():
        for h in (net.regret,net.average,net.magnet):
            h.weight.zero_()
            h.bias.zero_()


def stationary(game,net,anchor,emit,archive,budget):
    after,inno=strategic(game,anchor,17)
    raw={}
    conditioning(game,net,anchor,after,inno,emit,raw)
    archive.update(raw)
    modes=[(Codec(rep,'clock' if rep!='raw' else 'raw'),'plain',False)
           for rep in REPRESENTATIONS]
    modes.extend((Codec('global',av),loss,aux) for av,loss,aux in [
        ('clock','head',False),('clock','strategic',False),('clock','head',True),
        ('factor','head',False),('factor','strategic',False),('root','head',False),
        ('root','strategic',False)])
    modes.extend((Codec(r,a),'head',False) for r,a in [('row-max','factor'),('mass','factor'),
                              ('root','root'),('reach','root')])
    for codec,loss,aux in modes:
        fitted=deepcopy(net)
        zero_heads(fitted)  # Identical shared initialization across coordinates.
        task=FittingTarget(game,after,codec,loss,aux)
        optimizer=torch.optim.Adam(fitted.parameters(),lr=1e-3)
        elapsed=0.
        for k in range(budget+1):
            if k in (0,1,4,16,32,64,budget):
                state=read_memory(game,fitted,task.encoded,codec,after.clock)
                emit(dict(kind='stationary',optimizer='adam',step=k,seconds=elapsed,**asdict(codec),
                          loss=loss,aux=aux,**gradients(fitted,task),**pack_evaluation(game,state,after,anchor,True)))
            if k==budget:
                break
            tick=perf_counter()
            optimizer.zero_grad(set_to_none=True)
            task.loss(fitted).backward()
            optimizer.step()
            elapsed+=perf_counter()-tick
    for codec in [Codec('global','clock'),Codec('mass','factor'),Codec('root','root')]:
        fitter=deepcopy(net)
        tick=perf_counter()
        enc=initialize_chart(game,fitter,after,codec)
        elapsed=perf_counter()-tick
        got=read_memory(game,fitter,enc,codec,after.clock)
        emit(dict(kind='stationary',optimizer='analytic',step=0,seconds=elapsed,**asdict(codec),
                  loss='analytic',aux=False,**pack_evaluation(game,got,after,anchor,True)))
    # Limited diagnostic only, from the same zero strategic-head chart.
    if game.name=='kuhn' or game.exploit(policy(anchor.average,game.game.counts))<2e-6:
        fitter=deepcopy(net)
        zero_heads(fitter)
        codec=Codec('global','clock')
        task=FittingTarget(game,after,codec,'head')
        opt=torch.optim.LBFGS(fitter.parameters(),max_iter=32,history_size=10,
                              line_search_fn='strong_wolfe')
        count=0
        def closure():
            nonlocal count
            count+=1
            opt.zero_grad()
            loss=task.loss(fitter)
            loss.backward()
            return loss
        tick=perf_counter()
        opt.step(closure)
        elapsed=perf_counter()-tick
        got=read_memory(game,fitter,task.encoded,codec,after.clock)
        emit(dict(kind='stationary',optimizer='lbfgs-control',step=count,seconds=elapsed,**asdict(codec),
                  loss='head',aux=False,**pack_evaluation(game,got,after,anchor,True)))


def reset_moments(opt,mode,net,old_global,new_global):
    if mode=='reset':
        opt.state.clear()
    elif mode=='first-only':
        for s in opt.state.values():
            if 'exp_avg' in s:
                s['exp_avg'].zero_()
    elif mode=='scale-coordinate':
        # Output-only affine coordinate conversion under global regret scaling.
        # For plain MSE and frozen inputs, gradients scale with y. Joint trunk
        # and per-head-normalized losses do not admit this scalar conversion.
        ratio=old_global/new_global
        for p in (net.regret.weight,net.regret.bias):
            with torch.no_grad():
                p.mul_(ratio)
            if p in opt.state:
                opt.state[p]['exp_avg'].mul_(ratio)
                opt.state[p]['exp_avg_sq'].mul_(ratio**2)


def recurrent(game,net,anchor,codec,k,mode,emit,steps,epochs,save_path=None,loss='head',seed=0,adaptive=False):
    fit=deepcopy(net)
    initial=initialize_chart(game,fit,anchor,codec)
    if mode in ('scale-coordinate','fixed-head-keep'):
        fit.requires_grad_(False)
        for head in (fit.policy,fit.regret,fit.average):
            head.requires_grad_(True)
    optimizer=torch.optim.Adam(fit.parameters(),lr=1e-3)
    current=read_memory(game,fit,initial,codec,anchor.clock)
    reference=anchor
    observed=anchor.average.copy()
    learned_elapsed=adam_elapsed=reference_elapsed=observer_elapsed=0.
    template=initial

    total_updates=0
    for iteration in range(1,epochs+1):
        stopped=False
        tick=perf_counter()
        target,innovation=strategic(game,current,k)
        task=FittingTarget(game,target,codec,loss)
        reset_moments(optimizer,mode,fit,template.global_regret,task.encoded.global_regret)
        learned_elapsed+=perf_counter()-tick
        template=task.encoded
        for inner in range(steps):
            tick=perf_counter()
            optimizer.zero_grad(set_to_none=True)
            task.loss(fit).backward()
            optimizer.step()
            adam_elapsed+=perf_counter()-tick
            total_updates+=1
            if adaptive and inner+1 in (2,4,8,16,32):
                tick=perf_counter()
                candidate=read_memory(game,fit,template,codec,target.clock)
                a=target.average/max(target.mass,1e-12)
                b=current.average/max(current.mass,1e-12)
                rerror=np.linalg.norm(candidate.regret-target.regret)
                aerror=np.linalg.norm(a-candidate.average/max(candidate.mass,1e-12))
                stopped=(rerror <= .25*np.linalg.norm(target.regret-current.regret)
                         and aerror <= .25*np.linalg.norm(a-b))
                learned_elapsed+=perf_counter()-tick
                if stopped:
                    break
        tick=perf_counter()
        predicted=read_memory(game,fit,template,codec,target.clock)
        learned_elapsed+=perf_counter()-tick
        tick=perf_counter()
        reference,_=strategic(game,reference,k)
        reference_elapsed+=perf_counter()-tick
        tick=perf_counter()
        observed=strategic(game,replace(current,average=observed),k)[0].average
        observer_elapsed+=perf_counter()-tick
        e=pack_evaluation(game,predicted,target,current,True)
        counts=game.game.counts
        emit(dict(kind='recurrent',iteration=iteration,K=k,moments=mode,loss=loss,steps=steps,
                  adam_updates=total_updates,adaptive=adaptive,criterion_met=bool(stopped),**asdict(codec),**e,clock=target.clock,
                  oracle_seconds=reference_elapsed,adam_seconds=adam_elapsed,
                  other_training_seconds=learned_elapsed,observer_seconds=observer_elapsed,
                  reference_avg=game.exploit(policy(reference.average,counts)),
                  exact_average_of_projected_trajectory=game.exploit(policy(observed,counts)),
                  raw_average_target_exploit=game.exploit(policy(target.average,counts)),
                  rms_innovation=float(np.sqrt((innovation**2).mean())),
                  tree_passes=4*k*iteration,critic_calls=2*k*iteration,
                  raw_state_bytes=sum(x.nbytes for x in (target.p,target.regret,target.average,innovation)),
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        current=predicted
    if save_path is not None:
        save(save_path,fit,optimizer,dict(**config(seed),codec=asdict(codec),K=k,moments=mode,loss=loss),
             dict(clock=current.clock,global_regret=template.global_regret,average_mass=template.average_mass,
                  iterations=epochs,adam_updates=total_updates,adam_elapsed=adam_elapsed,reference_clock=anchor.clock))
    return current


def reconstruction(game,net,anchor,emit,approximate):
    codec=Codec('mass','factor')
    fit=deepcopy(net)
    enc=initialize_chart(game,fit,anchor,codec)
    decoded=read_memory(game,fit,enc,codec,anchor.clock)
    counts=game.game.counts
    for name,state in [('exact',anchor),('analytic-decoded',decoded),
                       ('predictive-policy-only',State(anchor.p,.1*anchor.p,np.zeros_like(anchor.average),0,0.)),
                       ('average-policy-only',State(policy(anchor.average,counts),.1*policy(anchor.average,counts),
                                                    np.zeros_like(anchor.average),0,0.)),
                       ('policy-with-exact-average',replace(anchor,regret=.1*anchor.p)),
                       ('policy-with-exact-regret',replace(anchor,average=np.zeros_like(anchor.average))),
                       ('approximate-normalized',approximate)]:
        for k in (0,1,4,17,64,256):
            result,_=strategic(game,state,k)
            expected,_=strategic(game,anchor,k)
            emit(dict(kind='resume-reconstruction',state=name,updates=k,
                      **pack_evaluation(game,result,expected,anchor),
                      anchor_loss=game.exploit(policy(anchor.average,counts))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--games',nargs='+',choices=['kuhn','leduc'],default=['kuhn','leduc'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--stationary-steps',type=int,default=64)
    parser.add_argument('--phase',choices=['stationary','recurrent','all'],default='all')
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    small=Benchmark('kuhn')
    p=np.full((len(small.row_obs),small.width),.5)
    strategic(small,State(p,.1*p,np.zeros_like(p),0,0.),1)
    small.targets(p)
    rho(small,p)
    for name in args.games:
        game=Benchmark(name)
        for seed in args.seeds:
            with gzip.open(args.output/f'{args.phase}-{name}-{seed}.jsonl.gz','wt') as stream:
                raw={}
                for stage,s,net,source in anchors(game,seed,args.checkpoints):
                    info=dict(game=name,seed=seed,gate=stage,**source)
                    def emit(row):
                        dump(stream,dict(**info,**row))
                    if args.phase in ('stationary','all'):
                        archive={}
                        stationary(game,net,s,emit,archive,args.stationary_steps)
                        raw.update({f'{stage:g}/{k}':v for k,v in archive.items()})
                    if args.phase in ('recurrent','all') and stage in (1e-3,1e-6):
                        epochs=16 if name=='leduc' else 12
                        for codec in (Codec('raw','raw'),Codec('global','clock'),Codec('mass','factor'),Codec('root','root')):
                            for k in (1,4,17,64):
                                recurrent(game,net,s,codec,k,'keep',emit,8,epochs,
                                    args.output/f'checkpoint-{name}-{seed}-{stage:g}-{codec.regret}-K{k}.pt.gz'
                                    if k in (17,64) and codec.regret in ('global','root') else None,seed=seed)
                        for variant in ('reset','first-only'):
                            recurrent(game,net,s,Codec('root','root'),17,variant,emit,8,epochs)
                        for variant in ('fixed-head-keep','scale-coordinate'):
                            recurrent(game,net,s,Codec('global','clock'),17,variant,emit,8,epochs,loss='plain')
                        recurrent(game,net,s,Codec('root','root'),17,'keep',emit,32,8,adaptive=True)
                        a=recurrent(game,net,s,Codec('mass','factor'),1,'keep',emit,16,1)
                        # Align exact and approximate reconstructions at the
                        # same strategic clock even if their policies differ.
                        exact,_=strategic(game,s,1)
                        reconstruction(game,net,exact,emit,a)
                    print(name,seed,stage,flush=True)
                if raw:
                    np.savez_compressed(args.output/f'{name}-{seed}-targets.npz',**raw)


if __name__=='__main__':
    main()
