"""W64 analytic search-enhanced self-play. SPDX-License-Identifier: BSL-1.0."""

import argparse
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import policy_targets, rollout
from belief_bootstrap_train import forecast, load, model, parameter_count, save
from cfr_optimizer import SCHEDULES, discount, batch
from generic_neural_tree import best_responses, evaluate, forward, policy, realization
from nnue_cfr_optimizer import decode


ROUNDS=(0,1,2,4,8,16)
TIMES=(.10,.25,.5,1.,2.,4.,8.,16.)
SCHEDULE=SCHEDULES['pdcfr+']
LADDER=('pennies','rps','perturbed','kuhn','kuhn13','leduc')


@dataclass
class Work:
    inference: float=0.
    strategy: float=0.
    search: float=0.
    guard: float=0.
    targets: float=0.
    fitting: float=0.
    orchestration: float=0.
    full_passes: int=0
    critics: int=0
    calls_br: int=0
    calls_lp: int=0
    public_forwards: int=0
    projections: int=0
    strategic_rounds: int=0
    teacher_rounds: int=0
    evaluation_seconds: float=0.

    def seconds(self):
        return self.inference+self.strategy+self.search+self.guard+self.targets+self.fitting+self.orchestration


def weights(t):
    return ((t-1.)/t)**SCHEDULE.gamma


def strategic(p,r,a,mass,t,n,tree,work,teacher=False):
    if not n:
        return p,r,a,mass,t
    t0=perf_counter()
    p,r,a=p.copy(),r.copy(),a.copy()
    innovations=np.zeros_like(p)
    batch(p,r,a,innovations,tree,SCHEDULE.kind,SCHEDULE.alpha,SCHEDULE.beta,
          SCHEDULE.gamma,SCHEDULE.damping,t,t+n,0,0)
    for k in range(t+1,t+n+1):
        mass=weights(k)*mass+1.
    work.full_passes+=4*n
    work.critics+=2*n
    if teacher:
        work.search+=perf_counter()-t0
        work.teacher_rounds+=n
    else:
        work.strategy+=perf_counter()-t0
        work.strategic_rounds+=n
    return p,r,a,mass,t+n


def certify(game,anchor,offers,work):
    start=perf_counter()
    result=anchor.copy()
    best=best_responses(anchor,game.tree)
    for p in offers:
        q=best_responses(p,game.tree)
        for s in (0,1):
            if q[1-s] < best[1-s]-2e-15:
                result[game.game.seats==s]=p[game.game.seats==s]
                best[1-s]=q[1-s]
    work.calls_br+=2*(1+len(offers))
    work.full_passes+=3*(1+len(offers))
    work.guard+=perf_counter()-start
    return result


def offer(game,p,budget,work,verified):
    new,_,acc,_,_=strategic(p,.1*p,np.zeros_like(p),0.,0,budget,game.tree,work,True)
    prior=perf_counter()
    avg=policy(acc,game.game.counts)
    work.search+=perf_counter()-prior
    return (certify(game,p,(avg,new),work) if verified else avg),avg


def target_step(game,p,r,a,mass,t,teacher,work,net=None):
    """Update using a biased alternative-continuation critic."""
    t0=perf_counter()
    p,r,a=p.copy(),r.copy(),a.copy()
    t+=1
    counts=game.game.counts
    seats=game.game.seats
    legal=game.legal[game.row_obs]
    if net is not None:
        context=game.feature_ranges(game.inputs(teacher))
        out=forecast(game,net,context,None)
        qnet=out.cfv.numpy()[game.row_obs,seats,game.row_rank,1:]*game.scale
        work.public_forwards+=1
    for s in (0,1):
        occ=forward(p,game.tree)
        if net is None:
            # Keep current upstream reach but substitute teacher behavior
            # during the continuation backup. This is a surrogate CFV.
            q,_=evaluate(teacher,occ,game.tree,s)
            work.full_passes+=1
            work.critics+=1
        else:
            q=qnet
        work.full_passes+=1
        a[seats==s]=weights(t)*a[seats==s]+realization(p,occ,game.tree)[seats==s]
        g=q-(p*q).sum(1,keepdims=True)
        changed=seats==s
        r[changed]=np.maximum(discount(t-1,SCHEDULE.alpha,1.)*r[changed]+g[changed],0.)*legal[changed]
        pred=np.maximum(discount(t,SCHEDULE.alpha,1.)*r+g,0.)*legal
        p[changed]=policy(pred,counts)[changed]
    work.strategic_rounds+=1
    work.strategy+=perf_counter()-t0
    return p,r,a,weights(t)*mass+1,t


def reset_from(game,p,work):
    tick=perf_counter()
    state=p,.1*p,realization(p,forward(p,game.tree),game.tree),1.,0
    work.full_passes+=1
    work.targets+=perf_counter()-tick
    return state


@torch.no_grad()
def fit_residual(game,net,p,a):
    context=game.feature_ranges(game.inputs(p))
    out=forecast(game,net,context,None)
    x=np.column_stack((out.hidden.numpy(),np.ones(len(context))))
    start_policy=out.policy.numpy().reshape(len(context),-1)
    start_average=out.average.numpy().reshape(len(context),-1)
    policy_delta=policy_targets(game,p).reshape(len(context),-1)-start_policy
    average_delta=game.dense(a).reshape(len(context),-1)-start_average
    residual=np.column_stack((policy_delta,average_delta))
    coeff,_,rank,_=np.linalg.lstsq(x,residual,rcond=1e-10)
    n=net.policy.out_features
    for head,delta in ((net.policy,coeff[:,:n]),(net.average,coeff[:,n:])):
        head.weight.add_(torch.from_numpy(delta[:-1].T))
        head.bias.add_(torch.from_numpy(delta[-1]))
    return int(rank)


def readout(game,net,work):
    tick=perf_counter()
    avg=rollout(game,net,True)[0]
    work.inference+=perf_counter()-tick
    work.public_forwards+=len(game.levels)
    return avg


def blueprint(game,cfg,path):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    net=model(game,cfg,True)
    if path:
        old=load(path)
        net.load_state_dict(old['net'])
    return net


def checkpoint(path,net,cfg,meta):
    save(path,net,None,cfg,meta)


@torch.no_grad()
def train(game,cfg,horizon,seconds,path,emit,initial=None,resume=False, snapshots=True):
    net=blueprint(game,cfg,initial if not resume else None)
    work=Work()
    meta=dict(generation=0,clock=0,regret_scale=1.,average_mass=0.,passed=[])
    if resume:
        old=load(path)
        if old['cfg']!=cfg:
            raise ValueError('resume configuration differs')
        meta=old['stats']
        work=Work(**meta['work'])
        net.load_state_dict(old['net'])
        torch.set_rng_state(old['torch_rng'])
        np.random.set_state(old['numpy_rng'])
    started=meta['generation']
    bypass=cfg['method']
    budget=cfg['B_train']
    for gen in range(started+1,horizon+1):
        if work.seconds()>=seconds:
            break
        begin=perf_counter()
        charged=work.seconds()
        tick=perf_counter()
        if gen==1:
            p=rollout(game,net,bool(initial))[0]
            r,a=.1*p,np.zeros_like(p)
            t=0
            mass=0.
            work.public_forwards+=len(game.levels)
            before=p
        else:
            p,r,a=decode(game,net,meta['regret_scale'],meta['average_mass'])
            t=meta['clock']
            mass=meta['average_mass']
            work.public_forwards+=1
            before=readout(game,net,work)
        work.inference+=perf_counter()-tick-(work.seconds()-charged)
        rank=None
        raw=None
        teacher_base=before
        if bypass in ('A','D'):
            updates=1+(budget if bypass=='D' else 0)
            p,r,a,mass,t=strategic(p,r,a,mass,t,updates,game.tree,work)
            improved=policy(a,game.game.counts)
        elif bypass in ('B','B-raw','E'):
            improved,raw=offer(game,before,budget,work,bypass!='B-raw')
            p,r,a,mass,t=reset_from(game,improved,work)
        elif bypass in ('C-exact','C-neural'):
            teacher_base=p
            improved,raw=offer(game,p,budget,work,True)
            p,r,a,mass,t=target_step(game,p,r,a,mass,t,improved,work,
                                     net if bypass=='C-neural' else None)
        else:
            raise ValueError(f'unknown method {bypass}')
        scale=max(1.,float(np.max(np.abs(r))))
        a_normal=a/mass
        if bypass=='E':
            # Only the existing policy and average readouts are adjusted.
            # Subsequent offers always start fresh from the exported average.
            tick=perf_counter()
            rank=fit_residual(game,net,p,a_normal)
            work.public_forwards+=1
            work.fitting+=perf_counter()-tick
        else:
            tick=perf_counter()
            targets=game.targets(p)
            work.full_passes+=3
            work.targets+=perf_counter()-tick
            tick=perf_counter()
            if not net.factor_supervised(game,p,targets,(r/scale,a_normal)):
                raise ValueError(f'{game.name} budget {budget} chart exceeds W64')
            work.fitting+=perf_counter()-tick
        work.projections+=1
        work.orchestration+=max(0.,perf_counter()-begin-(work.seconds()-charged))
        tick=perf_counter()
        current=rollout(game,net)[0]
        learned=rollout(game,net,True)[0]
        before_e=game.exploit(before)
        target_e=game.exploit(improved)
        after_e=game.exploit(learned)
        current_e=game.exploit(current)
        teacher_before=game.exploit(teacher_base) if bypass.startswith('C-') else before_e
        teacher_after=current_e if bypass.startswith('C-') else after_e
        record=dict(**cfg,game=game.name,unit='BB/hand' if game.name=='leduc' else 'native payoff/hand',
                    generation=gen,optimizer_clock=t,seconds=work.seconds(),E_before=before_e,
                    E_search=target_e,E_after=after_e,current=current_e,
                    teacher_before=teacher_before,teacher_after=teacher_after,
                    teacher_readout='current' if bypass.startswith('C-') else 'average',
                    raw_teacher=game.exploit(raw) if raw is not None else target_e,
                    raw_average_target=game.exploit(policy(a,game.game.counts)),
                    retained_gain=teacher_before-teacher_after,search_gain=teacher_before-target_e,
                    retention=(teacher_before-teacher_after)/(teacher_before-target_e) if teacher_before-target_e>1e-9 else None,
                    max_average_row_tv=float(.5*np.abs(learned-policy(a,game.game.counts)).sum(1).max()),
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    parameter_count=parameter_count(net),residual_rank=rank)
        work.evaluation_seconds+=perf_counter()-tick
        meta.update(generation=gen,clock=t,regret_scale=scale,average_mass=mass,work=asdict(work))
        emit(dict(**record,work=asdict(work)))
        if snapshots:
            for gate in TIMES:
                if gate not in meta['passed'] and work.seconds()>=gate:
                    meta['passed'].append(gate)
                    checkpoint(path.with_name(path.name.replace('.pt.gz',f'-t{gate:g}.pt.gz')),net,cfg,meta)
        if gen % 512 == 0:
            checkpoint(path,net,cfg,meta)
    checkpoint(path,net,cfg,meta)


def scenarios(name,kind,full):
    yield 'A',0
    for b in ROUNDS[1:]:
        yield 'D',b
        yield 'B',b
    for method in ('B-raw','C-exact','C-neural','E'):
        for b in (2,8) if full else (4,):
            yield method,b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path)
    parser.add_argument('--games',nargs='+',choices=LADDER,default=LADDER[:4])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--seconds',type=float,required=True)
    parser.add_argument('--generations',type=int,default=30000)
    parser.add_argument('--regime',choices=('cold','residual'),default='cold')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--methods',nargs='+',choices=('A','B','B-raw','C-exact','C-neural','D','E'))
    parser.add_argument('--budgets',type=int,nargs='+',choices=ROUNDS)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    tiny=Benchmark('kuhn')
    p=np.full((len(tiny.row_obs),tiny.width),.5)
    strategic(p,.1*p,np.zeros_like(p),0.,0,1,tiny.tree,Work())
    certify(tiny,p,(p,),Work())
    tiny.targets(p)
    for name in args.games:
        game=Benchmark(name)
        for seed in args.seeds:
            source=(args.checkpoints/f'factor-{name}-cfr+-{seed}-gate-0.001.pt.gz'
                    if args.regime=='residual' else None)
            for method,budget in scenarios(name,args.regime,args.full):
                if ((args.methods and method not in args.methods) or
                        (args.budgets and budget not in args.budgets)):
                    continue
                tag=f'{args.regime}-{name}-{seed}-{method}-{budget}'
                cfg=dict(method=method,B_train=budget,seed=seed,variant='D',width=64,
                         init_bias=.08,regime=args.regime,
                         source=source.name if source else None,
                         source_sha256=sha256(source.read_bytes()).hexdigest() if source else None)
                restart=args.resume and (args.output/f'{tag}.pt.gz').exists()
                with gzip.open(args.output/f'{tag}.jsonl.gz','at' if restart else 'wt') as stream:
                    train(game,cfg,args.generations,args.seconds,args.output/f'{tag}.pt.gz',
                          lambda row:stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n'),
                          source,resume=restart)
                print(tag,flush=True)


if __name__=='__main__':
    main()
