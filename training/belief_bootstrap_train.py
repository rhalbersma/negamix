"""Resumable supervised and neural-only exact-traversal training. BSL-1.0."""

from copy import deepcopy
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_net import BootstrapNNUE, policy_targets, rollout
from generic_neural_tree import evaluate, forward, policy, realization, strategic_step


def model(game, cfg, memory):
    net=BootstrapNNUE(len(game.features.vocabulary),game.width,cfg['variant'],
                      cfg['width'],memory,channels=game.channels).double()
    net.static_context=cfg.get('static_context',False)
    net.tied_regret=cfg.get('tied_regret',False)
    if net.tied_regret:
        net.regret=None
    if cfg.get('init_bias'):
        with torch.no_grad():
            net.policy.bias.add_(cfg['init_bias']*torch.randn_like(net.policy.bias))
    return net


def forecast(game, net, context, joint):
    return net(game.features,torch.from_numpy(context),
               torch.from_numpy(joint) if net.variant=='B' else None)


def tensor(x):
    return torch.as_tensor(x)


def losses(game, net, context, target, p, auxiliary=True, weighted=False, memory=None):
    out=forecast(game,net,context,target.joint)
    obs,rank=game.row_obs,game.row_rank
    mask=tensor(game.legal[obs])
    raw=out.policy[obs,rank]
    policy_scores=memory[0] if net.tied_regret and memory is not None else policy_targets(game,p)[obs,rank]
    errors=(raw-tensor(policy_scores)).square()
    weights=np.ones(len(obs))
    if weighted:
        weights=.1+target.weight[obs]/max(1e-12,float(target.weight.max()))
    result=(errors*tensor(weights[:,None]))[mask].mean()
    if auxiliary:
        result=result+.5*(out.value-tensor(target.value)).square().mean()
        result=result+(out.cfv-tensor(target.cfv)).square()[tensor(target.cfv_mask)].mean()
        if out.log_belief is not None:
            log_b=out.log_belief.masked_fill(~game.features.valid_deals,0.)
            ce=-(tensor(target.joint)*log_b).sum(1)
            result=result+.05*ce.mean()
    if memory is not None:
        regret,average,magnet=memory
        if not net.tied_regret:
            result=result+.25*(out.regret[obs,rank]-tensor(regret)).square()[mask].mean()
        # Realization rather than row-normalized strategy is the averaging state.
        result=result+.75*(out.average[obs,rank]-tensor(average)).square()[mask].mean()
        if magnet is not None:
            result=result+.25*(out.magnet[obs,rank]-tensor(magnet)).square()[mask].mean()
    return result


@torch.no_grad()
def metrics(game, net, average=False):
    p, reach, context, predicted=rollout(game,net,average)
    targets=game.targets(p,reach)
    out=forecast(game,net,context,targets.joint)
    results=dict(exploit=game.exploit(p))
    results['value_mae']=float(np.mean(np.abs(out.value.numpy()-targets.value)))*game.scale
    delta=np.abs(out.cfv.numpy()-targets.cfv)*game.scale
    results['cfv_mae']=float(delta[targets.cfv_mask].mean())
    mass=np.broadcast_to(targets.opponent_mass[...,None],delta.shape)
    valid=targets.cfv_mask&(mass>1e-12)
    results['conditional_cfv_mae']=float((delta[valid]/mass[valid]).mean())
    if net.variant=='B':
        predicted=targets.joint.copy()
    if net.belief is not None or net.variant=='B':
        positive=targets.joint>0
        diff=np.zeros_like(predicted)
        diff[positive]=targets.joint[positive]*np.log(
            targets.joint[positive]/np.maximum(predicted[positive],1e-300))
        reached=targets.reachable
        results['belief_kl']=float(diff[reached].sum(1).mean())
        results['belief_tv']=float(.5*np.abs(predicted-targets.joint)[reached].sum(1).mean())
        results['unreachable_belief_tv']=float(.5*np.abs(predicted-targets.joint)[~reached].sum(1).mean()
                                                if np.any(~reached) else 0.)
        legal=np.broadcast_to(game.valid.reshape(-1,game.channels**2),predicted.shape)&reached[:,None]
        pred, truth=predicted[legal],targets.joint[legal]
        ix=np.minimum(9,(pred*10).astype(int))
        results['belief_ece']=float(sum(abs((pred-truth)[ix==b].sum()) for b in range(10))/len(pred))
        rare=[]
        for i,s in enumerate(game.seat):
            if not reached[i]:
                continue
            actual=targets.joint[i].reshape(game.channels,game.channels)
            estimation=predicted[i].reshape(game.channels,game.channels)
            if s==1:
                actual,estimation=actual.T,estimation.T
            for r in range(game.ntypes):
                prob=actual[r].sum()
                if 0.<prob<.10:
                    rare.append(.5*np.abs(actual[r]/prob-
                                          estimation[r]/max(1e-300,estimation[r].sum())).sum())
        results['rare_conditional_tv']=float(np.mean(rare)) if rare else None
        results['rare_type_count']=len(rare)
    return results,p


def save(path, net, optimizer, cfg, stats, best=None):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temporary=path.with_name(path.name+'.tmp')
    with gzip.open(temporary,'wb',compresslevel=2) as stream:
        torch.save(dict(net=net.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
                        cfg=cfg,stats=stats,best=best,optimizer_type=type(optimizer).__name__ if optimizer else None,torch_rng=torch.get_rng_state(),
                        numpy_rng=np.random.get_state()),stream)
    temporary.replace(path)


def load(path):
    with gzip.open(path,'rb') as stream:
        return torch.load(stream,map_location='cpu',weights_only=False)


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def inference_seconds(game,net):
    x=game.features.subset([0])
    ranges=tensor(np.full((1,2*game.channels),1/game.channels))
    exact=tensor(game.prior[:1].reshape(1,game.channels**2)) if net.variant=='B' else None
    clock=perf_counter()
    for _ in range(40):
        net.infer(x,ranges,exact)
    return (perf_counter()-clock)/40


def supervised(game,cfg,emit,path,adam_steps,lbfgs_steps):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    net=model(game,cfg,False)
    started=perf_counter()
    teacher=game.exact_policy()
    target=game.targets(teacher)
    context=game.feature_ranges(game.inputs(teacher))
    teacher_seconds=perf_counter()-started
    elapsed=0.
    optimizer=torch.optim.AdamW(net.parameters(),lr=.008)
    stats=dict(iteration=0,steps=0,elapsed=0.,best=float('inf'),best_iteration=0)
    evaluation=0
    best=None

    def closure():
        optimizer.zero_grad(set_to_none=True)
        objective=losses(game,net,context,target,teacher,cfg['auxiliary'],cfg['weighted'])
        objective.backward()
        return objective

    def snapshot(stage, status='running'):
        nonlocal best,evaluation
        before=perf_counter()
        m,p=metrics(game,net)
        evaluation+=1
        if m['exploit']<stats['best']:
            stats.update(best=m['exploit'],best_iteration=stats['steps'])
            best=deepcopy(net.state_dict())
        stats['elapsed']=elapsed
        emit(dict(**cfg,stage=stage,status=status,teacher_seconds=teacher_seconds,
                  elapsed=elapsed,optimizer_steps=stats['steps'],iteration=stats['steps'],
                  traversals=evaluation,evaluation_seconds=perf_counter()-before,
                  parameter_count=parameter_count(net),best=stats['best'],
                  policy_tv=float(.5*np.abs(p-teacher).sum(1).mean()),**m))
        return m['exploit']<=1e-6

    done=snapshot('init')
    for t in range(1,adam_steps+1):
        if done:
            break
        before=perf_counter()
        closure()
        optimizer.step()
        elapsed+=perf_counter()-before
        stats['steps']+=1
        if t in (8,32,128,256,512,1024,adam_steps):
            done=snapshot('adam')
    if not done and lbfgs_steps:
        optimizer=torch.optim.LBFGS(net.parameters(),lr=1.,max_iter=8,history_size=10,
                                    tolerance_grad=1e-13,tolerance_change=1e-16,
                                    line_search_fn='strong_wolfe')
        for _ in range((lbfgs_steps+7)//8):
            before=perf_counter()
            prior=optimizer.state[next(iter(net.parameters()))].get('n_iter',0)
            optimizer.step(closure)
            elapsed+=perf_counter()-before
            stats['steps']+=optimizer.state[next(iter(net.parameters()))].get('n_iter',0)-prior
            if snapshot('lbfgs'):
                done=True
                break
    emit(dict(**cfg,stage='trained-export',status='passed' if done else 'budget-exhausted',
              elapsed=elapsed,optimizer_steps=stats['steps'],iteration=stats['steps'],
              traversals=evaluation,export_inference_seconds=inference_seconds(game,net),
              parameter_count=parameter_count(net),best=stats['best'],**metrics(game,net)[0]))
    # Preserve the actual gradient-optimized path independently of the
    # constructive capacity experiment.
    if cfg['game']=='leduc' and cfg['variant']=='D' and cfg['width']==64 and cfg['seed']==0 and cfg['auxiliary'] and not cfg['weighted']:
        save(path.with_name(path.stem+'-gradient.pt.gz'),net,optimizer,cfg,stats,best)
    if not done:
        before=perf_counter()
        factor=net.factor_supervised(game,teacher,target)
        elapsed+=perf_counter()-before
        if factor:
            done=snapshot('factorization',status='constructive-capacity')
            optimizer=None
    stats['inference_seconds']=inference_seconds(game,net)
    stats['elapsed']=elapsed
    stats['passed']=done
    stats['final']=metrics(game,net)[0]['exploit']
    save(path,net,optimizer,cfg,stats)
    emit(dict(**cfg,stage='export',status='passed' if done else 'budget-exhausted',
              elapsed=elapsed,optimizer_steps=stats['steps'],iteration=stats['steps'],
              traversals=evaluation,export_inference_seconds=stats['inference_seconds'],
              parameter_count=parameter_count(net),best=stats['best'],**metrics(game,net)[0]))


def conditional_force(game,p,targets):
    raw=targets.conditional[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
    return raw


def seek(game, net, optimizer, cfg, state, best, emit, path, limit, inner):
    width=game.width
    rows,rank=game.row_obs,game.row_rank
    legal=game.legal[rows]
    algo=cfg['method']
    horizon_check={1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,limit}
    for t in range(state['iteration']+1,limit+1):
        clock=perf_counter()
        p,reach,context,_=rollout(game,net)
        target=game.targets(p,reach)
        with torch.no_grad():
            previous=forecast(game,net,context,target.joint)
        regrets=previous.regret.numpy()[rows,rank]*state['regret_scale']
        accumulated=np.maximum(0.,previous.average.numpy()[rows,rank])*legal
        mass=forward(p,game.tree)
        average_power=2 if algo=='dcfr' else 1
        rate=2./(t+1) if average_power==1 else 6.*t/((t+1)*(2.*t+1))
        incoming=(1.-rate)*accumulated+rate*realization(p,mass,game.tree)
        magnet=None
        if algo=='mmd':
            m=previous.magnet.numpy()[rows,rank]*10.
            z=np.log(np.maximum(p,1e-12))
            count=game.game.counts[:,None]
            z-=np.sum(z*legal,axis=1,keepdims=True)/count
            if t==1:
                m=z.copy()
            q=conditional_force(game,p,target)
            q-=np.sum(q*legal,axis=1,keepdims=True)/count
            if 'mmd_params' in cfg:
                eta,alpha,gamma=cfg['mmd_params']
                update=(z+eta*(q+alpha*m))/(1.+eta*alpha)
                logp=np.where(legal,update,-np.inf)
                new=policy(np.exp(logp-logp.max(axis=1,keepdims=True)),game.game.counts)
                update-=np.sum(update*legal,axis=1,keepdims=True)/count
                magnet=((1.-gamma)*m+gamma*update)/10.
            else:
                update=(z+.1*(q+m))/1.1
                new=policy(np.exp(np.where(legal,update,-np.inf)),game.game.counts)
                magnet=(.95*m+.05*update)/10.
            scale=1.
            regrets.fill(0.)
        else:
            if t==1:
                regrets=.1*p
            new=p.copy()
            positive=t**1.5/(1.+t**1.5)
            negative=t**.5/(1.+t**.5)
            for s in (0,1):
                q,_=evaluate(new,forward(new,game.tree),game.tree,s)
                strategic_step(regrets,new,q,game.game.counts,game.game.seats,s,
                               algo=='dcfr',positive,negative)
                changed=game.game.seats==s
                new[changed]=policy(regrets,game.game.counts)[changed]
            scale=max(1.,np.max(np.abs(regrets)))
            regrets=regrets/scale
        state.update(regret_scale=float(scale),iteration=t)
        for _ in range(inner):
            optimizer.zero_grad(set_to_none=True)
            loss=losses(game,net,context,target,new,cfg['auxiliary'],cfg['weighted'],
                        (regrets,incoming,magnet))
            loss.backward()
            optimizer.step()
        if cfg.get('projection')=='head-lstsq':
            state['numeric_control_rank']=net.polish_heads(
                game,context,target.joint,new,(regrets,incoming,magnet))
            state['projection_solves']=state.get('projection_solves',0)+1
        state['elapsed']+=perf_counter()-clock
        state['steps']+=inner
        state['traversals']+=4 if algo=='mmd' else 8
        if t in horizon_check:
            current,p_new=metrics(game,net)
            readout,avg=metrics(game,net,True)
            ec=game.exploit(new)
            initial_value=game.exploit(p)
            chosen=min(current['exploit'],readout['exploit'])
            if chosen<state['best']:
                state.update(best=chosen,best_iteration=t,
                             best_readout='average' if readout['exploit']<current['exploit'] else 'current')
                best=deepcopy(net.state_dict())
            emit(dict(**cfg,stage='selfplay',iteration=t,optimizer_steps=state['steps'],
                      traversals=state['traversals'],elapsed=state['elapsed'],
                      parameter_count=parameter_count(net),initial_policy_exploit=initial_value,
                      projection_solves=state.get('projection_solves',0),
                      numeric_control_rank=state.get('numeric_control_rank'),
                      strategic_preprojection=ec,strategic_delta=ec-initial_value,
                      projection_delta=current['exploit']-ec,
                      projection_tv=float(.5*np.abs(new-p_new).sum(1).mean()),
                      average_projection_tv=float(.5*np.abs(policy(incoming,game.game.counts)-avg)
                                                  .sum(1).mean()),
                      best=state['best'],average_exploit=readout['exploit'],
                      average_belief_tv=readout.get('belief_tv'),**current))
            state['current_streak']=state.get('current_streak',0)+1 if current['exploit']<=1e-6 else 0
            state['average_streak']=state.get('average_streak',0)+1 if readout['exploit']<=1e-6 else 0
            state['streak']=max(state['current_streak'],state['average_streak'])
            if t==limit or state['streak']>=3 or t%256==0:
                save(path,net,optimizer,cfg,state,best)
            if state['streak']>=3:
                break
    return best


def selfplay(game,cfg,emit,path,limit,inner,resume):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    net=model(game,cfg,True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
    state=dict(iteration=0,steps=0,elapsed=0.,traversals=0,regret_scale=1.,
               best=float('inf'),best_iteration=0,streak=0)
    best=None
    if resume:
        old=load(path)
        if old['cfg']!=cfg:
            raise ValueError('resume configuration differs')
        net.load_state_dict(old['net'])
        optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['torch_rng'])
        np.random.set_state(old['numpy_rng'])
        state,best=old['stats'],old['best']
    else:
        first,_=metrics(game,net)
        emit(dict(**cfg,stage='init',iteration=0,steps=0,optimizer_steps=0,traversals=0,
                  elapsed=0.,parameter_count=parameter_count(net),**first))
    best=seek(game,net,optimizer,cfg,state,best,emit,path,limit,inner)
    current,_=metrics(game,net)
    average,_=metrics(game,net,True)
    state['inference_seconds']=inference_seconds(game,net)
    state['current_final']=current['exploit']
    state['average_final']=average['exploit']
    save(path,net,optimizer,cfg,state,best)
    status='passed' if state.get('streak',0)>=3 else 'budget-exhausted'
    emit(dict(**cfg,stage='export',status=status,iteration=state['iteration'],
              optimizer_steps=state['steps'],traversals=state['traversals'],
              elapsed=state['elapsed'],parameter_count=parameter_count(net),
              average_exploit=average['exploit'],best=state['best'],
              best_iteration=state['best_iteration'],
              export_inference_seconds=state['inference_seconds'],**current))
