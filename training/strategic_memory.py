"""Equivalent predictive CFR memory coordinates and masked fitting losses. BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch

from belief_bootstrap_net import policy_targets
from cfr_optimizer import SCHEDULES, advance, discount
from generic_neural_tree import evaluate, forward, policy


REPRESENTATIONS=('raw','global','row-max','mass','reach','root')
AVERAGES=('raw','clock','factor','root')
RULE=SCHEDULES['pdcfr+']
FLOOR=1e-12
MASS_UNIT=1e-6


@dataclass
class State:
    p: np.ndarray
    regret: np.ndarray
    average: np.ndarray
    clock: int
    mass: float


@dataclass(frozen=True)
class Codec:
    regret: str
    average: str


@dataclass
class Encoding:
    regret: np.ndarray
    average: np.ndarray
    scale: np.ndarray
    global_regret: float
    average_mass: float


@njit
def opponent_mass(reach,info,actors,chance,n):
    mass=np.zeros(n)
    for h in range(len(info)):
        if actors[h]>=0:
            mass[info[h]]+=chance[h]*reach[h,1-actors[h]]
    return mass


def rho(game,p):
    return opponent_mass(forward(p,game.tree),game.tree[2],game.tree[1],
                         game.tree[3],len(p))


def encode(game,state,codec):
    r=np.maximum(0.,state.regret)
    a=np.maximum(0.,state.average)
    scales=np.zeros_like(r)
    global_r=1.
    avg_mass=max(state.mass,FLOOR)
    if codec.regret in ('global','root'):
        global_r=max(FLOOR,float(r.max()))
        r=r/global_r
        if codec.regret=='root':
            r=np.sqrt(r)
    elif codec.regret in ('row-max','mass'):
        mass=r.max(1) if codec.regret=='row-max' else r.sum(1)
        r=np.divide(r,mass[:,None],out=np.zeros_like(r),where=mass[:,None]>0.)
        scales[:,0]=np.sqrt(mass) if codec.regret=='row-max' else np.arcsinh(mass/MASS_UNIT)
    elif codec.regret=='reach':
        r=r/np.maximum(rho(game,state.p),FLOOR)[:,None]
        global_r=max(FLOOR,float(r.max()))
        r=r/global_r
    if codec.average!='raw':
        a=a/avg_mass
    if codec.average=='factor':
        row=a.sum(1)
        a=np.divide(a,row[:,None],out=np.zeros_like(a),where=row[:,None]>0.)
        scales[:,1]=np.arcsinh(row/MASS_UNIT)
    elif codec.average=='root':
        a=np.sqrt(a)
    return Encoding(r,a,scales,global_r,avg_mass)


def decode(game,p,encoded,codec,clock):
    legal=game.legal[game.row_obs]
    r=np.maximum(encoded.regret,0.)*legal
    a=np.maximum(encoded.average,0.)*legal
    if codec.regret=='global':
        r=r*encoded.global_regret
    elif codec.regret=='root':
        r=r**2*encoded.global_regret
    elif codec.regret=='row-max':
        r=r*np.maximum(encoded.scale[:,0],0.)[:,None]**2
    elif codec.regret=='mass':
        r=policy(r,game.game.counts)*(MASS_UNIT*np.sinh(np.clip(encoded.scale[:,0],0.,80.)))[:,None]
    elif codec.regret=='reach':
        r=r*encoded.global_regret*np.maximum(rho(game,p),FLOOR)[:,None]
    if codec.average=='factor':
        a=policy(a,game.game.counts)*(MASS_UNIT*np.sinh(np.clip(encoded.scale[:,1],0.,80.)))[:,None]
    elif codec.average=='root':
        a=a*a
    if codec.average!='raw':
        a=a*encoded.average_mass
    return State(p,r,a,clock,encoded.average_mass)


def strategic(game,state,rounds):
    p,r,a=[v.copy() for v in (state.p,state.regret,state.average)]
    innovation=np.zeros_like(p)
    t=state.clock
    advance((p,r,a,innovation),game.tree,RULE,t,t+rounds)
    m=state.mass
    for k in range(t+1,t+rounds+1):
        m=((k-1)/k)**RULE.gamma*m+1.
    return State(p,r,a,t+rounds,m),innovation


def conditional_innovation(game,state):
    """Observe the actual per-seat reach and advantage of the next update."""
    p=state.p.copy()
    counts=game.game.counts
    seats=game.game.seats
    legal=game.legal[game.row_obs]
    masses=np.zeros(len(p))
    instant=np.zeros_like(p)
    t=state.clock+1
    for se in (0,1):
        reach=forward(p,game.tree)
        q,_=evaluate(p,reach,game.tree,se)
        rows=seats==se
        masses[rows]=opponent_mass(reach,game.tree[2],game.tree[1],
                                  game.tree[3],len(p))[rows]
        increment=(q-(p*q).sum(1,keepdims=True))*legal
        instant[rows]=increment[rows]
        if se==0:
            accumulated=np.maximum(discount(t-1,RULE.alpha,1.)*state.regret+increment,0.)
            p[rows]=policy(discount(t,RULE.alpha,1.)*accumulated+increment,counts)[rows]
    advantages=np.divide(instant,masses[:,None],out=np.zeros_like(instant),where=masses[:,None]>0.)
    return masses,advantages,instant


def encoded_step(game,p,encoded,codec,clock,rounds=1):
    exact,innovation=strategic(game,decode(game,p,encoded,codec,clock),rounds)
    return exact.p,encode(game,exact,codec),exact.clock,innovation


def active_scale_columns(codec):
    return [i for i,yes in enumerate((codec.regret in ('row-max','mass'),codec.average=='factor')) if yes]


class FittingTarget:
    def __init__(self,game,state,codec,mode,auxiliary=False):
        self.game,self.state,self.codec=game,state,codec
        self.mode,self.auxiliary=mode,auxiliary
        self.encoded=encode(game,state,codec)
        self.context=torch.from_numpy(game.feature_ranges(game.inputs(state.p)))
        self.mask=torch.from_numpy(game.legal[game.row_obs])
        self.rows=game.row_obs,game.row_rank
        self.scale_columns=active_scale_columns(codec)
        self.destination=dict(policy=torch.from_numpy(policy_targets(game,state.p)[self.rows]),
                              regret=torch.from_numpy(self.encoded.regret),
                              average=torch.from_numpy(self.encoded.average))
        if self.scale_columns:
            self.destination['magnet']=torch.from_numpy(self.encoded.scale)
        self.weights={}
        for head,x in self.destination.items():
            active=x[:,self.scale_columns] if head=='magnet' else x[self.mask]
            self.weights[head]=1. if mode=='plain' else 1/max(1e-4,float(active.square().mean()))
        exact_avg=policy(state.average,game.game.counts)
        self.exact_avg=torch.from_numpy(exact_avg)
        self.exact_rm=torch.from_numpy(policy(state.regret,game.game.counts))
        self.mass_weight=torch.from_numpy(np.sqrt(np.maximum(rho(game,state.p),1e-4)))
        self.mass_weight=self.mass_weight/self.mass_weight.mean()
        self.target=game.targets(state.p) if auxiliary else None

    def components(self,net):
        out=net(self.game.features,self.context)
        result={}
        for key,dst in self.destination.items():
            actual=getattr(out,key)[self.rows]
            error=actual-dst
            if key=='magnet':
                v=error[:,self.scale_columns].square().mean()
            elif self.mode=='strategic':
                v=(error.square()*self.mass_weight[:,None])[self.mask].mean()
            else:
                v=error[self.mask].square().mean()
            result[key]=v*self.weights[key]
        if self.mode=='strategic':
            for key,expected in [('regret',self.exact_rm),('average',self.exact_avg)]:
                raw=getattr(out,key)[self.rows]
                clamped=raw.clamp_min(0.)
                if (key=='regret' and self.codec.regret=='root' or
                        key=='average' and self.codec.average=='root'):
                    clamped=clamped.square()
                scores=(clamped+1e-5)*self.mask
                distribution=scores/scores.sum(1,keepdim=True)
                result[key]=result[key]+((distribution-expected).square()*
                                          self.mass_weight[:,None])[self.mask].mean()
        if self.target is not None:
            aux=self.target
            belief=out.log_belief.masked_fill(~self.game.features.valid_deals,0.)
            result['belief']=-(torch.from_numpy(aux.joint)*belief).sum(1).mean()*.05
            result['value']=(out.value-torch.from_numpy(aux.value)).square().mean()
            delta=out.cfv-torch.from_numpy(aux.cfv)
            result['cfv']=delta[torch.from_numpy(aux.cfv_mask)].square().mean()
        return result

    def loss(self,net):
        return sum(self.components(net).values())


@torch.no_grad()
def read_memory(game,net,template,codec,clock):
    from belief_bootstrap_net import rollout

    p,_,ctx,_=rollout(game,net)
    out=net(game.features,torch.from_numpy(ctx))
    ix=game.row_obs,game.row_rank
    memory=Encoding(out.regret.numpy()[ix],out.average.numpy()[ix],out.magnet.numpy()[ix],
                    template.global_regret,template.average_mass)
    return decode(game,p,memory,codec,clock)


@torch.no_grad()
def initialize_chart(game,net,state,codec):
    encoded=encode(game,state,codec)
    if not net.factor_supervised(game,state.p,game.targets(state.p),
                                 (encoded.regret,encoded.average,encoded.scale)):
        raise ValueError('state chart exceeds W64')
    return encoded


def restore_checkpoint(game,path):
    """Restore W64 weights, Adam state, codec, global scales and strategic clock."""
    from belief_bootstrap_train import load, model
    old=load(path)
    cfg=old['cfg']
    stats=old['stats']
    c=Codec(**cfg['codec'])
    net=model(game,cfg,True)
    net.load_state_dict(old['net'])
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    opt.load_state_dict(old['optimizer'])
    meta=Encoding(None,None,None,stats['global_regret'],stats['average_mass'])
    state=read_memory(game,net,meta,c,stats['clock'])
    torch.set_rng_state(old['torch_rng'])
    np.random.set_state(old['numpy_rng'])
    return net,opt,state,c
