# SPDX-License-Identifier: BSL-1.0
"""Sample-only optimistic Hedge in Negamix's three simultaneous matrix games."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from matrix_ladder import GAMES, nashconv


def probabilities(logits):
    exp = np.exp(logits-logits.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


class RealizedGame:
    """The learner receives only its own actions, rewards and sampling odds."""
    def __init__(self, payoff):
        self._payoff = payoff

    def play(self, policy, rng, games):
        draws = rng.random((2,games))
        actions = np.sum(draws[:,:,None]>=policy.cumsum(axis=1)[:,None,:-1],axis=2)
        realized = self._payoff[actions[0],actions[1]]
        return (actions[0],realized),(actions[1],-realized)


def sampled_force(actions, rewards, policy, baseline):
    """Unbiased importance-weighted reward above an action-independent baseline."""
    estimate = np.bincount(actions,weights=rewards-baseline,
                           minlength=len(policy))/(len(actions)*policy)
    return estimate-estimate.mean()


class PolicyTable:
    def __init__(self, initial):
        self._logits = initial.copy()

    def logits(self):
        return self._logits.copy()

    def move(self, delta):
        self._logits += delta

    def average_checkpoint(self, mean):
        return np.log(mean),mean.copy()

    def checkpoint(self):
        return self.logits()


class PolicyNNUE:
    """Exact entropic mirror step through the existing output-bias coordinates.

    Each seat has exactly one information set and one private type. The
    strategy output bias spans its entire gauge-fixed policy space.
    """
    def __init__(self, initial, seed):
        import torch
        from negamix_nnue import NegamixNNUE

        self.torch = torch
        self.actions = initial.shape[1]
        self.net = NegamixNNUE(2,1,self.actions,accumulator=256,width=64,
                              joint_input=False).double().eval()
        self.net.initialize(seed)
        self.net.requires_grad_(False)
        self.features = SimpleNamespace(indices=torch.tensor([0,1]),
                                        offsets=torch.tensor([0,1,2]))
        self.compat = torch.ones((1,1,1),dtype=torch.float64)
        self.mask = torch.ones((1,2,1),dtype=torch.bool)
        self.legal = torch.ones((1,self.actions),dtype=torch.bool)
        self.move(initial-self.logits())

    def _output(self, net):
        return net(self.features,self.compat,self.mask,self.legal,
                   ranges=self.compat.expand(1,2,1))

    def logits(self):
        return self._output(self.net)['policy_logits'].reshape(2,self.actions).numpy().copy()

    def move(self, delta):
        self.net.policy.bias.add_(self.torch.from_numpy(delta).flatten())

    def average_checkpoint(self, mean):
        net = copy.deepcopy(self.net)
        target = np.log(mean)
        delta = target-self.logits()
        net.policy.bias.add_(self.torch.from_numpy(delta).flatten())
        scored = self._output(net)['policy'].reshape(2,self.actions).numpy().copy()
        return net.state_dict(),scored

    def checkpoint(self):
        return self.net.state_dict()


def learn(actors, simulator, rng, rounds, batch, eta, exploration, method, observer):
    """The observer receives copies on a fixed clock; its return value is ignored."""
    previous = np.zeros_like(actors.logits())
    baseline = np.zeros(2)
    total = np.zeros_like(previous)
    for t in range(1,rounds+1):
        logits = actors.logits()
        current = probabilities(logits)
        played = (1-exploration)*current+exploration/current.shape[1]
        experiences = simulator.play(played,rng,batch)
        force = np.stack([sampled_force(a,r,played[i],baseline[i])
                          for i,(a,r) in enumerate(experiences)])
        if method == 'optimistic':
            delta = eta*(2*force-previous)
        else:
            # Entropy-regularized mirror descent with a uniform magnet.
            # Both eta and alpha decay, so the limiting objective is unregularized.
            scale = (max(1,t/64))**.25
            alpha,step = .25/scale,eta/scale
            centered = logits-logits.mean(axis=1,keepdims=True)
            delta = step*(force-alpha*centered)/(1+step*alpha)
        actors.move(delta)
        previous = force
        baseline = np.asarray([reward.mean() for _,reward in experiences])
        total += played
        observer(t,played.copy(),total/t)
    return total/rounds


def run(game, form, seed, rounds, batch, eta, exploration, report, method, root):
    payoff = GAMES[game]
    rng = np.random.default_rng(seed)
    initial = rng.normal(0.,.9,size=(2,len(payoff)))
    actors = PolicyTable(initial) if form=='tabular' else PolicyNNUE(initial,30_000+seed)
    simulator = RealizedGame(payoff)
    records = []
    start = perf_counter()
    observer_seconds = 0.
    inference = 0

    def observe(t,played,average):
        nonlocal observer_seconds,inference
        if t!=1 and t%report and t!=rounds:
            return
        started = perf_counter()
        _,deployed = actors.average_checkpoint(average)
        inference += int(form=='nnue')*2
        records.append(dict(round=t,games=t*batch,
                      current=float(nashconv(payoff,*played)/2),
                      average=float(nashconv(payoff,*average)/2),
                      deployed=float(nashconv(payoff,*deployed)/2),
                      average_policy=average.tolist(),current_policy=played.tolist(),
                      projection_error=float(np.max(abs(deployed-average)))))
        observer_seconds += perf_counter()-started

    average = learn(actors,simulator,rng,rounds,batch,eta,exploration,method,observe)
    train_seconds = perf_counter()-start-observer_seconds
    checkpoint, deployed = actors.average_checkpoint(average)
    tail = records[-32:]
    window = {m:dict(maximum=max(r[m] for r in tail),median=float(np.median([r[m] for r in tail])),
                     endpoint=tail[-1][m]) for m in ('current','average','deployed')}
    root.mkdir(exist_ok=True,parents=True)
    file = root/f'{game}-{form}-{method}-{seed}'
    if form=='nnue':
        inference += 2
        path = file.with_suffix('.pt')
        actors.torch.save(dict(current=actors.checkpoint(),average=checkpoint,
                              game=game,seed=seed,architecture=(256,64),
                              features='two perspective tokens, one private type',
                              parameter_count=sum(p.numel() for p in actors.net.parameters())),path)
    else:
        path = file.with_suffix('.npz')
        np.savez_compressed(path,current=actors.checkpoint(),average=checkpoint)
    policy_initial = probabilities(initial)
    initial_play = (1-exploration)*policy_initial+exploration/len(payoff)
    row = dict(game=game,form=form,method=method,seed=seed,rounds=rounds,batch=batch,
               games=rounds*batch,eta=eta,exploration=exploration,
               initial=float(nashconv(payoff,*initial_play)/2),window=window,window_count=len(tail),
               passed=len(tail)==32 and window['deployed']['maximum']<.001,
               train_seconds=train_seconds,observer_seconds=observer_seconds,
               train_inference=(rounds+1 if form=='nnue' else 0),observer_inference=inference,
               checkpoint=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               deployed_policy=deployed.tolist(),trace=records)
    file.with_suffix('.json').write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--forms',nargs='+',choices=('tabular','nnue'),default=['tabular','nnue'])
    p.add_argument('--games',nargs='+',choices=tuple(GAMES),default=list(GAMES))
    p.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    p.add_argument('--rounds',type=int,default=8192)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--eta',type=float,default=.4)
    p.add_argument('--exploration',type=float,default=.02)
    p.add_argument('--report',type=int,default=128)
    p.add_argument('--methods',nargs='+',choices=('optimistic','annealed'),default=['optimistic'])
    args = p.parse_args()
    if 'nnue' in args.forms:
        import torch
        torch.set_num_threads(1)
    for game in args.games:
        for form in args.forms:
            for method in args.methods:
                for seed in args.seeds:
                    row = run(game,form,seed,args.rounds,args.batch,args.eta,
                              args.exploration,args.report,method,args.output)
                    print({k:row[k] for k in ('game','form','seed','method','games','window','passed')},flush=True)
