"""Local neural strategic state and exact capped-Leduc targets. SPDX-License-Identifier: BSL-1.0."""
from math import hypot

import numpy as np
from numba import njit
import torch
from torch import nn

from neural_wide import Net
from neural_only import A
from tabular_leduc import realization, sequence_arrays


REGRET_UNIT = .05
INITIAL_REGRET = .01
UNIFORM_MIX = 1e-7
ALGORITHMS = ('cfr+', 'optimism', 'ireg')


class StrategicNet(Net):
    """The historic width-64 trunk with a shared action-regret readout."""
    def __init__(self):
        super().__init__(64)
        self.regret = nn.Linear(64,18)
        nn.init.zeros_(self.regret.weight)
        nn.init.constant_(self.regret.bias, INITIAL_REGRET/REGRET_UNIT)
        with torch.no_grad():
            self.out.weight[7:].zero_()
            self.out.bias[7:].zero_()

    def forward(self, features, mass, mask):
        support = mask[:,None,:]
        shared = self.features(features.to(self.ft.weight.dtype))
        raw = self.out(shared)
        regret = self.regret(shared).reshape(-1,3,A)
        logits = raw[:,7:].reshape(-1,3,A).masked_fill(~support,-torch.inf)
        cfv = raw[:,1:7].reshape(-1,2,3)
        cfv = cfv-(cfv*mass).sum((1,2))[:,None,None]/2
        return raw[:,0], cfv, logits, regret


def rm(regret, legal):
    positive = np.where(legal,np.maximum(regret,0.),0.)
    mass = positive.sum(axis=-1,keepdims=True)
    uniform = legal/np.maximum(legal.sum(axis=-1,keepdims=True),1)
    return np.divide(positive,mass,out=np.broadcast_to(uniform,positive.shape).copy(),
                     where=mass>0.)


@njit
def sequence_action_values(rows, policy, values):
    # The same bottom-up own-continuation sum used in tabular_leduc.cfr_step.
    for row in rows:
        for start in row[1:]:
            if start<0:
                break
            for rank in range(3):
                values[row[0]+rank] += policy[start+rank]*values[start+rank]
    return values


class CappedCritic:
    def __init__(self, game):
        self.game = game
        self.rows = [sequence_arrays(g) for g in game.groups]
        self.entries = []
        self.transpose = game.matrix.T.tocsr()
        for groups in game.groups:
            node,action,sequence = [],[],[]
            for _,starts,h in groups:
                for a,start in enumerate(starts):
                    node.append(h)
                    action.append(a)
                    sequence.append(start)
            self.entries.append((np.asarray(node),np.asarray(action),
                                 np.asarray(sequence)[:,None]+np.arange(3)))

    def vectors(self,p):
        vectors = []
        for n,(h,a,s) in zip(self.game.seq,self.entries):
            policy = np.zeros(n)
            policy[s] = p[h,:,a]
            vectors.append(policy)
        return vectors

    def plans(self, vectors):
        return [realization(rows,p,n) for rows,p,n in zip(self.rows,vectors,self.game.seq)]

    def action_values(self,p,seats):
        vectors = self.vectors(p)
        x,y = self.plans(vectors)
        q = np.zeros_like(p)
        for seat in seats:
            payoffs = self.game.matrix@y if seat==0 else -(self.transpose@x)
            values = sequence_action_values(self.rows[seat],vectors[seat],payoffs/2)
            h,a,s = self.entries[seat]
            q[h,:,a] = values[s]
        return q


def cfr_targets(regret, policy, q, legal, optimistic):
    # PR #18 leduc_adaptive_optimism.py, trust arm. Zero norm disables optimism.
    force = np.where(legal,q-(policy*q).sum(axis=-1,keepdims=True),0.)
    target = np.where(legal,np.maximum(regret+force,0.),0.)
    if not optimistic:
        return target,rm(target,legal)
    norm = np.linalg.norm(regret,axis=-1,keepdims=True)
    ratio = np.divide(np.linalg.norm(force,axis=-1,keepdims=True),norm+1e-15)
    lam = np.where(norm>0.,.5/(1+ratio)**2,0.)
    return target,rm(target+lam*force,legal)


@njit
def active_prefix(regret, q):
    """The direct active-prefix predictor from PR #18's ireg_alternating."""
    total = regret+q
    d = total-np.max(total)
    norm = 0.
    for value in regret:
        norm = hypot(norm,value)
    if norm==0.:
        return d
    # The maximum shifted coordinate is the shift itself, so it cannot
    # exceed the requested norm. No inactive tail entry enters the quadratic.
    values = np.sort(d)[::-1]
    s, squares, shift = 0., 0., 0.
    for i,value in enumerate(values):
        relative = value/norm
        s += relative
        squares += relative*relative
        count = i+1
        shift = norm*(-s+np.sqrt(max(0.,s*s+count*(1-squares))))/count
        if count==len(values) or values[count]<=-shift:
            break
    return d+shift


@njit
def predict(regret, q, mask):
    shifted = np.zeros_like(regret)
    for h in range(len(mask)):
        n = mask[h].sum()
        if n:
            for rank in range(3):
                shifted[h,rank,:n] = active_prefix(regret[h,rank,:n],q[h,rank,:n])
    return shifted


def ireg_targets(critic, regret, old_policy, mask):
    # PR #18 simultaneous Jacobi predictor/corrector uses two joint critics.
    q = critic.action_values(old_policy,(0,1))
    shifted = predict(regret,q,mask)
    legal = mask[:,None,:]
    prediction = rm(shifted,legal)
    u = critic.action_values(prediction,(0,1))
    delta = u-q
    target = np.where(legal,np.maximum(shifted+delta-(prediction*delta).sum(-1,keepdims=True),0.),0.)
    return target,rm(target,legal)
