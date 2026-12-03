"""Public context, autoregressive reach, and exact training targets. BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch

from generic_leduc_games import load_game, GAMES_ORDER, LEDUC_RANKS
from kuhn13_uniform import kuhn13
from generic_neural_tree import best_responses, forward
from negamix_b import PublicFeatures


@njit
def values(p, tree):
    children, actors, info, chance, payoff = tree[:5]
    result = np.empty(len(actors))
    for h in range(len(actors)-1, -1, -1):
        actor = actors[h]
        if actor == -1:
            result[h] = payoff[h]
            continue
        result[h] = 0.
        for a, child in enumerate(children[h]):
            if child < 0:
                break
            prob = chance[child]/chance[h] if actor == -2 else p[info[h],a]
            result[h] += prob*result[child]
    return result


@njit
def collect(histories, matrix, no, seats, width, tree, p_reach, v, joint):
    children, _, _, chance_mass = tree[:4]
    channels=int(np.sqrt(joint.shape[1]))
    cfv=np.zeros((no,2,channels,width+1))
    mass=np.zeros((no,2,channels))
    expected=np.zeros(no)
    for h,obs,a,b in histories:
        w=chance_mass[h]
        if matrix:
            w=w*p_reach[h,0]*p_reach[h,1] if obs!=0 else 1.
            expected[obs]+=w*v[h]
        else:
            expected[obs]+=joint[obs,channels*a+b]*v[h]
        for s in range(2):
            i=a if s==0 else b
            m=chance_mass[h]*p_reach[h,1-s]
            mass[obs,s,i]+=m
            cfv[obs,s,i,0]+=m*(1-2*s)*v[h]
            if seats[obs]==s:
                for move, child in enumerate(children[h]):
                    if child<0:
                        break
                    cfv[obs,s,i,move+1]+=m*(1-2*s)*v[child]
    return cfv,mass,expected


@dataclass
class Targets:
    joint: np.ndarray
    fallback: np.ndarray
    reachable: np.ndarray
    weight: np.ndarray
    value: np.ndarray
    cfv: np.ndarray
    cfv_mask: np.ndarray
    conditional: np.ndarray
    opponent_mass: np.ndarray


class Benchmark:
    def __init__(self, name):
        if name not in (*GAMES_ORDER, 'kuhn13', *LEDUC_RANKS):
            raise ValueError('unknown game')
        self.name = name
        self.game = game = kuhn13() if name=='kuhn13' else load_game(name)
        self.channels = 13 if name == 'kuhn13' else LEDUC_RANKS.get(name, 3)
        self.tree = game.data
        self.width = game.data[-1]
        self.matrix = name in GAMES_ORDER[:3]
        self.ntypes = 1 if self.matrix else self.channels
        self.seat = np.zeros(len(game.observations), dtype=int)
        self.legal = np.zeros((len(self.seat),self.width),dtype=bool)
        self.row_obs,self.row_rank = game.groups.T
        for i,(obs,_) in enumerate(game.groups):
            self.seat[obs] = game.seats[i]
            self.legal[obs,:game.counts[i]] = True
        self.chance = np.zeros((len(self.seat),self.channels,self.channels))
        self.parent = np.full((len(self.seat),2),-1)
        self.depth = np.zeros(len(self.seat),dtype=int)
        self.histories = []
        children,owners,info,chance_mass = game.data[:4]
        payoff = game.data[4]
        self.scale = max(1.,np.max(np.abs(payoff)))

        def walk(h, cards, previous, depth):
            owner = owners[h]
            if owner == -1:
                return
            if owner >= 0:
                obs, rank = game.groups[info[h]]
                if cards[owner] != rank:
                    raise ValueError('deal rank inconsistent with public adapter')
                if self.matrix:
                    self.chance[obs,0,0]=1.
                else:
                    self.chance[obs,cards[0],cards[1]]+=chance_mass[h]
                    self.parent[obs] = previous
                    self.depth[obs] = depth
                self.histories.append((h,obs,*cards))
            for a,c in enumerate(children[h]):
                if c<0:
                    break
                walk(c,cards,(obs,a) if owner>=0 else previous,depth+int(owner>=0))

        if self.matrix:
            walk(0,(0,0),(-1,-1),0)
        else:
            deals = [(i,j) for i in range(self.channels) for j in range(self.channels)
                     if not name.startswith('kuhn') or i!=j]
            for h,cards in zip(children[0][children[0]>=0],deals,strict=True):
                walk(h,cards,(-1,-1),0)
        self.histories = np.asarray(self.histories)
        total = self.chance.sum(axis=(1,2),keepdims=True)
        self.prior = self.chance/total
        self.valid = self.chance>0
        self.levels = [np.flatnonzero(self.depth==depth) for depth in range(self.depth.max()+1)]
        self.features, self.tokens = self.encode()
        self.layer_features = [self.features.subset(group) for group in self.levels]
        self.layer_transitions = []
        self.cfv_mask=np.zeros((len(self.seat),2,self.channels,self.width+1),dtype=bool)
        self.cfv_mask[:,:,:self.ntypes,0]=True
        for obs,s in enumerate(self.seat):
            self.cfv_mask[obs,s,:self.ntypes,1:]=self.legal[obs]
        for group in self.levels:
            valid=group[self.parent[group,0]>=0]
            prev,move=self.parent[valid].T
            self.layer_transitions.append((valid,prev,move,self.seat[prev]))

    def encode(self):
        # The categorical public path and component features are additive
        # NNUE tokens. No hand, hidden board or realized type enters a bag.
        lookup = {}
        ids, offsets, paths = [], [0], []
        for obs, x in enumerate(self.game.observations):
            sides = []
            for seat in (0,1):
                keys = [('public-path',obs,seat),('perspective',seat,self.seat[obs]==seat)]
                keys.extend(('observed-bit',int(k),seat) for k in np.flatnonzero(x))
                row = [lookup.setdefault(k,len(lookup)) for k in keys]
                sides.append(row[0])
                ids.extend(row)
                offsets.append(len(ids))
            paths.append(sides)
        return PublicFeatures(torch.tensor(ids),torch.tensor(offsets),
                              torch.from_numpy(self.valid.reshape(-1,self.channels**2)),
                              torch.from_numpy(self.legal),tuple(lookup)), np.asarray(paths)

    def inputs(self, p):
        reach=np.ones((len(self.seat),2,self.channels))
        dense=self.dense(p)
        for group in self.levels:
            for obs in group:
                previous,action=self.parent[obs]
                if previous>=0:
                    reach[obs]=reach[previous]
                    reach[obs,self.seat[previous]]*=dense[previous,:,action]
        return reach

    def feature_ranges(self, reach):
        total=reach.sum(axis=-1,keepdims=True)
        return np.divide(reach,total,out=np.full_like(reach,1/self.channels),where=total>0.).reshape(-1,2*self.channels)

    def posterior(self, reach):
        mass=self.chance*reach[:,0,:,None]*reach[:,1,None,:]
        total=mass.sum(axis=(1,2))
        joint=np.divide(mass,total[:,None,None],out=self.prior.copy(),where=total[:,None,None]>0.)
        return joint.reshape(-1,self.channels**2),total

    def dense(self, p):
        shape=(len(self.seat),self.channels,p.shape[1])
        out=np.zeros(shape)
        out[self.row_obs,self.row_rank]=p
        return out

    def rows(self, p):
        return p[self.row_obs,self.row_rank]

    def targets(self, p, reach=None):
        reach=self.inputs(p) if reach is None else reach
        joint,total=self.posterior(reach)
        p_reach=forward(p,self.tree)
        v=values(p,self.tree)
        cfv,mass,expected=collect(self.histories,self.matrix,len(self.seat),self.seat,
                                  self.width,self.tree,p_reach,v,joint)
        conditional=np.divide(cfv,mass[...,None],out=np.zeros_like(cfv),where=mass[...,None]>0.)
        return Targets(joint,self.prior.reshape(-1,self.channels**2),total>0.,total,
                       expected/self.scale,cfv/self.scale,self.cfv_mask,conditional/self.scale,mass)

    def exact_policy(self):
        from pinned_root_oracle import PinnedOracle

        first=PinnedOracle(self.game,observation=0,seat=0)
        i=int(np.flatnonzero(self.game.seats==1)[0])
        second=PinnedOracle(self.game,observation=int(self.row_obs[i]),seat=1)
        neutral=self.legal[self.row_obs]/self.legal[self.row_obs].sum(1,keepdims=True)
        p=second.behavior(first.equilibrium.reply,neutral)
        p=first.behavior(first.equilibrium.realization,p)
        if self.exploit(p)>2e-8:
            raise RuntimeError('exact LP equilibrium verification failed')
        return p

    def exploit(self,p):
        return max(0.,float(best_responses(p,self.tree).sum())/2.)
