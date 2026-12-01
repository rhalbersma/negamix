"""Public forests and local sparse opponent response maps. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
import hashlib

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        data = np.ascontiguousarray(value)
        h.update(str((data.dtype.str, data.shape)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


@dataclass
class Forest:
    observation: int
    roots: np.ndarray
    nodes: np.ndarray
    infos: np.ndarray
    root_slot: np.ndarray


class PublicForests:
    """An adapter observation names a public boundary. Validate closure explicitly."""

    def __init__(self, game):
        self.game = game
        self.children, self.owners, self.info, self.chance, self.payoff, self.seq = game.data[:6]
        self.parent_seq, self.counts, self.seats, self.width = game.data[-4:]
        self.observed = np.full(len(self.owners), -1, dtype=int)
        decisions = self.info >= 0
        self.observed[decisions] = game.groups[self.info[decisions], 0]
        self.end = np.arange(len(self.owners)) + 1
        for h in range(len(self.end)-1,-1,-1):
            for c in self.children[h]:
                if c < 0:
                    break
                self.end[h] = self.end[c]
        self.occurrences = np.bincount(self.info[decisions], minlength=len(self.counts))
        self.forests = {}
        self.invalid = set()

    def forest(self, observation):
        if observation in self.invalid:
            raise ValueError('boundary is not closed under information sets')
        if observation in self.forests:
            return self.forests[observation]
        starts = np.array([0]) if observation == -1 else np.flatnonzero(self.observed == observation)
        if not len(starts) or np.any(starts[1:] < self.end[starts[:-1]]):
            self.invalid.add(observation)
            raise ValueError('boundary roots are missing or overlap')
        ids = np.concatenate([np.arange(h, self.end[h]) for h in starts])
        all_infos = self.info[ids]
        counts = np.bincount(all_infos[all_infos>=0], minlength=len(self.counts))
        live = np.flatnonzero(counts)
        if np.any(counts[live] != self.occurrences[live]):
            self.invalid.add(observation)
            raise ValueError('boundary is not closed under information sets')
        root_slot = np.repeat(np.arange(len(starts)), self.end[starts]-starts)
        result = Forest(observation, starts, ids, live, root_slot)
        self.forests[observation] = result
        return result

    def successors(self, forest):
        """Next public decisions, skipping mandatory chance/revelation edges."""
        found = set()

        def feed(h):
            if self.owners[h] >= 0:
                found.add(int(self.observed[h]))
            elif self.owners[h] == -2:
                for c in self.children[h]:
                    if c >= 0:
                        feed(c)

        for root in forest.roots:
            if self.owners[root] == -2:
                feed(root)
            else:
                for c in self.children[root]:
                    if c >= 0:
                        feed(c)
        # Deterministic depth-first public traversal. The closure test rejects
        # any candidate region whose starts extend outside this parent forest.
        child = []
        for observation in sorted(found):
            if observation == forest.observation:
                continue
            try:
                sub = self.forest(observation)
            except ValueError:
                continue
            if len(sub.nodes) < len(forest.nodes) and np.all(np.isin(sub.roots,forest.nodes)):
                child.append(sub)
        return child

    def prefix(self, forest, depth):
        """Balanced cutoff, retreated to avoid an information-set split."""
        nodes = forest.nodes
        absolute = np.zeros(len(self.owners),dtype=int)
        for h in nodes:
            for c in self.children[h]:
                if c < 0:
                    break
                absolute[c] = absolute[h] + int(self.owners[h]>=0)
        limit = int(absolute[nodes].max()) if depth is None else depth
        if limit < 0:
            raise ValueError('depth must be nonnegative')
        while True:
            live_ids = self.info[nodes[(self.info[nodes]>=0)&(absolute[nodes]<limit)]]
            present = np.bincount(live_ids,minlength=len(self.counts))
            split = (present>0)&(present!=self.occurrences)
            if not np.any(split):
                break
            partial = nodes[(self.info[nodes]>=0)&(absolute[nodes]<limit)]
            limit = int(absolute[partial[split[self.info[partial]]]].min())
        prefix, kinds = [], []
        j = 0
        while j<len(nodes):
            h = nodes[j]
            actor = int(self.owners[h])
            prefix.append(h)
            if actor>=0 and absolute[h]>=limit:
                kinds.append(-3)
                # Each tree is stored in depth-first preorder.
                j += self.end[h]-h
            else:
                kinds.append(actor)
                j += 1
        return limit,np.array(prefix),np.array(kinds),np.flatnonzero(present)

    def ancestor_reach(self, policy, keys):
        """Outgoing own realization reach for the requested ancestor sequences."""
        result = np.ones(len(keys))
        for index,(i,a) in enumerate(keys):
            while i>=0:
                result[index] *= policy[i,a]
                i,a = self.parent_seq[i]
        return result


@njit
def sparse_inputs(nodes, root_slot, children, owners, info, chance, payoff, seq,
                  h_offset, o_offset, entry_h, entry_o, policy, hero, terminal_rows, width):
    keys = np.zeros(len(owners),dtype=np.int64)
    factors = np.ones(len(owners))
    row = np.empty(len(nodes),dtype=np.int64)
    col = np.empty_like(row)
    data = np.empty(len(nodes))
    n=0
    for j in range(len(nodes)):
        h = nodes[j]
        slot = root_slot[j]
        if h == terminal_rows[slot]:
            keys[h] = entry_h[slot]
        actor = owners[h]
        if actor == -1:
            i,a = seq[1-hero,h]
            row[n] = entry_o[slot]
            if i>=0 and o_offset[i]>=0:
                row[n] = o_offset[i]+a
            col[n] = keys[h]
            data[n] = (2*hero-1)*chance[h]*payoff[h]*factors[h]
            n+=1
        else:
            for a,c in enumerate(children[h]):
                if c<0:
                    break
                keys[c]=keys[h]
                factors[c]=factors[h]
                if actor==hero:
                    i=info[h]
                    if h_offset[i]>=0:
                        keys[c]=h_offset[i]+a
                    else:
                        factors[c]*=policy[i,a]
    return row[:n],col[:n],data[:n]


@dataclass
class LocalMap:
    hero: int
    observation: int
    hero_keys: np.ndarray
    opponent_keys: np.ndarray
    starts_hero: np.ndarray
    starts_opp: np.ndarray
    hero_infos: np.ndarray
    fixed_infos: np.ndarray
    opponent_infos: np.ndarray
    hero_flow: np.ndarray
    rival_flow: np.ndarray
    hero_offsets: np.ndarray
    rival_offsets: np.ndarray
    entry_of_row: np.ndarray
    payoff: object
    scope: str
    version: str


def local_map(public, forest, selected, policy, hero, assemble=None):
    """Fold a fixed hero suffix into coefficients independent of ancestor reach."""
    if assemble is None:
        def assemble(shape, hs, os, h, o, fixed):
            r,c,v=sparse_inputs(forest.nodes,forest.root_slot,public.children,public.owners,
                                public.info,public.chance,public.payoff,public.seq,
                                h,o,hs,os,policy,hero,forest.roots,public.width)
            payoff=coo_matrix((v,(r,c)),shape=shape).tocsr()
            payoff.eliminate_zeros()
            return payoff
    return make_local_map(public, forest.observation, forest.roots, forest.infos,
                          public.seq[:,forest.roots], selected, policy, hero, assemble)


def make_local_map(public, observation, identity, infos, sequences, selected, policy, hero,
                   assemble):
    """Build realization coordinates independently of the history representation."""
    foe=1-hero
    editable=selected[public.seats[selected]==hero]
    fixed=np.setdiff1d(infos[public.seats[infos]==hero],editable)
    opponent=infos[public.seats[infos]==foe]
    hk,hs=np.unique(sequences[hero],axis=0,return_inverse=True)
    ok,os=np.unique(sequences[foe],axis=0,return_inverse=True)
    width=public.width
    hero_offsets=np.full(len(public.counts),-1,dtype=np.int64)
    rival_offsets=hero_offsets.copy()
    hero_offsets[editable]=len(hk)+np.arange(len(editable))*width
    rival_offsets[opponent]=len(ok)+np.arange(len(opponent))*width

    def flow(infos, offsets, keys):
        outside={tuple(key):i for i,key in enumerate(keys)}
        result=[]
        for i in infos:
            k,a=public.parent_seq[i]
            if k>=0 and offsets[k]>=0:
                result.append(offsets[k]+a)
            else:
                try:
                    result.append(outside[(k,a)])
                except KeyError as error:
                    raise ValueError('editable region skips an own ancestor information set') from error
        return np.array(result,dtype=np.int64)

    hflow=flow(editable,hero_offsets,hk)
    oflow=flow(opponent,rival_offsets,ok)
    who=np.arange(len(ok)+len(opponent)*width)
    for i,origin in zip(opponent,oflow):
        start=rival_offsets[i]
        who[start:start+width]=who[origin]
    shape=(len(who),len(hk)+len(editable)*width)
    payoff=assemble(shape,hs,os,hero_offsets,rival_offsets,fixed)
    return LocalMap(hero,observation,hk,ok,hs,os,editable,fixed,opponent,
                    hflow,oflow,hero_offsets,rival_offsets,who,payoff,
                    digest(identity,editable,hk,ok),digest(policy[fixed]))


@njit
def plan(policy, infos, offsets, flow, counts, incoming):
    result=np.zeros(len(incoming)+len(infos)*policy.shape[1])
    result[:len(incoming)]=incoming
    for i,source in zip(infos,flow):
        for a in range(counts[i]):
            result[offsets[i]+a]=result[source]*policy[i,a]
    return result


@njit
def vector_support(left, delta, fraction, infos, offsets, flow, counts, entries):
    """One exact support value and right derivative per opponent entry sequence."""
    value=left+fraction*delta
    slope=delta.copy()
    actions=np.zeros(len(infos),dtype=np.int64)
    for k in range(len(infos)-1,-1,-1):
        i=infos[k]
        start=offsets[i]
        chosen=start
        for j in range(start+1,start+counts[i]):
            if value[j]>value[chosen] or (value[j]==value[chosen] and slope[j]>slope[chosen]):
                chosen=j
        value[flow[k]]+=value[chosen]
        slope[flow[k]]+=slope[chosen]
        actions[k]=chosen-start
    return value[:entries],slope[:entries],actions


@njit
def recover(policy, infos, offsets, counts, realization):
    result=policy.copy()
    for i in infos:
        b=offsets[i]
        total=realization[b:b+counts[i]].sum()
        if total>0.:
            result[i,:counts[i]]=realization[b:b+counts[i]]/total
    return result


def realization(public, model, policy, incoming):
    return plan(policy,model.hero_infos,model.hero_offsets,model.hero_flow,
                public.counts,incoming)


def response(public, model, x, payoff=None, direction=None, fraction=0.):
    if payoff is None:
        payoff=model.payoff
    base=payoff@x
    delta=np.zeros_like(base) if direction is None else payoff@direction
    return vector_support(base,delta,fraction,model.opponent_infos,model.rival_offsets,
                          model.rival_flow,public.counts,len(model.opponent_keys))
