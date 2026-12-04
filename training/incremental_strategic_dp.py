# SPDX-License-Identifier: BSL-1.0
"""Cached perfect-recall sequence DP and sparse unilateral coefficient deltas."""
from dataclasses import dataclass
import heapq
import numpy as np
from numba import njit


@njit
def initialise(coef, rows):
    values=coef.copy()
    continuation=np.zeros_like(coef)
    best=np.empty(len(rows))
    actions=np.empty(len(rows),dtype=np.int64)
    for i in range(len(rows)-1,-1,-1):
        parent,lo,hi=rows[i]
        action=lo
        for a in range(lo+1,hi):
            if values[a]>values[action]:
                action=a
        actions[i]=action
        best[i]=values[action]
        continuation[parent]+=best[i]
        values[parent]=coef[parent]+continuation[parent]
    return values,continuation,best,actions


@njit
def propagate(coef, values, continuation, best, actions, owner, rows, marked, indices, changes):
    # A row index is later than that of the unique owner of its parent
    # sequence. Process dirty rows in reverse order so a parent scans once.
    pending=[np.int64(0)]
    pending.pop()
    seq_updates=0
    info_updates=0
    comparisons=0
    switches=0
    for j in range(len(indices)):
        a=indices[j]
        change=changes[j]
        if change==0.:
            continue
        coef[a]+=change
        updated=coef[a]+continuation[a]
        if updated==values[a]:
            continue
        values[a]=updated
        seq_updates+=1
        i=owner[a]
        if i>=0 and not marked[i]:
            marked[i]=True
            heapq.heappush(pending,-i)
    while pending:
        i=-heapq.heappop(pending)
        marked[i]=False
        parent,lo,hi=rows[i]
        action=lo
        for a in range(lo+1,hi):
            if values[a]>values[action]:
                action=a
        comparisons+=hi-lo-1
        info_updates+=1
        switches+=int(action!=actions[i])
        actions[i]=action
        new=values[action]
        diff=new-best[i]
        best[i]=new
        if diff==0.:
            continue
        continuation[parent]+=diff
        updated=coef[parent]+continuation[parent]
        if updated==values[parent]:
            continue
        values[parent]=updated
        seq_updates+=1
        k=owner[parent]
        if k>=0 and not marked[k]:
            marked[k]=True
            heapq.heappush(pending,-k)
    return seq_updates,info_updates,comparisons,switches


@dataclass
class Graph:
    rows: np.ndarray
    owner: np.ndarray

    @classmethod
    def from_engine(cls,engine):
        rows=np.array(engine.rows,dtype=np.int64).reshape(-1,3)
        owner=np.full(engine.size,-1,dtype=np.int64)
        for i,(parent,lo,hi) in enumerate(rows):
            assert owner[parent]<i
            owner[lo:hi]=i
        assert all(owner[parent]<i for i,(parent,_,_) in enumerate(rows))
        return cls(rows,owner)

    @property
    def bytes(self):
        return self.rows.nbytes+self.owner.nbytes

    @property
    def comparisons(self):
        return int(np.sum(self.rows[:,2]-self.rows[:,1]-1))


class Cache:
    def __init__(self,graph,coef=None):
        self.graph=graph
        self.coef=np.zeros(len(graph.owner)) if coef is None else coef.copy()
        if coef is None:
            self.values=np.zeros_like(self.coef)
            self.continuation=np.zeros_like(self.coef)
            self.best=np.zeros(len(graph.rows))
            self.actions=graph.rows[:,1].copy()
        else:
            self.values,self.continuation,self.best,self.actions=initialise(self.coef,graph.rows)
        self.marked=np.zeros(len(graph.rows),dtype=bool)
        self.coefficient_updates=self.sequence_updates=self.infoset_updates=self.comparisons=self.switches=0

    def copy(self):
        other=object.__new__(type(self))
        other.graph=self.graph
        for k in ('coef','values','continuation','best','actions','marked'):
            setattr(other,k,getattr(self,k).copy())
        other.coefficient_updates=other.sequence_updates=other.infoset_updates=other.comparisons=other.switches=0
        return other

    def update(self,indices,changes):
        ix=np.asarray(indices,dtype=np.int64)
        dx=np.asarray(changes,dtype=float)
        self.coefficient_updates+=int(np.count_nonzero(dx))
        counts=propagate(self.coef,self.values,self.continuation,self.best,self.actions,
                         self.graph.owner,self.graph.rows,self.marked,ix,dx)
        self.sequence_updates+=counts[0]
        self.infoset_updates+=counts[1]
        self.comparisons+=counts[2]
        self.switches+=counts[3]
        return float(self.values[0])

    @property
    def bytes(self):
        return sum(getattr(self,k).nbytes for k in ('coef','values','continuation','best','actions','marked'))

    def counters(self):
        return {k:int(getattr(self,k)) for k in
                ('coefficient_updates','sequence_updates','infoset_updates','comparisons','switches')}


@njit
def deltas(roots,end,children,owners,info,chance,utility,sequence,seat,anchor,candidate,size):
    # Scratch reach is dense for indexing, but only union-subtree rows are read
    # or written. Anchor incoming reach is valid at each minimal dirty root.
    reach=np.empty(len(owners))
    out=np.zeros(size)
    visits=writes=0
    for root in roots:
        reach[root]=anchor[root]
        for h in range(root,end[root]):
            visits+=1
            if owners[h]==-1:
                d=(1-2*seat)*chance[h]*utility[h]*(reach[h]-anchor[h])
                if d!=0.:
                    out[sequence[h]]+=d
                    writes+=1
                continue
            for a,c in enumerate(children[h]):
                if c<0:
                    break
                reach[c]=reach[h]*candidate[info[h],a] if owners[h]==1-seat else reach[h]
    return out,visits,writes


class DirtyHistories:
    def __init__(self,tree):
        self.end=np.arange(1,len(tree[1])+1,dtype=np.int64)
        self.occurrences=[[] for _ in tree[-3]]
        for h in range(len(self.end)-1,-1,-1):
            if tree[1][h]>=0:
                self.occurrences[tree[2][h]].append(h)
            for c in tree[0][h]:
                if c<0:
                    break
                self.end[h]=max(self.end[h],self.end[c])

    def roots(self,changed):
        roots=[]
        count=0
        end=0
        for h in sorted(h for i in changed for h in self.occurrences[i]):
            count+=1
            if h>=end:
                roots.append(h)
                end=self.end[h]
        return np.asarray(roots,dtype=np.int64),count
