"""Disposable sparse frontier blocks. SPDX-License-Identifier: BSL-1.0."""

from collections import defaultdict, OrderedDict
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol

from numba import njit
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix

from negamix_boundary import digest,local_map


class SuccessorAdapter(Protocol):
    """State keys are stable. The block cache retains no adjacency."""

    def frontier(self, roots, nodes, kinds, source, destination, offsets, rival, hero): ...
    def terminals(self, roots, policy, rival, hero): ...
    def public_key(self, history): ...


@njit
def route(roots,nodes,kinds,children,info,chance,payoff,seq,
          source,destination,offsets,rival,hero):
    cols=np.empty(len(nodes),dtype=np.int64)
    rows=np.empty_like(cols)
    for k,h in enumerate(roots):
        j=np.searchsorted(nodes,h)
        cols[j],rows[j]=source[k],destination[k]
    front=[]; tr=[]; tc=[]; td=[]
    for j in range(len(nodes)):
        h,actor=nodes[j],kinds[j]
        if actor==-3:
            front.append((h,cols[j],rows[j]))
        elif actor==-1:
            i,a=seq[1-hero,h]
            tr.append(rival[i]+a if i>=0 and rival[i]>=0 else rows[j])
            tc.append(cols[j])
            td.append((2*hero-1)*chance[h]*payoff[h])
        else:
            for a,c in enumerate(children[h]):
                if c<0:
                    break
                index=np.searchsorted(nodes,c)
                rows[index]=rows[j]
                cols[index]=cols[j]
                if actor==hero:
                    k=offsets[info[h]]
                    if k<0:
                        raise ValueError('prefix has an uneditable hero row')
                    cols[index]=k+a
    return front,tr,tc,td


@njit
def walk_suffix(entries,children,owners,info,chance,payoff,seq,policy,rival,hero):
    rows=[];cols=[];coeff=[];dependencies=[]
    visited=0
    stack=[(np.int64(-1),np.int64(0),np.int64(0),1.)]
    stack.pop()
    for k in range(len(entries)-1,-1,-1):
        h,col,row=entries[k]
        stack.append((h,col,row,1.))
    while stack:
        h,col,row,factor=stack.pop()
        visited+=1
        actor=owners[h]
        if actor==-1:
            i,a=seq[1-hero,h]
            rows.append(rival[i]+a if i>=0 and rival[i]>=0 else row)
            cols.append(col)
            coeff.append((2*hero-1)*chance[h]*payoff[h]*factor)
            continue
        i=info[h]
        if actor==hero:
            # Paths with zero current reach can become relevant later.
            dependencies.append(i)
        for a in range(children.shape[1]-1,-1,-1):
            c=children[h,a]
            if c>=0:
                weight=policy[i,a] if actor==hero else 1.
                stack.append((c,col,row,factor*weight))
    return rows,cols,coeff,dependencies,visited


class ExplicitAdapter:
    """Compatibility bridge to PR #29, outside the cache interface."""

    def __init__(self, public):
        self.public=public

    def frontier(self,roots,nodes,kinds,source,destination,offsets,rival,hero):
        a=self.public
        return route(roots,nodes,kinds,a.children,a.info,a.chance,a.payoff,
                     a.seq,source,destination,offsets,rival,hero)

    def terminals(self,roots,policy,rival,hero):
        a=self.public
        return walk_suffix(roots,a.children,a.owners,a.info,a.chance,a.payoff,
                           a.seq,policy,rival,hero)

    def public_key(self, history):
        return int(self.public.observed[history])


def coefficients(rows,cols,data,width):
    keys=np.asarray(rows,dtype=np.int64)*width+np.asarray(cols,dtype=np.int64)
    values=np.asarray(data,dtype=np.float64)
    if not len(keys):
        return keys,values
    order=np.argsort(keys,kind='stable')
    unique,start=np.unique(keys[order],return_index=True)
    total=np.add.reduceat(values[order],start)
    keep=total!=0.
    return unique[keep],total[keep]


@njit
def merge(a,av,b,bv):
    keys=np.empty(len(a)+len(b),dtype=np.int64)
    values=np.empty(len(keys))
    i,j,k=0,0,0
    while i<len(a) or j<len(b):
        if j==len(b) or (i<len(a) and a[i]<b[j]):
            key,value=a[i],av[i]
            i+=1
        elif i==len(a) or b[j]<a[i]:
            key,value=b[j],bv[j]
            j+=1
        else:
            key,value=a[i],av[i]+bv[j]
            i+=1
            j+=1
        if value!=0.:
            keys[k],values[k]=key,value
            k+=1
    return keys[:k].copy(),values[:k].copy()


def emit(shape,terms):
    keys,values=terms
    row,column=np.divmod(keys,shape[1])
    pointers=np.r_[0,np.cumsum(np.bincount(row,minlength=shape[0]))]
    return csr_matrix((values,column,pointers),shape=shape)


@dataclass
class Block:
    entries: np.ndarray
    depends: np.ndarray


class BlockBook:
    def __init__(self,adapter: SuccessorAdapter,forest,layout,shape,starts_hero,starts_opp,
                 offsets,rival,fixed,policy,hero,storage):
        self.adapter=adapter
        self.storage=storage
        self.shape=shape
        self.fixed=fixed
        self.snapshot=policy[fixed].copy()
        self.version=digest(self.snapshot)
        self.rival=rival
        self.seat=hero
        self.by_row=defaultdict(set)
        front,rows,cols,data=adapter.frontier(forest.roots,layout[1],layout[2],starts_hero,
                                             starts_opp,offsets,rival,hero)
        group=defaultdict(list)
        for h,x,y in front:
            group[adapter.public_key(h)].append((h,x,y))
        matrices=[self.pack(rows,cols,data)]
        self.blocks=[]
        self.last=dict(blocks_rebuilt=0,blocks_reused=0,history_visits=len(layout[1]),
                       updated_nodes=0)
        for key in sorted(group):
            entries=np.array(group[key],dtype=np.int64)
            rows,cols,data,depend,visited=adapter.terminals(entries,policy,rival,hero)
            depends=np.unique(np.array(depend,dtype=np.int64))
            if not np.all(np.isin(depends,fixed)):
                raise ValueError('suffix block contains an editable decision')
            for i in depends:
                self.by_row[i].add(len(self.blocks))
            self.blocks.append(Block(entries,depends))
            matrices.append(self.pack(rows,cols,data))
            self.last['history_visits']+=visited
            self.last['blocks_rebuilt']+=1
        self.start=1 << (len(matrices)-1).bit_length()
        self.sums=[None]*(2*self.start)
        for i,matrix in enumerate(matrices):
            self.sums[self.start+i]=matrix
        for parent in range(self.start-1,0,-1):
            self.combine(parent)
        self.payoff=self.finish()

    def pack(self,rows,cols,data):
        if self.storage=='compact':
            return coefficients(rows,cols,data,self.shape[1])
        a=coo_matrix((data,(rows,cols)),shape=self.shape).tocsr()
        a.eliminate_zeros()
        return a

    def finish(self):
        return emit(self.shape,self.sums[1]) if self.storage=='compact' else self.sums[1]

    def combine(self,index):
        a,b=self.sums[2*index],self.sums[2*index+1]
        if a is None:
            self.sums[index]=b
        elif b is None:
            self.sums[index]=a
        elif self.storage=='compact':
            self.sums[index]=merge(*a,*b)
        else:
            self.sums[index]=a+b

    def update(self,policy):
        changed=self.fixed[np.any(policy[self.fixed]!=self.snapshot,axis=1)]
        affected=set()
        for row in changed:
            affected.update(self.by_row[row])
        self.last=dict(blocks_rebuilt=len(affected),blocks_reused=len(self.blocks)-len(affected),
                       history_visits=0,updated_nodes=0)
        parents=set()
        for i in sorted(affected):
            row,col,data,_,visited=self.adapter.terminals(self.blocks[i].entries,policy,
                                                         self.rival,self.seat)
            matrix=self.start+1+i
            self.sums[matrix]=self.pack(row,col,data)
            self.last['history_visits']+=visited
            while matrix>1:
                matrix//=2
                parents.add(matrix)
        for p in sorted(parents,reverse=True):
            self.combine(p)
        self.last['updated_nodes']=len(parents)
        if affected:
            self.payoff=self.finish()
        self.snapshot=policy[self.fixed].copy()
        self.version=digest(self.snapshot)
        return self.payoff

    @property
    def nbytes(self):
        maps={id(a):a for a in self.sums if a is not None}
        if self.storage=='compact':
            sparse=sum(k.nbytes+v.nbytes for k,v in maps.values())
            sparse+=sum(x.nbytes for x in (self.payoff.indices,self.payoff.indptr,self.payoff.data))
        else:
            sparse=sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in maps.values())
        return (sparse+self.snapshot.nbytes
                +sum(s.entries.nbytes+s.depends.nbytes for s in self.blocks))



class ResponseBooks:
    def __init__(self,public,capacity=None,adapter=None,storage='compact'):
        if capacity is not None and capacity<1:
            raise ValueError('cache capacity must be positive')
        self.public=public
        self.adapter=ExplicitAdapter(public) if adapter is None else adapter
        self.capacity=capacity
        if storage not in ('compact','csr'):
            raise ValueError('unknown block storage')
        self.storage=storage
        self.cached=OrderedDict()
        self.work=dict(hits=0,misses=0,evictions=0,blocks_rebuilt=0,blocks_reused=0,
                       history_visits=0,updated_nodes=0,assembly_seconds=0.)

    def acquire(self,forest,layout,depth,policy,hero):
        key=forest.observation,depth,hero
        started=perf_counter()
        if key in self.cached:
            model,book=self.cached[key]
            self.cached.move_to_end(key)
            if digest(policy[model.fixed_infos])==model.version:
                self.work['hits']+=1
                self.work['blocks_reused']+=len(book.blocks)
                self.work['assembly_seconds']+=perf_counter()-started
                return model,True,False
            model=replace(model,payoff=book.update(policy),version=book.version)
            changed=True
        else:
            self.work['misses']+=1
            if self.capacity is not None and len(self.cached)>=self.capacity:
                self.cached.popitem(last=False)
                self.work['evictions']+=1
            captured=[]

            def assemble(shape,hs,os,h,o,fixed):
                built=BlockBook(self.adapter,forest,layout,shape,hs,os,h,o,fixed,policy,hero,self.storage)
                captured.append(built)
                return built.payoff

            model=local_map(self.public,forest,layout[3],policy,hero,assemble=assemble)
            book=captured[0]
            changed=False
        self.cached[key]=model,book
        for kind,n in book.last.items():
            self.work[kind]+=n
        self.work['assembly_seconds']+=perf_counter()-started
        return model,False,changed

    @property
    def nbytes(self):
        return sum(book.nbytes+sum(a.nbytes for a in model.__dict__.values()
                                  if isinstance(a,np.ndarray))
                   for model,book in self.cached.values())
