"""Cardinality and affine-realization repair oracles. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from generic_neural_tree import best_responses, forward, realization
from pinned_root_oracle import PinnedOracle


MICRO=1e6


@dataclass
class Result:
    rows: tuple
    behavior: np.ndarray
    loss: float


class RepairOracle:
    def __init__(self,game,profile,seat):
        own=np.flatnonzero(game.game.seats==seat)
        self.o=PinnedOracle(game.game,observation=int(game.row_obs[own[0]]),seat=seat)
        self.game,self.profile,self.seat=game,profile,seat
        self.own=own
        self.eq=self.o.equilibrium.value
        self.initial=self.loss(profile)
        self.calls=0
        self.solve_seconds=0.
        self.verify_seconds=0.
        self.cache={}
        self.base=self.plan(profile)

    def loss(self,profile):
        return max(0.,float(self.eq+best_responses(profile,self.game.tree)[1-self.seat]))

    def plan(self,profile):
        reach=forward(profile,self.game.tree)
        weighted=realization(profile,reach,self.game.tree)
        x=np.ones(len(self.o.index[self.seat]))
        for i in self.own:
            for a in range(self.game.game.counts[i]):
                x[self.o.index[self.seat][i,a]]=weighted[i,a]
        return x

    def fixed(self,rows):
        key=tuple(sorted(map(int,rows)))
        if not key:
            return Result(key,self.profile,self.initial)
        if key in self.cache:
            loss,changes=self.cache[key]
            p=self.profile.copy()
            p[list(key)]=changes
            return Result(key,p,loss)
        t=perf_counter()
        o=self.o
        o.rows=np.setdiff1d(self.own,key,assume_unique=True)
        proof=o.solve(self.profile)
        raw=o.behavior(proof.realization,self.profile)
        p=self.profile.copy()
        p[list(key)]=raw[list(key)]
        self.solve_seconds+=perf_counter()-t
        self.calls+=1
        t=perf_counter()
        loss=self.loss(p)
        self.verify_seconds+=perf_counter()-t
        if abs(loss-max(0.,self.eq-proof.value))>5e-8:
            raise RuntimeError(f'fixed-row LP and independent BR disagree: {loss} {self.eq-proof.value}')
        self.cache[key]=(loss,p[list(key)].copy())
        return Result(key,p,loss)

    def mixed_integer(self,k,seconds,target=None):
        """Global best loss or minimum number of edited rows at target loss."""
        o=self.o
        n=len(o.objective)
        nx=len(self.base)
        m=len(self.own)
        scale=MICRO
        total=n+m+1
        # The last variable is loss in micro units, to avoid relative gaps
        # being measured against the nonzero game value.
        base_eq=hstack((o.equations,csr_matrix((o.equations.shape[0],m+1))),format='csr')
        zero=hstack((o.constraints,csr_matrix((o.constraints.shape[0],m+1))),format='csr')
        loss_def=csr_matrix(np.r_[o.objective*scale,np.zeros(m),-1.][None,:])
        equal=vstack((base_eq,loss_def),format='csr')
        rhs=np.r_[o.rhs[self.seat],-self.eq*scale]
        rows=[]
        cols=[]
        vals=[]
        row=0
        for j,i in enumerate(self.own):
            by=o.index[self.seat]
            parent=by[tuple(self.game.tree[7][i])]
            for a in range(self.game.game.counts[i]):
                index=by[i,a]
                q=self.profile[i,a]
                rows.extend([row]*3+[row+1]*3)
                cols.extend([index,parent,n+j]*2)
                vals.extend([1.,-q,-(1-q),-1.,q,-q])
                row+=2
        gates=coo_matrix((vals,(rows,cols)),shape=(row,total)).tocsr()
        budget=csr_matrix(np.r_[np.zeros(n),np.ones(m),0.][None,:])
        upper=vstack((zero,gates,budget),format='csr')
        count_upper=np.r_[np.zeros(zero.shape[0]+row),k]
        bounds=Bounds(np.r_[np.zeros(nx),np.full(n-nx,-np.inf),np.zeros(m),0.],
                      np.r_[np.ones(nx),np.full(n-nx,np.inf),np.ones(m),
                            np.inf if target is None else target*scale])
        cost=np.r_[np.zeros(n),np.zeros(m) if target is None else np.ones(m),
                   1. if target is None else 0.]
        flags=np.r_[np.zeros(n),np.ones(m),0.]
        t=perf_counter()
        result=milp(cost,integrality=flags,bounds=bounds,
                    constraints=[LinearConstraint(equal,rhs,rhs),
                                 LinearConstraint(upper,-np.inf,count_upper)],
                    options={'time_limit':seconds,'mip_rel_gap':0.,
                             'mip_feasibility_tolerance':1e-9})
        elapsed=perf_counter()-t
        selected=None
        checked=None
        if result.x is not None:
            selected=self.own[result.x[n:n+m]>.5].tolist()
            if len(selected)<=k:
                checked=self.fixed(selected)
        lower=getattr(result,'mip_dual_bound',None)
        gap=getattr(result,'mip_gap',None)
        return checked,dict(status=int(result.status),message=result.message,seconds=elapsed,
            objective='loss_micro' if target is None else 'edition_count',
            bound=float(lower) if lower is not None and np.isfinite(lower) else None,
            gap=float(gap) if gap is not None and np.isfinite(gap) else None,
            solver_incumbent=float(result.fun) if result.fun is not None else None,
            selected=selected,verified_loss=checked.loss if checked is not None else None,
            nodes=getattr(result,'mip_node_count',None),budget=k,target=target)

    def affine(self,directions):
        t=perf_counter()
        o=self.o
        u=np.asarray(directions)
        d,n=u.shape
        foe=o.flow[1-self.seat]
        a=o.payoff
        constraints=np.block([[-a.T@u.T,foe.T.toarray()],[-u.T,np.zeros((n,foe.shape[0]))]])
        rhs=np.r_[a.T@self.base,self.base]
        result=linprog(np.r_[np.zeros(d),-o.rhs[1-self.seat]],A_ub=constraints,b_ub=rhs,
                       bounds=(None,None),options=o.options,method='highs')
        self.calls+=1
        self.solve_seconds+=perf_counter()-t
        if not result.success:
            raise RuntimeError(f'affine repair: {result.message}')
        t=perf_counter()
        x=self.base+u.T@result.x[:d]
        if np.min(x)<-1e-8 or np.max(np.abs(o.flow[self.seat]@x-o.rhs[self.seat]))>1e-8:
            raise RuntimeError('invalid affine repair realization')
        # Near-zero rows retain their baseline behavior, avoiding division
        # by a small, possibly signed LP roundoff remainder.
        x[np.abs(x)<2e-12]=0.
        p=o.behavior(x,self.profile)
        v=self.loss(p)
        self.verify_seconds+=perf_counter()-t
        if abs(v-max(0.,self.eq+result.fun))>5e-8:
            raise RuntimeError('affine result failed independent BR')
        return Result((),p,v)

    def metrics(self,result):
        p=result.behavior
        tv=.5*np.abs(p-self.profile).sum(1)
        ids=np.flatnonzero(tv>1e-8)
        return dict(loss=result.loss, rows=list(result.rows), changed=len(ids),
            changed_rows=ids.tolist(), observations=len(np.unique(self.game.row_obs[ids])),
            types=len(np.unique(self.game.row_rank[ids])),
            total_row_tv=float(tv.sum()), max_row_tv=float(tv.max()),
            realization_l1=float(np.abs(self.plan(p)-self.base).sum()),
            removed_fraction=1-result.loss/self.initial if self.initial>1e-15 else None)
