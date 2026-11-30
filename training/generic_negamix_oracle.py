"""Independent root-restricted minimax controls. SPDX-License-Identifier: BSL-1.0."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def restricted_lp(game, model):
    started=perf_counter()
    parent,counts,seats,width=game.data[-4:]
    foe=np.flatnonzero(seats!=model.hero)
    nz=model.payoff.shape[1]
    variable={i:nz+j for j,i in enumerate(foe)}
    size=nz+len(foe)
    eq=lil_matrix((1+len(model.rows),size))
    eq[0,0]=1.
    rhs=np.zeros(eq.shape[0])
    rhs[0]=1.
    bounds=[(0.,0.)]*nz+[(None,None)]*len(foe)
    bounds[0]=(1.,1.)
    for j,i in enumerate(model.rows,1):
        offset=model.offsets[i]
        for a in range(counts[i]):
            bounds[offset+a]=(0.,None)
            eq[j,offset+a]=1.
        p,k=parent[i]
        eq[j,0 if p<0 else model.offsets[p]+k]=-1.
    opponent_children={}
    for i in foe:
        p,k=parent[i]
        opponent_children.setdefault((p,k),[]).append(i)
    inequalities=lil_matrix((sum(counts[foe]),size))
    objective=np.zeros(size)
    objective[:nz]=model.payoff[0].toarray().ravel()
    for i in opponent_children.get((-1,-1),[]):
        objective[variable[i]]=1.
    row=0
    for i in foe:
        for a in range(counts[i]):
            x=model.payoff[1+i*width+a]
            inequalities[row,x.indices]=x.data
            for j in opponent_children.get((i,a),[]):
                inequalities[row,variable[j]]=1.
            inequalities[row,variable[i]]=-1.
            row+=1
    result=linprog(objective,A_ub=inequalities.tocsr(),b_ub=np.zeros(row),
                   A_eq=eq.tocsr(),b_eq=rhs,bounds=bounds,method='highs',
                   options={'primal_feasibility_tolerance':1e-10,
                            'dual_feasibility_tolerance':1e-10})
    return (float(result.fun) if result.success else None,
            perf_counter()-started,int(result.status))
