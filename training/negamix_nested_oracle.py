"""Diagnostic local LP ceiling for the same inherited entry constraints. BSL-1.0."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def entry_lp(public, model, boundary):
    began=perf_counter()
    xsize=model.payoff.shape[1]
    entries=len(boundary.caps)
    count=len(model.opponent_infos)
    n=xsize+entries+count
    ranks=list(model.opponent_infos)
    opp_vars={i:xsize+entries+k for k,i in enumerate(ranks)}
    bounds=[(0.,0.)]*xsize+[(None,None)]*(entries+count)
    for i,x in enumerate(boundary.reach):
        bounds[i]=(x,x)
    eq=lil_matrix((len(model.hero_infos),n))
    for k,i in enumerate(model.hero_infos):
        offset=model.hero_offsets[i]
        for a in range(public.counts[i]):
            bounds[offset+a]=(0.,None)
            eq[k,offset+a]=1.
        eq[k,model.hero_flow[k]]=-1.
    dependents={}
    for i,parent in zip(ranks,model.rival_flow):
        dependents.setdefault(parent,[]).append(i)
    inequalities=lil_matrix((entries+sum(public.counts[i] for i in ranks),n))
    rhs=np.zeros(inequalities.shape[0])
    objective=np.zeros(n)
    for e in range(entries):
        x=model.payoff[e]
        inequalities[e,x.indices]=x.data
        for child in dependents.get(e,[]):
            inequalities[e,opp_vars[child]]=1.
        bounds[xsize+e]=(None,boundary.caps[e])
        inequalities[e,xsize+e]=-1.
        objective[xsize+e]=1.
    k=entries
    for i in ranks:
        offset=model.rival_offsets[i]
        for a in range(public.counts[i]):
            x=model.payoff[offset+a]
            inequalities[k,x.indices]=x.data
            for child in dependents.get(offset+a,[]):
                inequalities[k,opp_vars[child]]=1.
            inequalities[k,opp_vars[i]]=-1.
            k+=1
    result=linprog(objective,A_ub=inequalities.tocsr(),b_ub=rhs,A_eq=eq.tocsr(),
                   b_eq=np.zeros(eq.shape[0]),bounds=bounds,method='highs',
                   options={'primal_feasibility_tolerance':1e-10,
                            'dual_feasibility_tolerance':1e-10})
    return dict(value=None if not result.success else float(result.fun),
                status=int(result.status),seconds=perf_counter()-began)
