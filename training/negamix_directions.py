"""Coordinated realization directions. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from negamix_boundary import realization, recover, response, vector_support
from negamix_commitment import ROUNDING, ray, supports_at


@dataclass
class Work:
    responses: int = 0
    contractions: int = 0
    directions: int = 0
    columns: int = 0
    lp_calls: int = 0
    projections: int = 0
    solver_statuses: list = field(default_factory=list)
    seconds: float = 0.


def evaluate(public, model, z, work):
    work.responses += 1
    work.contractions += 1
    return response(public, model, z)


def linear_vertex(public, model, gradient, template):
    values = np.asarray(gradient).copy()
    endpoint = template.copy()
    for i, parent in zip(model.hero_infos[::-1], model.hero_flow[::-1]):
        start = model.hero_offsets[i]
        action = int(np.argmin(values[start:start+public.counts[i]]))
        endpoint[i] = 0.
        endpoint[i,action] = 1.
        values[parent] += values[start+action]
    return endpoint


def basis(public, model, incumbent, candidate, boundary, x, supporting, work, limit):
    cols = []

    def add(p):
        d = realization(public,model,p,boundary.reach)-x
        norm = np.max(np.abs(d))
        if norm > ROUNDING:
            cols.append(d/norm)

    add(candidate)
    for i in model.hero_infos:
        n = public.counts[i]
        largest = int(np.argmax(incumbent[i,:n]))
        for a in range(n):
            if a != largest:
                endpoint = incumbent.copy()
                endpoint[i] = 0.
                endpoint[i,a] = 1.
                add(endpoint)
    gradient = np.asarray(supporting.sum(axis=0)).ravel()
    add(linear_vertex(public,model,gradient,incumbent))
    work.directions=len(cols)
    if not cols:
        return np.zeros((len(x),0))
    generators=np.column_stack(cols)
    effects=np.asarray(model.payoff@generators)
    work.contractions+=1
    order=np.argsort(-np.max(np.abs(effects),axis=0),kind='stable')
    axes,selected=[],[]
    for k in order:
        column=generators[:,k].copy()
        for v in axes:
            column-=v*np.dot(v,column)
        norm=np.linalg.norm(column)
        if norm>1e-9:
            selected.append(k)
            axes.append(column/norm)
            if len(axes)==limit:
                break
    work.columns=len(selected)
    return generators[:,selected]


def certified(public,model,incumbent,boundary,z,old,work):
    if np.min(z)<-1e-10:
        return incumbent,old
    p=recover(incumbent,model.hero_infos,model.hero_offsets,public.counts,np.maximum(0.,z))
    values=evaluate(public,model,realization(public,model,p,boundary.reach),work)[0]
    if np.all(values<=boundary.caps+ROUNDING) and values.sum()<old.sum()-ROUNDING:
        return p,values
    result,values,stats=ray(public,model,incumbent,p,boundary,old)
    work.responses+=stats['exact']
    work.contractions+=stats['exact_contractions']
    return result,values


def projected(public,model,incumbent,boundary,x,d,g,old,work):
    coeff=np.asarray(g@d)
    gradient=coeff.sum(axis=0)
    norm=np.linalg.norm(gradient)
    if not norm:
        return incumbent,old
    a=np.concatenate((-d[x<=ROUNDING],coeff[old+ROUNDING>=boundary.caps]),axis=0)
    a=a[np.linalg.norm(a,axis=1)>1e-14]
    if len(a):
        a=a/np.linalg.norm(a,axis=1)[:,None]
    direction=-gradient/norm
    correction=np.zeros_like(a)
    for _ in range(24):
        before=direction.copy()
        for j,row in enumerate(a):
            adjusted=direction+correction[j]
            violation=max(0.,float(row@adjusted))
            direction=adjusted-violation*row
            correction[j]=adjusted-direction
            work.projections+=1
        if np.max(np.abs(direction-before))<1e-11:
            break
    delta=d@direction
    limiting=delta < -ROUNDING
    step=min(1.,float(np.min(-x[limiting]/delta[limiting]))) if np.any(limiting) else 1.
    if step<=ROUNDING:
        return incumbent,old
    return certified(public,model,incumbent,boundary,x+step*delta,old,work)


def restricted(public,model,incumbent,boundary,x,d,g,old,work,rounds,stabilized):
    k,n=d.shape[1],len(old)
    changed=np.any(d!=0.,axis=1)
    a,b=[np.column_stack((-d[changed],np.zeros((sum(changed),n))))],[x[changed]]
    best,quality=incumbent,old
    cap=boundary.caps-old
    objective=np.r_[np.zeros(k),np.ones(n)]
    seen=set()
    for _ in range(rounds):
        lhs=np.asarray(g@d)
        rhs=old-g@x
        if stabilized:
            # At exact arithmetic every support is below the incumbent.
            # Remove harmless negative roundoff in this relaxed master only.
            rhs=np.maximum(rhs,0.)
        key=lhs.tobytes(),rhs.tobytes()
        if key in seen:
            break
        seen.add(key)
        a.append(np.column_stack((lhs,-np.eye(n))))
        b.append(rhs)
        work.lp_calls+=1
        result=linprog(objective,A_ub=np.vstack(a),b_ub=np.concatenate(b),
                       bounds=[(-4.,4.) if stabilized else (None,None)]*k
                       +[(None,float(c)) for c in cap],method='highs',
                       options={'primal_feasibility_tolerance':1e-10,
                                'dual_feasibility_tolerance':1e-10})
        work.solver_statuses.append(int(result.status))
        if not result.success:
            break
        z=x+d@result.x[:k]
        values,_,act=evaluate(public,model,z,work)
        chosen,checked=certified(public,model,incumbent,boundary,z,old,work)
        if checked.sum()<quality.sum():
            best,quality=chosen,checked
        if np.all(values<=boundary.caps+ROUNDING) and np.all(values-old<=result.x[k:]+1e-11):
            break
        g=supports_at(public,model,act)
    return best,quality


def coordinated(public,model,incumbent,candidate,boundary,method='restricted',
                limit=4,rounds=4,stabilized=True):
    started=perf_counter()
    if method not in ('projected','restricted') or min(limit,rounds)<1:
        raise ValueError('invalid coordinated method or budget')
    work=Work()
    x=realization(public,model,incumbent,boundary.reach)
    old,_,actions=evaluate(public,model,x,work)
    if np.any(old>boundary.caps+ROUNDING):
        raise ValueError('infeasible incumbent')
    g=supports_at(public,model,actions)
    d=basis(public,model,incumbent,candidate,boundary,x,g,work,limit)
    p,values=incumbent,old
    if d.shape[1] and method=='projected':
        p,values=projected(public,model,incumbent,boundary,x,d,g,old,work)
    elif d.shape[1]:
        p,values=restricted(public,model,incumbent,boundary,x,d,g,old,work,rounds,stabilized)
    work.seconds=perf_counter()-started
    return p,values,work


def blocked_ray(public,model,incumbent,candidate,boundary):
    x=realization(public,model,incumbent,boundary.reach)
    delta=realization(public,model,candidate,boundary.reach)-x
    if not np.any(delta):
        return False
    old,slope,_=response(public,model,x,direction=delta)
    return bool(np.any((old+ROUNDING>=boundary.caps)&(slope>ROUNDING)))
