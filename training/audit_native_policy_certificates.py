# SPDX-License-Identifier: BSL-1.0
"""Reference span-coupling bound and fixed-prefix typed continuation caps."""
from time import perf_counter_ns

import numpy as np

from generic_neural_tree import forward


def span_certificate(tree,base,candidate,base_best):
    """C5 S_str for each changed seat with a conservative terminal span.

    The same reference reach is shared between the two opposing best-response
    reductions. Each bonus is attached to the rival sequence that reaches it.
    The half-sum matches the benchmark's normalized NashConv.
    """
    t=perf_counter_ns()
    _, owners, info, chance, payoff, seq, _,parent,counts,seats,width=tree
    terminal=owners==-1
    reach=forward(base,tree)
    span=float(payoff[terminal].max()-payoff[terminal].min())
    tv=.5*np.abs(base-candidate).sum(1)
    br=[]
    bonus_histories=0
    for rival in (0,1):
        changed=bool(np.any(tv[seats==1-rival]))
        if not changed:
            br.append(float(base_best[rival]))
            continue
        own=1-rival
        bonus=(owners==own)
        bonus_histories+=int(bonus.sum())
        weights=np.zeros((len(counts),width))
        def add(source,values):
            ids,actions=seq[rival,source].T
            valid=ids>=0
            np.add.at(weights,(ids[valid],actions[valid]),values[valid])
            return float(values[~valid].sum())
        value=add(terminal,(1-2*rival)*chance[terminal]*reach[terminal,own]*payoff[terminal])
        value+=add(bonus,chance[bonus]*reach[bonus,own]*span*tv[info[bonus]])
        for i in np.flatnonzero(seats==rival)[::-1]:
            v=float(weights[i,:counts[i]].max())
            j,a=parent[i]
            if j<0:
                value+=v
            else:
                weights[j,a]+=v
        br.append(value)
    return dict(bound=float((sum(br)-sum(base_best))/2),wall_ns=perf_counter_ns()-t,
                forward_histories=len(owners),terminal_inputs=int(terminal.sum()),
                bonus_histories=bonus_histories,terminal_span=span)


def fixed_prefix_caps(resolver,base,candidate,prefix,after,tolerance):
    """A sufficient per-type cap for fixed-prefix, disjoint continuation replacement."""
    if np.any(base[prefix]!=candidate[prefix]):
        return dict(applicable=False,accepted=False,reason='entry prefix changed')
    t=perf_counter_ns()
    maximum=0.
    work=0
    checked=[]
    for o,rows in resolver.rows.items():
        if np.array_equal(base[rows],candidate[rows]):
            continue
        obs=after['states'][str(o)]
        before=resolver.local.check(o,obs['entry0'],obs['entry1'],np.ascontiguousarray(base[rows]))
        work+=int(before['histories'])
        raw={}
        for seat in (0,1):
            mass=np.asarray(before[f'mass{seat}'])
            assert np.array_equal(mass,np.asarray(obs['check'][f'mass{seat}']))
            # Zero mass contributes no rival best-response value at this fixed entry.
            support=mass>0
            diff=np.zeros_like(mass)
            diff[support]=(np.asarray(obs['check'][f'best{seat}'])[support]-np.asarray(before[f'best{seat}'])[support])*mass[support]
            maximum=max(maximum,float(diff.max(initial=0.)))
            raw[str(seat)]=diff.tolist()
        checked.append(dict(obs=o,typed_cf_best_response_deltas=raw))
    return dict(applicable=True,accepted=maximum<=tolerance,maximum_increase=maximum,
                extra_histories=work,wall_ns=perf_counter_ns()-t,checks=checked)


def performance_difference_small(tree,base,candidate,base_best,max_pure_plans=4096):
    """Enumerated C5 S_pd witness. Refuse when either rival plan space exceeds the cap."""
    from itertools import product

    t=perf_counter_ns()
    children,owners,info,chance,payoff,_,_,_,counts,seats,_=tree
    terminal=owners==-1
    span=float(payoff[terminal].max()-payoff[terminal].min())
    delta=candidate-base
    tv=.5*np.abs(delta).sum(1)
    bits=tuple(np.flatnonzero(seats==rival) for rival in (0,1))
    plans=tuple(int(np.prod(counts[rows],dtype=np.int64)) for rows in bits)
    if max(plans)>max_pure_plans:
        return dict(applicable=False,plan_counts=plans,reason='pure-plan enumeration cap')
    upper=[]
    evaluations=0; node_visits=0
    base_reach=forward(base,tree)
    for rival,rows in enumerate(bits):
        own=1-rival
        changed=(owners==own)
        if not np.any(tv[seats==own]):
            upper.append(float(base_best[rival]))
            continue
        decoupling=np.zeros(len(owners))
        for h,owner in enumerate(owners):
            length=0 if owner==-1 else int(np.count_nonzero(children[h]>=0))
            increment=base_reach[h,own]*tv[info[h]] if owner==own else 0.
            decoupling[children[h,:length]]=decoupling[h]+increment
        highest=-np.inf
        for actions in product(*(range(int(counts[i])) for i in rows)):
            reply=base.copy()
            reply[rows]=0.
            reply[rows,np.asarray(actions)]=1.
            reach=forward(reply,tree)
            values=np.zeros(len(owners))
            values[terminal]=(1-2*rival)*payoff[terminal]
            first=0.
            second=0.
            for h in range(len(owners)-1,-1,-1):
                owner=owners[h]
                if owner==-1:
                    continue
                actions_count=int(np.count_nonzero(children[h]>=0))
                idx=children[h,:actions_count]
                if owner<0:
                    values[h]=(chance[idx]/chance[h])@values[idx]
                else:
                    i=info[h]
                    values[h]=reply[i,:actions_count]@values[idx]
                    if changed[h]:
                        scale=chance[h]*reach[h,rival]
                        first+=scale*base_reach[h,own]*(delta[i,:actions_count]@values[idx])
                        second+=scale*span*tv[i]*decoupling[h]
            highest=max(highest,float(values[0]+first+second))
            evaluations+=1
            node_visits+=2*len(owners)
        upper.append(highest)
    return dict(applicable=True,bound=float((sum(upper)-sum(base_best))/2),wall_ns=perf_counter_ns()-t,
                plan_counts=plans,pure_plans_evaluated=evaluations,
                forward_and_backward_visits=node_visits)
