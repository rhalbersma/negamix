# SPDX-License-Identifier: BSL-1.0
"""Exact best-response occupation and ordered LD6 deployment substitutions."""
from collections import defaultdict

import numpy as np

from generic_neural_tree import best_responses, evaluate, forward


def response(profile, tree, seat):
    _,owners,info,chance,payoff,seq,_,parent,counts,seats,width=tree
    terminal=owners==-1
    reach=forward(profile,tree)
    weights=np.zeros((len(counts),width))
    rows,actions=seq[seat,terminal].T
    valid=rows>=0
    val=(1-2*seat)*chance[terminal]*reach[terminal,1-seat]*payoff[terminal]
    np.add.at(weights,(rows[valid],actions[valid]),val[valid])
    strategy=profile.copy()
    for i in np.flatnonzero(seats==seat)[::-1]:
        a=int(np.argmax(weights[i,:counts[i]]))
        strategy[i]=0.
        strategy[i,a]=1.
        j,parent_action=parent[i]
        if j>=0:
            weights[j,parent_action]+=weights[i,a]
    return strategy,weights


def opening_chart(game):
    _,owners,_,_,_,seq,_,parent,counts,_,_=game.tree
    terminal=np.flatnonzero(owners==-1)
    first=np.full((len(counts),2),-1)
    for i,(p,a) in enumerate(parent):
        if p>=0:
            first[i]=[p,a] if parent[p,0]<0 else first[p]
    row,action=seq[0,terminal].T
    initial=np.full(len(row),-1)
    opening=initial.copy()
    valid=row>=0
    root=valid & (first[row,0]<0)
    initial[root]=row[root]; opening[root]=action[root]
    rest=valid & ~root
    initial[rest],opening[rest]=first[row[rest]].T
    typ=np.full(len(row),-1)
    typ[valid]=game.row_rank[initial[valid]]
    last0,last1=seq[:,terminal,0]
    o0=np.where(last0>=0,game.row_obs[last0],-1)
    o1=np.where(last1>=0,game.row_obs[last1],-1)
    d0=np.where(o0>=0,game.depth[o0],-1)
    d1=np.where(o1>=0,game.depth[o1],-1)
    return terminal,opening,typ,np.where(d0>=d1,o0,o1)


def decompose(game,profile,chart):
    _,owners,info,chance,payoff,_,_,_,counts,seats,_=game.tree
    terminal,opening,typ,obs=chart
    reach=forward(profile,game.tree)
    profile_value=float(np.sum(chance[terminal]*payoff[terminal]*np.prod(reach[terminal],axis=1)))
    br=best_responses(profile,game.tree)
    play=np.flatnonzero(owners>=0)
    output=[]
    details=[]
    for seat in (0,1):
        p,q=response(profile,game.tree,seat)
        reach_br=forward(p,game.tree)
        br_terminal=chance[terminal]*np.prod(reach_br[terminal],axis=1)
        p_terminal=chance[terminal]*np.prod(reach[terminal],axis=1)
        delta=(1-2*seat)*(br_terminal-p_terminal)*payoff[terminal]
        assert abs(delta.sum()-(br[seat]-(1-2*seat)*profile_value))<1e-12
        values=defaultdict(lambda:[0.,0.])
        for a,t,o,gain,m in zip(opening,typ,obs,delta,br_terminal,strict=True):
            d=values[(int(a),int(t),int(o))]
            d[0]+=float(gain); d[1]+=float(m)
        report=[dict(opening=a,opening_type=t,continuation=o,deviation_gain=g,br_terminal_mass=m)
                for (a,t,o),(g,m) in sorted(values.items()) if g!=0 or m!=0]
        cf=np.zeros(len(counts))
        occupied=np.zeros_like(cf)
        defender=play[owners[play]==1-seat]
        np.add.at(cf,info[defender],chance[defender]*reach_br[defender,seat])
        np.add.at(occupied,info[defender],chance[defender]*np.prod(reach_br[defender],axis=1))
        ownq,_=evaluate(p,reach_br,game.tree,1-seat)
        margins=[]
        for i in np.flatnonzero((seats==seat) & (game.depth[game.row_obs]==0)):
            values_i=q[i,:counts[i]]
            preferred=int(np.argmax(values_i))
            margins.append(dict(row=int(i),private_type=int(game.row_rank[i]),best_action=preferred,
                                cf_values=values_i.tolist(),margin=float(np.sort(values_i)[-1]-np.sort(values_i)[-2])))
        output.append(dict(seat=seat,best_response=float(br[seat]),
                           gain=float(br[seat]-(1-2*seat)*profile_value),opening_margins=margins,routes=report))
        details.append((cf,occupied,ownq))
    return dict(nc=float(br.sum()/2),profile_value=profile_value,seats=output),details


def attribute(run,b,profiles):
    game=run.game
    chart=opening_chart(game)
    reports={}; detail=None
    for name,p in profiles.items():
        reports[name],d=decompose(game,p,chart)
        assert abs(reports[name]['nc']-run.backend.exploit(p))<1e-12
        if name=='full':
            detail=d
    fail=profiles['full']; ref=profiles['B_network']
    counts=game.game.counts
    seats=game.seat[game.row_obs]
    exact=lambda p: float(run.backend.exploit(p))
    base=reports['full']['nc']
    tv=.5*np.abs(fail-ref).sum(1)
    candidate=[]
    for br_seat,(cf,occ,q) in enumerate(detail):
        own=np.flatnonzero(seats==1-br_seat)
        for i in own:
            a=q[i,:counts[i]]
            candidate.append(dict(row=int(i),obs=int(game.row_obs[i]),private_type=int(game.row_rank[i]),
                                  seat=int(seats[i]),br_reach=float(occ[i]),counterfactual_mass=float(cf[i]),
                                  cf_span=float(np.ptp(a)),conditional_span=float(np.ptp(a)/cf[i]) if cf[i]>0 else None,
                                  tv=float(tv[i]),proxy=float(tv[i]*np.ptp(a))))
    ordered=sorted(candidate,key=lambda row:(-row['proxy'],row['row']))
    group=np.bincount([r['obs'] for r in candidate],weights=[r['proxy'] for r in candidate])
    observations=list(np.argsort(-group,kind='stable')[:12])+[2]
    region=[]
    repaired=fail.copy()
    previous=base
    for obs in dict.fromkeys(observations):
        mask=game.row_obs==obs
        single=fail.copy(); single[mask]=ref[mask]
        alone=exact(single)
        repaired[mask]=ref[mask]
        score=exact(repaired)
        region.append(dict(obs=int(obs),rows=int(mask.sum()),single_gain=base-alone,
                           marginal_gain=previous-score,cumulative_gain=base-score,nc=score))
        previous=score
    typed=[]
    for row in ordered[:16]:
        one=fail.copy(); one[row['row']]=ref[row['row']]
        typed.append(dict(row,gain=base-exact(one)))
    return dict(profiles=reports,typed_grafts=typed,region_order='decreasing sum of candidate BR CF span times TV, then obs 2',
                ordered_region_grafts=region)
