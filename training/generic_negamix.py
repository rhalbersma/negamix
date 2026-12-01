"""Balanced recursive strategic search and root certificates. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix

from generic_neural_cfr import deploy
from generic_neural_tree import policy, strategic_step


@njit
def recurse(tree, nodes, kinds, p, fixed, seat, maximizing, direction,
            roots=None, opponent_reach=None):
    """The same reverse depth-first backup for profile CFVs and negamax."""
    children, actors, info, chance, payoff, _, _, _, counts, _, width = tree
    values = np.empty(len(actors))
    reach = np.empty(len(actors))
    q = np.zeros((len(counts), width))
    # Used only for counterfactual values. Chance is absolute in the tree.
    if roots is None:
        reach[0] = 1.
    else:
        for i in range(len(roots)):
            reach[roots[i]] = opponent_reach[i]
    perspective = np.zeros(len(actors), dtype=np.int64)
    for j in range(len(nodes)):
        h, actor = nodes[j], kinds[j]
        if maximizing and actors[h] >= 0:
            perspective[h] = actors[h]
        if actor in (-1, -3):
            continue
        for a in range(children.shape[1]):
            child = children[h,a]
            if child < 0:
                break
            reach[child] = reach[h]
            if maximizing:
                perspective[child] = perspective[h]
            if actor == 1 - seat:
                reach[child] *= p[info[h],a]
    for j in range(len(nodes)-1,-1,-1):
        h, actor = nodes[j], kinds[j]
        if actor == -1:
            values[h] = payoff[h] * (1-2*perspective[h])
            continue
        if actor == -3:
            values[h] = fixed[h] * (1-2*perspective[h])
            continue
        value = 0.
        if maximizing and actor >= 0:
            best, chosen = -np.inf, 0
            for a in range(counts[info[h]]):
                # Cast each child to the acting player's perspective.
                # On a seat change this is the ordinary negamax sign reversal.
                child = children[h,a]
                candidate = values[child] if perspective[child] == actor else -values[child]
                if candidate > best:
                    best, chosen = candidate, a
            direction[info[h]] = chosen
            values[h] = best
            continue
        for a in range(children.shape[1]):
            child = children[h,a]
            if child < 0:
                break
            continuation = values[child]
            if maximizing and perspective[h] != perspective[child]:
                continuation = -continuation
            if actor == -2:
                value += chance[child]/chance[h]*continuation
            else:
                value += p[info[h],a]*continuation
                if actor == seat:
                    q[info[h],a] += (1-2*seat)*chance[h]*reach[h]*continuation
        values[h] = value
    return q, values


def structure(game):
    children, actors, infos = game.data[:3]
    strategic = np.zeros(len(actors), dtype=int)
    decision_depth = np.full((len(game.counts),2), -1, dtype=int)
    visits = np.bincount(infos[infos>=0],minlength=len(game.counts))
    for h, owner in enumerate(actors):
        if owner >= 0:
            i = infos[h]
            minimum, maximum = decision_depth[i]
            decision_depth[i,0] = strategic[h] if minimum<0 else min(minimum,strategic[h])
            decision_depth[i,1] = max(maximum,strategic[h])
        cs = children[h]
        strategic[cs[cs>=0]] = strategic[h] + (owner>=0)
    return strategic, decision_depth, np.all(visits == 1)


@dataclass
class Prefix:
    requested: int
    depth: int
    nodes: np.ndarray
    kinds: np.ndarray
    live: np.ndarray
    perfect: bool
    events: int
    cut: int


def prefix(game, depth, fast=False):
    if depth is not None and (not isinstance(depth,(int,np.integer)) or depth < 0):
        raise ValueError('depth must be a nonnegative integer or None')
    if fast:
        return Prefix(*prepare_prefix(*game.data[:3],len(game.counts),-1 if depth is None else depth))
    strategic, ranges, perfect = structure(game)
    full = int(strategic.max())
    limit = full if depth is None else min(depth,full)
    # A balanced cutoff retreats until every information set lies entirely
    # inside or outside. Chance and explicit revelations remain free.
    while True:
        split = ranges[(ranges[:,0]<limit)&(ranges[:,1]>=limit),0]
        if not len(split):
            break
        limit = int(split.min())
    children, actors, infos = game.data[:3]
    nodes, kinds = [], []
    def visit(h):
        actor = actors[h]
        kind = -3 if actor>=0 and strategic[h]==limit else actor
        nodes.append(h)
        kinds.append(kind)
        if kind != -3:
            for c in children[h]:
                if c<0:
                    break
                visit(c)
    visit(0)
    nodes, kinds = np.array(nodes), np.array(kinds)
    live = np.unique(infos[nodes[kinds>=0]])
    outcomes = np.count_nonzero(children[nodes[kinds==-2]]>=0)
    return Prefix(full if depth is None else depth, limit, nodes, kinds, live, perfect,
                  int(outcomes),int(np.sum(kinds==-3)))


@njit
def realize_rows(p, rows, offsets, parents, counts):
    result = np.zeros(len(rows)*p.shape[1]+1)
    result[0] = 1.
    for i in rows:
        j,a = parents[i]
        start = offsets[i]
        mass = result[0] if j<0 else result[offsets[j]+a]
        for k in range(counts[i]):
            result[start+k] = mass*p[i,k]
    return result


@njit
def optimize(tree, nodes, kinds, live, blueprint, fixed, budget, discounted, warm, raw):
    counts, seats, width = tree[-3:]
    p = blueprint.copy()
    regrets = np.zeros_like(p)
    average = np.zeros_like(p)
    weights = np.zeros(len(p))
    mask_seats = np.full(len(seats), -1)
    for i in live:
        mask_seats[i] = seats[i]
        if warm:
            regrets[i] = raw[i]
        else:
            p[i,:counts[i]] = 1./counts[i]
    active = np.array([np.any(mask_seats==0),np.any(mask_seats==1)])
    traversals = 0
    # Average the pre-update profile, with own reach computed by its
    # perfect-recall parent sequence. Frozen rows complete zero-own-reach.
    parents = tree[7]
    mass = np.ones(len(p))
    for step in range(1,budget+1):
        for i in live:
            j,a = parents[i]
            mass[i] = 1. if j<0 else mass[j]*p[j,a]
            weight = step**(2 if discounted else 1)*mass[i]
            weights[i] += weight
            average[i] += weight*p[i]
        positive = step**1.5/(1.+step**1.5) if discounted else 1.
        negative = step**.5/(1.+step**.5) if discounted else 1.
        for seat in range(2):
            if not active[seat]:
                continue
            q,_ = recurse(tree,nodes,kinds,p,fixed,seat,False,np.empty(0,dtype=np.int64))
            traversals += 1
            strategic_step(regrets,p,q,counts,mask_seats,seat,discounted,positive,negative)
            updated = policy(regrets,counts)
            for i in live:
                if seats[i] == seat:
                    p[i] = updated[i]
    result = blueprint.copy()
    for i in live:
        if weights[i] > 0.:
            result[i] = average[i]/weights[i]
    return p,result,traversals


def cached_profile(game, blueprint, full=None):
    if full is None:
        full = prefix(game,None)
    return recurse(game.data,full.nodes,full.kinds,blueprint,np.zeros(len(game.data[1])),
                   0,False,np.empty(0,dtype=np.int64))[1]


@dataclass
class Response:
    hero: int
    rows: np.ndarray
    offsets: np.ndarray
    payoff: object
    seconds: float
    version: str
    frozen_rows: np.ndarray


def response_map(game, layout, blueprint, hero, fast=False):
    """Eliminate explicit suffix histories into a sparse signed sequence map."""
    import hashlib

    started = perf_counter()
    children, owners, info, chance, payoff, seq, _, parent, counts, seats, width = game.data
    rows = layout.live[seats[layout.live]==hero]
    offsets = np.full(len(seats),-1,dtype=np.int64)
    offsets[rows] = 1+np.arange(len(rows))*width
    if fast:
        ixs,jxs,values=payoff_entries(children,owners,info,chance,payoff,seq,
                                     offsets,blueprint,hero,width)
    else:
        key = np.zeros(len(owners),dtype=int)
        factor = np.ones(len(owners))
        ixs, jxs, values = [], [], []
        for h,actor in enumerate(owners):
            if actor == -1:
                rank, action = seq[1-hero,h]
                ixs.append(0 if rank<0 else 1+rank*width+action)
                jxs.append(key[h])
                values.append((2*hero-1)*chance[h]*payoff[h]*factor[h])
                continue
            for a,c in enumerate(children[h]):
                if c<0:
                    break
                key[c],factor[c] = key[h],factor[h]
                if actor==hero:
                    i=info[h]
                    if offsets[i]>=0:
                        key[c] = offsets[i]+a
                    else:
                        factor[c] *= blueprint[i,a]
    matrix=coo_matrix((values,(ixs,jxs)),shape=(1+len(seats)*width,1+len(rows)*width)).tocsr()
    matrix.eliminate_zeros()
    take = np.ones(len(seats),dtype=bool)
    take[rows] = False
    frozen = np.flatnonzero(take & (seats==hero))
    version=hashlib.sha256(blueprint[frozen].tobytes()).hexdigest()
    return Response(hero,rows,offsets,matrix,perf_counter()-started,version,frozen)


@njit
def support(base, delta, fraction, parent, counts, seats, width, hero):
    v=base+fraction*delta
    d=delta.copy()
    reply=np.full(len(seats),-1,dtype=np.int64)
    for i in range(len(seats)-1,-1,-1):
        if seats[i]==hero:
            continue
        b=1+i*width
        chosen,a=0,b
        for action in range(1,counts[i]):
            k=b+action
            if v[k]>v[a] or (v[k]==v[a] and d[k]>d[a]):
                chosen,a=action,k
        reply[i]=chosen
        j,k=parent[i]
        destination=0 if j<0 else 1+j*width+k
        v[destination]+=v[a]
        d[destination]+=d[a]
    return v[0],d[0],reply


@njit
def mix_rows(p, current, other, fraction, response_rows, offsets, counts):
    out=p.copy()
    for i in response_rows:
        j=offsets[i]
        scale=0.
        for a in range(counts[i]):
            mass=(1.-fraction)*current[j+a]+fraction*other[j+a]
            out[i,a]=mass
            scale+=mass
        if scale>0.:
            out[i,:counts[i]]/=scale
        else:
            out[i]=p[i]
    return out


def evaluate_reply(game, model, p):
    parent,counts,seats,width=game.data[-4:]
    x=realize_rows(p,model.rows,model.offsets,parent,counts)
    b=model.payoff@x
    return support(b,np.zeros_like(b),0.,parent,counts,seats,width,model.hero)


def certify(game, model, blueprint, candidate, tolerance=2e-14, intersect=False):
    """Minimize the exact one-seat root security value on a realization segment."""
    import hashlib

    if (hashlib.sha256(blueprint[model.frozen_rows].tobytes()).hexdigest() != model.version
            or not np.array_equal(candidate[model.frozen_rows], blueprint[model.frozen_rows])):
        raise ValueError('expired continuation certificate')
    parent,counts,seats,width=game.data[-4:]
    if not len(model.rows):
        return blueprint, 0., 0, 0., 0.
    x=realize_rows(blueprint,model.rows,model.offsets,parent,counts)
    z=realize_rows(candidate,model.rows,model.offsets,parent,counts)
    b=model.payoff@x
    delta=model.payoff@(z-x)
    def value(t):
        return support(b,delta,t,parent,counts,seats,width,model.hero)[:2]
    base,s0=value(0.)
    full,s1=value(1.)
    calls=2
    best, fraction=base,0.
    if s0<0.:
        if full<best:
            best,fraction=full,1.
        if s1>0.:
            left,right=0.,1.
            low_point,high_point=base,full
            low_slope,high_slope=s0,s1
            for _ in range(24):
                t=(left+right)*.5
                if intersect:
                    left_intercept=low_point-left*low_slope
                    right_intercept=high_point-right*high_slope
                    crossing=(left_intercept-right_intercept)/(high_slope-low_slope)
                    if left<crossing<right:
                        t=crossing
                v,s=value(t)
                calls+=1
                if v<best:
                    best,fraction=v,t
                lower=max(low_point+(t-left)*low_slope,high_point+(t-right)*high_slope)
                if intersect and t==crossing and v<=lower+tolerance:
                    break
                if s<0.:
                    left,low_point,low_slope=t,v,s
                elif s>0.:
                    right,high_point,high_slope=t,v,s
                else:
                    break
    if base-best<=tolerance:
        fraction=0.
    out=mix_rows(blueprint,x,z,fraction,model.rows,model.offsets,counts)
    certified=evaluate_reply(game,model,out)[0]
    calls+=1
    if certified>base:
        return blueprint,0.,calls,base,base
    return out,fraction,calls,base,certified


def proposal(game,layout,blueprint,leaf,budget,optimizer,warm,raw=None):
    if not layout.live.size:
        return blueprint,blueprint,0
    if layout.perfect:
        choices=np.full(len(blueprint),-1,dtype=np.int64)
        recurse(game.data,layout.nodes,layout.kinds,blueprint,leaf,0,True,choices)
        result=blueprint.copy()
        result[layout.live]=0.
        result[layout.live,choices[layout.live]]=1.
        return result,result,1
    if raw is None:
        raw = .1*blueprint
    return optimize(game.data,layout.nodes,layout.kinds,layout.live,blueprint,leaf,budget,
                    optimizer=='dcfr',warm,raw)


def asymmetric(game, layout, full, model, blueprint, budget, discounted, warm):
    """Diagnostic: restricted hero CFR versus unrestricted opponent replies."""
    hero = model.hero
    parent,counts,seats,width=game.data[-4:]
    r = .1*blueprint if warm else np.zeros_like(blueprint)
    p = blueprint.copy()
    if not warm:
        for i in model.rows:
            p[i,:counts[i]]=1./counts[i]
    active=np.full(len(seats),-1)
    active[model.rows]=hero
    mass=np.zeros_like(p)
    fixed=np.zeros(len(game.data[1]))
    for t in range(1,budget+1):
        reach=realize_rows(p,model.rows,model.offsets,parent,counts)
        for i in model.rows:
            start=model.offsets[i]
            mass[i,:counts[i]] += t**(2 if discounted else 1)*reach[start:start+counts[i]]
        _,_,actions=evaluate_reply(game,model,p)
        paired=p.copy()
        opponent=np.flatnonzero(seats!=hero)
        paired[opponent]=0.
        paired[opponent,actions[opponent]]=1.
        q,_=recurse(game.data,full.nodes,full.kinds,paired,fixed,hero,False,np.empty(0,dtype=np.int64))
        a=t**1.5/(1.+t**1.5) if discounted else 1.
        b=t**.5/(1.+t**.5) if discounted else 1.
        strategic_step(r,paired,q,counts,active,hero,discounted,a,b)
        p[model.rows]=policy(r,counts)[model.rows]
    result=blueprint.copy()
    for i in model.rows:
        total=mass[i].sum()
        if total>0.:
            result[i]=mass[i]/total
    return result


def compress_response(model, floor):
    """Prune once and retain the payoff envelope needed for online verification."""
    pruned=model.payoff.copy()
    pruned.data[np.abs(pruned.data)<floor]=0.
    pruned.eliminate_zeros()
    discarded=abs(model.payoff-pruned)
    envelope=np.asarray(discarded.sum(axis=0)).ravel()
    return pruned,envelope


def bounded_certificate(game, model, blueprint, candidate, approximation):
    parent,counts,seats,width=game.data[-4:]
    pruned,envelope=approximation
    x=realize_rows(blueprint,model.rows,model.offsets,parent,counts)
    z=realize_rows(candidate,model.rows,model.offsets,parent,counts)
    bx,bz=pruned@x,pruned@z
    v=support(bx,np.zeros_like(bx),0.,parent,counts,seats,width,model.hero)[0]
    w=support(bz,np.zeros_like(bz),0.,parent,counts,seats,width,model.hero)[0]
    lower,upper=v-envelope@x,w+envelope@z
    return bool(upper <= lower),float(lower),float(upper),int(pruned.nnz),float(envelope@z)


def compressed_certificate(game, model, blueprint, candidate, floor):
    return bounded_certificate(game, model, blueprint, candidate, compress_response(model,floor))


@njit
def pure_reply_sequence(reply, counts, seats, parent, width, hero):
    result=np.zeros(1+len(counts)*width)
    result[0]=1.
    for i in range(len(counts)):
        if seats[i] == hero:
            continue
        j,a=parent[i]
        result[1+i*width+reply[i]]=result[0] if j<0 else result[1+j*width+a]
    return result


@njit
def linear_direction(metric, p, rows, offsets, counts, parents):
    cost=metric.copy()
    proposal=p.copy()
    for i in rows[::-1]:
        k=offsets[i]
        action=np.argmin(cost[k:k+counts[i]])
        proposal[i]=0.
        proposal[i,action]=1.
        j,a=parents[i]
        cost[0 if j<0 else offsets[j]+a]+=cost[k+action]
    return proposal


def coordinated(game, model, blueprint, budget):
    """Conditional-gradient directions from a small stream of exact opponent replies."""
    parent,counts,seats,width=game.data[-4:]
    current=blueprint
    gradient=np.zeros(model.payoff.shape[1])
    evaluations=0
    if not len(model.rows):
        return blueprint,0
    for t in range(1,budget+1):
        _,_,reply=evaluate_reply(game,model,current)
        q=pure_reply_sequence(reply,counts,seats,parent,width,model.hero)
        g=model.payoff.T@q
        gradient=((t-1)*gradient+g)/t
        direction=linear_direction(gradient,current,model.rows,model.offsets,counts,parent)
        # Observe the opponent's response at the endpoint even if the current
        # active piece blocks this direction.
        _,_,far=evaluate_reply(game,model,direction)
        far_rows=pure_reply_sequence(far,counts,seats,parent,width,model.hero)
        gradient += ((model.payoff.T@far_rows)-gradient)/(t+1)
        current,_,calls,_,_=certify(game,model,current,direction)
        evaluations+=2+calls
    return current,evaluations


@dataclass
class FrozenReadout:
    transform: np.ndarray
    bias: np.ndarray
    head: np.ndarray
    cutoff: float

    def action(self, game, information_set):
        observation,channel=game.groups[information_set]
        return deploy(game.observations[observation],channel,game.counts[information_set],
                      game.data[-1],self.transform,self.bias,self.head,self.cutoff)

    def profile(self, game):
        result=np.zeros((len(game.counts),game.data[-1]))
        for i,count in enumerate(game.counts):
            result[i,:count]=self.action(game,i)
        return result


@dataclass
class SearchResult:
    current: np.ndarray
    average: np.ndarray
    deployed: np.ndarray
    depth: int


def search(game, frozen, depth, iterations=1, optimizer='cfr+', warm=True,
           information_set=None, certify_deployment=True):
    """Run the same strategic kernel from one immutable direct neural strategy."""
    if depth==0 and information_set is not None:
        return frozen.action(game,information_set)
    if optimizer not in ('cfr+','dcfr') or iterations<1:
        raise ValueError('unsupported optimizer or iteration count')
    blueprint=frozen.profile(game)
    layout=prefix(game,depth,fast=True)
    if not layout.live.size:
        return SearchResult(blueprint,blueprint,blueprint,layout.depth)
    raw,average,_=proposal(game,layout,blueprint,cached_profile(game,blueprint,prefix(game,None,fast=True)),
                           iterations,optimizer,warm)
    deployed=average
    if certify_deployment and (not layout.perfect or layout.cut):
        deployed=blueprint.copy()
        for hero in (0,1):
            model=response_map(game,layout,blueprint,hero,fast=True)
            selected=certify(game,model,blueprint,average,intersect=True)[0]
            deployed[model.rows]=selected[model.rows]
    return SearchResult(raw,average,deployed,layout.depth)


@njit
def prepare_prefix(children, owners, info, n_infos, wanted):
    strategic=np.zeros(len(owners),dtype=np.int64)
    end=np.empty(len(owners),dtype=np.int64)
    mins=np.full(n_infos, -1, dtype=np.int64)
    maxes=np.full(n_infos, -1, dtype=np.int64)
    visits=np.zeros(n_infos,dtype=np.int64)
    for h in range(len(owners)):
        actor=owners[h]
        i=info[h]
        if actor>=0:
            visits[i]+=1
            if mins[i]<0 or strategic[h]<mins[i]:
                mins[i]=strategic[h]
            if strategic[h]>maxes[i]:
                maxes[i]=strategic[h]
        for c in children[h]:
            if c<0:
                break
            strategic[c]=strategic[h]+(actor>=0)
    for h in range(len(owners)-1,-1,-1):
        end[h]=h+1
        for c in children[h]:
            if c<0:
                break
            end[h]=end[c]
    full=int(strategic.max())
    requested=full if wanted<0 else wanted
    depth=min(requested,full)
    while True:
        valid=depth
        for i in range(n_infos):
            if mins[i]<depth and maxes[i]>=depth:
                valid=min(valid,mins[i])
        if valid==depth:
            break
        depth=valid
    nodes=np.empty(len(owners),dtype=np.int64)
    kinds=np.empty_like(nodes)
    live=np.zeros(n_infos,dtype=np.bool_)
    h,length,revelations,cut=0,0,0,0
    while h<len(owners):
        actor=owners[h]
        nodes[length]=h
        if actor>=0 and strategic[h]==depth:
            kinds[length]=-3
            cut+=1
            h=end[h]
        else:
            kinds[length]=actor
            if actor>=0:
                live[info[h]]=True
            elif actor==-2:
                for c in children[h]:
                    if c<0:
                        break
                    revelations+=1
            h+=1
        length+=1
    return requested,depth,nodes[:length].copy(),kinds[:length].copy(),np.flatnonzero(live),np.all(visits==1),revelations,cut


@njit
def payoff_entries(children, owners, info, chance, payoff, seq, offsets, blueprint, hero, width):
    keys=np.zeros(len(owners),dtype=np.int64)
    factors=np.ones(len(owners))
    row=np.empty(len(owners),dtype=np.int64)
    col=np.empty_like(row)
    data=np.empty(len(owners))
    size=0
    for h,actor in enumerate(owners):
        if actor==-1:
            parent,action=seq[1-hero,h]
            row[size]=0 if parent<0 else 1+parent*width+action
            col[size]=keys[h]
            data[size]=(2*hero-1)*chance[h]*payoff[h]*factors[h]
            size+=1
            continue
        for a,c in enumerate(children[h]):
            if c<0:
                break
            keys[c]=keys[h]
            factors[c]=factors[h]
            if actor==hero:
                i=info[h]
                if offsets[i]>=0:
                    keys[c]=offsets[i]+a
                else:
                    factors[c]*=blueprint[i,a]
    return row[:size],col[:size],data[:size]
