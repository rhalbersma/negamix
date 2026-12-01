"""Versioned counterfactual commitments and local realization rays. BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix

from negamix_boundary import digest, realization, recover, response, vector_support


ROUNDING = 3e-15


@dataclass(frozen=True)
class BoundaryMessage:
    observation: int
    hero: int
    reach: np.ndarray
    caps: np.ndarray
    version: str
    suffix: str


@dataclass(frozen=True)
class Witness:
    boundary: str
    continuation: str
    values: np.ndarray


def message(model, reach, caps):
    reach=np.asarray(reach,dtype=float).copy()
    caps=np.asarray(caps,dtype=float).copy()
    if (reach.shape!=(len(model.hero_keys),) or caps.shape!=(len(model.opponent_keys),)
            or not np.isfinite(reach).all() or not np.isfinite(caps).all()
            or np.any(reach<0.)):
        raise ValueError('invalid boundary reach or cap vector')
    reach.setflags(write=False)
    caps.setflags(write=False)
    identity=np.array([model.observation,model.hero])
    return BoundaryMessage(model.observation,model.hero,reach,caps,
                           digest(identity,reach,caps,np.frombuffer(bytes.fromhex(model.scope+model.version),
                                                                  dtype=np.uint8)),
                           model.version)


def validate(public, model, incumbent, current, boundary):
    if model.version!=digest(incumbent[model.fixed_infos]):
        raise ValueError('stale continuation map')
    live_reach=public.ancestor_reach(current,model.hero_keys)
    if not np.array_equal(live_reach,boundary.reach):
        raise ValueError('stale incoming reach')
    expected=message(model,live_reach,boundary.caps)
    if boundary.version!=expected.version or boundary.suffix!=model.version:
        raise ValueError('stale entry commitment')


def witness(model, policy, boundary, values):
    return Witness(boundary.version,digest(policy[model.hero_infos]),values.copy())


def reuse_witness(public, model, incumbent, live, boundary, recorded):
    validate(public,model,incumbent,live,boundary)
    if (recorded.boundary!=boundary.version
            or recorded.continuation!=digest(incumbent[model.hero_infos])):
        raise ValueError('stale certificate')
    return recorded.values.copy()


def pruned_bound(model, threshold):
    a=model.payoff.copy()
    a.data[np.abs(a.data)<threshold]=0.
    a.eliminate_zeros()
    discarded=abs(model.payoff-a).tocoo()
    by_entry=coo_matrix((discarded.data,(model.entry_of_row[discarded.row],discarded.col)),
                        shape=(len(model.opponent_keys),a.shape[1])).tocsr()
    return a,by_entry


def supports_at(public, model, rival_actions):
    """Sparse lower support per entry from one feasible opponent behavior."""
    flags=np.zeros(model.payoff.shape[0],dtype=bool)
    flags[:len(model.opponent_keys)]=True
    for i,source,a in zip(model.opponent_infos,model.rival_flow,rival_actions):
        flags[model.rival_offsets[i]+a]=flags[source]
    coo=model.payoff.tocoo()
    take=flags[coo.row]
    return coo_matrix((coo.data[take],(model.entry_of_row[coo.row[take]],coo.col[take])),
                      shape=(len(model.opponent_keys),model.payoff.shape[1])).tocsr()


def scout(public, model, candidate, caps, lower_support, approximate):
    """Return a certified acceptance, rejection, or an explicitly unknown result."""
    if lower_support is not None and np.any(lower_support@candidate>caps+ROUNDING):
        return 'reject',None,0
    if approximate is None:
        return 'unknown',None,0
    sparse,error=approximate
    val,_,_=response(public,model,candidate,payoff=sparse)
    residual=error@candidate
    upper=val+residual
    if np.all(upper+ROUNDING<=caps):
        return 'accept',upper,1
    if np.any(val-residual > caps+ROUNDING):
        return 'reject',None,1
    return 'unknown',None,1


def ray(public,model,incumbent,candidate,boundary,baseline,scouting=False,approximate=None):
    """Choose a feasible realization step and return the checked entry vector."""
    caps=boundary.caps
    x=realization(public,model,incumbent,boundary.reach)
    z=realization(public,model,candidate,boundary.reach)
    direction=z-x
    counts=dict(exact=0,scout_support_passes=0,scout='disabled',
                rejected_tangent=False,positive_step=0.,raw=None,exact_contractions=0)
    if not np.any(direction):
        return incumbent,baseline,counts
    a=model.payoff@x
    delta=model.payoff@direction
    counts['exact_contractions']=2

    def evaluate(t):
        values,slopes,actions=vector_support(a,delta,t,model.opponent_infos,
                                             model.rival_offsets,model.rival_flow,
                                             public.counts,len(caps))
        counts['exact']+=1
        return values,slopes,actions

    if scouting:
        value,s0,actions=evaluate(0.)
        lower=supports_at(public,model,actions)
        decision,upper,used=scout(public,model,z,caps,lower,approximate)
        counts['scout'],counts['scout_support_passes']=decision,used
        # A supporting line which already touches a binding cap with positive
        # slope rules out the entire positive ray, not just the endpoint.
        if np.any((value>=caps) & (s0>ROUNDING)):
            counts['rejected_tangent']=True
            return incumbent,baseline,counts
        if decision=='accept' and upper.sum()<baseline.sum()-ROUNDING:
            counts['positive_step']=1.
            return candidate,upper,counts
    endpoint,slope,_=evaluate(1.)
    counts['raw']=endpoint.tolist()
    best,fraction=baseline,0.
    maximum=1.
    for _ in range(24):
        excess=endpoint-caps
        fail=excess>ROUNDING
        if not np.any(fail):
            break
        if np.any(slope[fail]<=0.):
            maximum=0.
            break
        bound=float(np.min(maximum-excess[fail]/slope[fail]))
        if bound<=0. or bound>=maximum:
            maximum=0.
            break
        maximum=bound
        endpoint,slope,_=evaluate(maximum)
    if maximum<=0. or np.any(endpoint>caps+ROUNDING):
        return incumbent,baseline,counts
    if endpoint.sum()<best.sum():
        best,fraction=endpoint,maximum
    # Compare deterministic interior points of the feasible interval; a
    # shorter move can have lower summed security on a piecewise-linear ray.
    for trial in (maximum*.5,maximum*.25):
        candidate_values,_,_=evaluate(trial)
        if candidate_values.sum()<best.sum() and np.all(candidate_values<=caps+ROUNDING):
            best,fraction=candidate_values,trial
    if fraction==0. or baseline.sum()-best.sum()<=ROUNDING:
        return incumbent,baseline,counts
    deployed=recover(incumbent,model.hero_infos,model.hero_offsets,public.counts,
                     x+fraction*direction)
    checked=response(public,model,realization(public,model,deployed,boundary.reach))[0]
    counts['exact_contractions']+=1
    counts['exact']+=1
    if np.any(checked>caps+ROUNDING) or checked.sum()>=baseline.sum():
        return incumbent,baseline,counts
    counts['positive_step']=fraction
    return deployed,checked,counts


def cone_witness(public, candidate_map, candidate, old_map, incumbent):
    """A sufficient region certificate for every nonnegative hero entry vector."""
    if (not np.array_equal(candidate_map.hero_keys,old_map.hero_keys)
            or not np.array_equal(candidate_map.opponent_keys,old_map.opponent_keys)
            or not np.array_equal(candidate_map.opponent_infos,old_map.opponent_infos)):
        raise ValueError('incompatible cone certificates')
    width=len(old_map.hero_keys)
    unit=np.ones(width)
    old=response(public,old_map,realization(public,old_map,incumbent,unit))[2]
    lower=supports_at(public,old_map,old)
    for basis in np.eye(width):
        new_value=response(public,candidate_map,
                           realization(public,candidate_map,candidate,basis))[0]
        old_value=lower@realization(public,old_map,incumbent,basis)
        if np.any(new_value>old_value):
            return False
    return True
