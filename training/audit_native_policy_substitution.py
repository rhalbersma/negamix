# SPDX-License-Identifier: BSL-1.0
"""Prefix/continuation substitution and deployment-only exact acceptance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

from audit_native_policy_improvement import direct,creation,visit,PIN,ENGINE
from calibration_state import load, write
from certify_native_root_s0 import make_plan

TOLERANCE=1e-12
LOCAL_GAP=.0002


def serial(value):
    if isinstance(value,dict):
        return {key:serial(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [serial(item) for item in value]
    if isinstance(value,np.ndarray):
        return serial(value.tolist())
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value,np.generic):
        return value.item()
    return value


def checked_score(ns,native,tree,p):
    from generic_neural_tree import best_responses,forward
    t=perf_counter_ns()
    v=np.asarray(ns.best_responses(native,p))
    native_ns=perf_counter_ns()-t
    reference=best_responses(p,tree)
    assert np.allclose(v,reference,atol=TOLERANCE,rtol=0.)
    terminal=tree[1]==-1
    reach=forward(p,tree)
    value=float(np.sum(tree[3][terminal]*tree[4][terminal]*np.prod(reach[terminal],axis=1)))
    return dict(nc=float(v.sum()/2),br=v.tolist(),profile_value=value,gain=(v-np.array([value,-value])).tolist(),
                verifier_ns=native_ns,independent_positional_rows=len(tree[8]),
                independent_forward_histories=len(tree[1]),independent_terminal_inputs=int(terminal.sum()))


def strategic_trace(game,tree,p):
    from audit_ld6_residual_routes import response
    records=[]
    counts=tree[8]
    seats=tree[9]
    for seat in (0,1):
        chosen,q=response(p,tree,seat)
        names=[]
        for i in np.flatnonzero(seats==seat):
            x=q[i,:counts[i]]
            best=int(np.argmax(x))
            names.append(dict(row=int(i),obs=int(game.row_obs[i]),private_type=int(game.row_rank[i]),
                              action=int(np.argmax(chosen[i])),opponent_cf_values=x.tolist(),
                              entry_margins=(x[best]-x).tolist()))
        records.append(names)
    return records


def boundary_data(resolver,profile):
    ranges,cost=resolver.timed_entry_ranges(profile)
    out={}
    for o,(r0,r1) in ranges.items():
        independent=resolver.path_ranges(profile,o)
        assert np.allclose(r0,independent[0],rtol=0,atol=TOLERANCE)
        assert np.allclose(r1,independent[1],rtol=0,atol=TOLERANCE)
        t=perf_counter_ns()
        checked=resolver.local.check(o,r0,r1,np.ascontiguousarray(profile[resolver.rows[o]]))
        check_ns=perf_counter_ns()-t
        out[str(o)]=dict(entry0=r0,entry1=r1,check=checked,check_ns=check_ns)
    return dict(range_work=cost,states=out)


def profile_dist(a,b,mask):
    return float((.5*np.abs(a[mask]-b[mask]).sum(1)).max(initial=0.))


def row(stage, profile, frozen, prefix, ns, native, tree, resolver):
    score=checked_score(ns,native,tree,profile)
    return dict(name=stage,score=score,delta_prefix_tv=profile_dist(profile,frozen,prefix),
                delta_continuation_tv=profile_dist(profile,frozen,~prefix),
                boundary=boundary_data(resolver,profile))


def changes(prefix,source):
    return np.flatnonzero(prefix) if source=='prefix' else np.flatnonzero(~prefix)


def transaction(candidates,frozen,ns,native,tree,resolver,costs,prefix,certificates):
    incumbent=frozen.copy()
    initial=checked_score(ns,native,tree,incumbent)
    value=initial['nc']
    incumbent_br=initial['br']
    accepted=[]; rejected=[]; records=[]
    verify_time=0
    construction_time=0
    local_work=0
    selective_one_seat=0
    for name,p,changed in candidates:
        candidate=incumbent.copy()
        candidate[changed]=p[changed]
        grade=checked_score(ns,native,tree,candidate)
        delta=grade['nc']-value
        ok=delta<=TOLERANCE
        before=incumbent.copy()
        local=boundary_data(resolver,candidate)
        construction_time+=local['range_work']['ns']+sum(x['check_ns'] for x in local['states'].values())
        local_work+=local['range_work']['histories']+sum(x['check']['histories'] for x in local['states'].values())
        local_pass=all(np.isfinite(s['check']['gap']) and s['check']['gap']<=LOCAL_GAP
                       for s in local['states'].values())
        conditional_slack=max((s['check']['gap'] for s in local['states'].values()),default=0.)
        # If one seat alone changed, the BR facing the other seat's identical
        # policy is exactly invariant. Evaluate only the affected BR.
        actually_changed=np.any(before!=candidate,axis=1)
        touched=np.unique(tree[9][actually_changed])
        selective=None
        if len(touched)==1:
            from audit_ld6_residual_routes import response
            from generic_neural_tree import forward
            other=1-int(touched[0])
            r0=perf_counter_ns()
            reply,_=response(candidate,tree,other)
            reach=forward(reply,tree)
            terminal=tree[1]==-1
            reply_payoff=float((1-2*other)*np.sum(tree[3][terminal]*tree[4][terminal]*np.prod(reach[terminal],axis=1)))
            elapsed=perf_counter_ns()-r0
            untouched=incumbent_br[1-other]
            assert abs((reply_payoff+untouched)/2-grade['nc'])<=TOLERANCE
            selective=dict(seat=other,reused_value=untouched,changed_value=reply_payoff,python_ns=elapsed,
                           terminal_inputs=int(terminal.sum()),forward_passes=2)
            selective_one_seat+=1
        verify_time+=grade['verifier_ns']
        measured={}
        if certificates:
            from audit_native_policy_certificates import span_certificate,fixed_prefix_caps,performance_difference_small
            span=span_certificate(tree,before,candidate,incumbent_br)
            assert delta<=span['bound']+TOLERANCE
            span['accepted']=span['bound']<=TOLERANCE
            caps=fixed_prefix_caps(resolver,before,candidate,prefix,local,TOLERANCE)
            if caps['accepted']:
                assert ok
            pd=performance_difference_small(tree,before,candidate,incumbent_br)
            if pd['applicable']:
                assert delta<=pd['bound']+TOLERANCE
                pd['accepted']=pd['bound']<=TOLERANCE
            measured=dict(span=span,typed_caps=caps,performance_difference=pd)
        if ok:
            incumbent=candidate
            value=grade['nc']
            incumbent_br=grade['br']
            accepted.append(name)
        else:
            assert np.array_equal(incumbent,before)
            rejected.append(name)
        records.append(dict(name=name,changed_rows=int(actually_changed.sum()),touched_seats=touched,
                            before=float(value-delta if ok else value),candidate=grade,delta=delta,
                            after=value,accepted=ok,local_accept=local_pass,local_gap=conditional_slack,
                            local_minus_global=conditional_slack/2-delta,selective=selective,
                            candidate_generation_group=costs[name],certificates=measured))
    return dict(initial=initial,records=records,accepted=accepted,rejected=rejected,endpoint=checked_score(ns,native,tree,incumbent),
                shared_proposal_work=candidate_cost(costs),oracle_ns=verify_time,local_verification_ns=construction_time,
                local_verification_history_visits=local_work,one_seat_selective_count=selective_one_seat,
                unsafe_local_accepts=sum(x['local_accept'] and not x['accepted'] for x in records),
                strict_improvements_local_rejects=sum(x['delta']<-TOLERANCE and not x['local_accept'] for x in records))


def candidate_cost(mapping):
    return sorted(set(mapping.values()))


def do_trial(ns,net,native,tree,certificates):
    from decision_search import DecisionSearch
    frozen,direct_ns=direct(net)
    direct_states=net.states_evaluated
    base=checked_score(ns,native,tree,frozen)
    resolver=DecisionSearch(ns,native,'d1',LOCAL_GAP,256,16,network=net)
    prefix=np.ones(len(frozen),dtype=bool)
    for local in resolver.rows.values():
        prefix[local]=False
    variants={}; work={}
    for label,rounds in (('persistent',16384),('exact_feedback',4096),('fixed_frozen_leaves',16384),('full',128)):
        begin=perf_counter_ns()
        initial=net.states_evaluated
        search=creation(ns,net,native,label,frozen)
        if label=='persistent':
            for _ in range(63):
                search.advance(256)
                search.stitch_accumulated()
            search.advance(256)
            p=search.stitch_accumulated()
        else:
            search.advance(rounds)
            p=search.stitch()
        raw=dict(search.work())
        variants[label]=np.ascontiguousarray(p)
        work[label]=dict(rounds=rounds,work=raw,total_visits=visit(raw),states=net.states_evaluated-initial,
                         invocation_ns=perf_counter_ns()-begin,memory=search.memory())
    searched=variants['persistent']
    pf=frozen.copy(); pf[prefix]=searched[prefix]
    fr,record_f=resolver.deploy(frozen); entry_f=resolver.entry_cost
    sr,record_s=resolver.deploy(pf); entry_s=resolver.entry_cost
    separate=DecisionSearch(ns,native,'d1',LOCAL_GAP,256,16,network=None)
    exact_fr,record_exact=separate.deploy(frozen); entry_exact=separate.entry_cost
    profiles=dict(frozen=frozen,searched_prefix_frozen=pf,frozen_prefix_resolved=fr,searched_accumulated=searched,
                  searched_fresh_resolve=sr,frozen_prefix_exact_payoff_resolve=exact_fr,
                  exact_terminal_feedback=variants['exact_feedback'],exact_frozen_profile=variants['fixed_frozen_leaves'],
                  full_128=variants['full'])
    matrix={}
    for label,p in profiles.items():
        x=row(label,p,frozen,prefix,ns,native,tree,resolver)
        x['delta_search']=x['score']['nc']-base['nc']
        x['strategic_trace']=strategic_trace(net.game,tree,p)
        matrix[label]=x
    replay=[]
    for label,initial,p,records in (('frozen_prefix',frozen,fr,record_f),('searched_prefix',pf,sr,record_s)):
        state=initial.copy()
        before=checked_score(ns,native,tree,state)['nc']
        for rec in records:
            observation=rec['observation']
            idx=resolver.rows[observation]
            state[idx]=p[idx]
            grade=checked_score(ns,native,tree,state)
            replay.append(dict(prefix=label,replaced=observation,before=before,after=grade['nc'],
                               delta=grade['nc']-before,native_decision=rec))
            before=grade['nc']
        assert np.array_equal(state,p)
    all_rows=np.arange(len(frozen))
    prefix_rows=changes(prefix,'prefix')
    below=changes(prefix,'continuation')
    candidates=[('d1_prefix',searched,prefix_rows),('frozen_entry_resolve',fr,below)]
    costs=dict(d1_prefix='persistent',frozen_entry_resolve='frozen_resolve')
    for obs,idx in resolver.rows.items():
        n=f'd1_region_{obs}'
        candidates.append((n,sr,idx))
        costs[n]='searched_resolve'
    candidates.extend([('d1_joint',searched,all_rows),('d1_joint_fresh',sr,all_rows),
                       ('full_prefix',variants['full'],prefix_rows),('full_continuations',variants['full'],below),
                       ('full_joint',variants['full'],all_rows)])
    costs.update(d1_joint='persistent',d1_joint_fresh='searched_resolve',
                 full_prefix='full',full_continuations='full',full_joint='full')
    oracle=transaction(candidates,frozen,ns,native,tree,resolver,costs,prefix,certificates)
    # Evaluate separately against the identical initial incumbent to detect coordination barriers.
    fp=frozen.copy(); fc=frozen.copy()
    fp[prefix]=variants['full'][prefix]; fc[~prefix]=variants['full'][~prefix]
    partial=[checked_score(ns,native,tree,p)['nc'] for p in (fp,fc,variants['full'])]
    assert matrix['searched_accumulated']['score']['nc']<1e-3
    return dict(direct=dict(ns=direct_ns,states=direct_states),matrix=matrix,work=work,
                root_prefix_rows=prefix_rows,continuation_rows=resolver.rows,
                fresh_work=dict(frozen=dict(decisions=record_f,entry=entry_f),searched=dict(decisions=record_s,entry=entry_s),
                                exact_payoff=dict(decisions=record_exact,entry=entry_exact)),
                resolve_replay=replay,transaction=oracle,
                full_coordination=dict(prefix=partial[0],continuation=partial[1],joint=partial[2],frozen=base['nc'],
                                       barrier=partial[0]>base['nc']+TOLERANCE and partial[1]>base['nc']+TOLERANCE
                                       and partial[2]<base['nc']-TOLERANCE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('driver_training',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--game',choices=('kuhn','kuhn13'),required=True)
    parser.add_argument('--certificates',action='store_true')
    args=parser.parse_args()
    args.move_budget_ns=2_000_000_000 if args.game=='kuhn' else 5_000_000_000
    plan=make_plan(args,load(args.matrix))
    sys.path.insert(0,str(args.driver_training))
    import native_s0_driver as driver
    from four_quadrant_cfr import materialized
    driver.TAU=LOCAL_GAP
    native=driver.NATIVE[args.game]
    ns,engine=driver.engine_for(plan,native)
    assert engine['core']['head']==PIN and engine['core']['engine_ref']==ENGINE and engine['core']['source_equal']
    controller=driver.controller_training(plan)
    tree=materialized(native).data
    reports={}
    for seed in plan['seeds']:
        begin=perf_counter_ns()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'checkpoint.npz'
            subprocess.run([sys.executable,'-I',str(args.driver_training/'s0_export.py'),str(controller),
                            str(driver.checkpoint_path(plan,seed)),str(out)],check=True)
            with np.load(out,allow_pickle=False) as data:
                export=driver.Export({key:data[key] for key in data.files})
        net,model=driver.engine_network(export,native,ns,'cpp')
        checks=driver.parity(model,export)
        result=do_trial(ns,net,native,tree,args.certificates)
        reports[str(seed)]=dict(result,parity=checks,total_elapsed_ns=perf_counter_ns()-begin)
        print(args.game,seed,result['full_coordination'],flush=True)
    write(args.output,serial(dict(plan=plan,engine=engine,inference=driver.inference_provenance('cpp'),
                                  tolerance=TOLERANCE,local_gap=LOCAL_GAP,seeds=reports)))


if __name__=='__main__':
    main()
