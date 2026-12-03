# SPDX-License-Identifier: BSL-1.0
"""Frozen-policy improvement curves and independent resolve accounting."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

from calibration_state import load, paired_gate, write

PIN='c8163f24fa9fb742b7d9d491283090310c5c1730'
ENGINE='78c19ed08e9e5faee0ca6f3327a6c627feba3941'
WALKS=('histories','nested_histories','provisional_histories','continuation_histories','boundary_histories')
ROUNDS=(8,32,128,256,512,1024,2048,4096,8192,16384)


def visit(work):
    return sum(int(work[key]) for key in WALKS)


def exact_score(ns, native, profile, tree):
    from four_quadrant_cfr import exploit
    native_score=float(ns.exploit(native,profile))
    reference=float(exploit(profile,tree))
    assert abs(native_score-reference)<=1.e-12
    return native_score


def direct(net):
    # Constant private channels along each Kuhn public path. Preserve the absolute reaches until NNUE normalization.
    t=perf_counter_ns()
    chart=net.game
    root=int(chart.levels[0][0])
    rows=np.arange(len(chart.row_obs))
    boundary={root:dict(channels0=list(range(net.T)),channels1=list(range(net.T)))}
    result=net.reconstruct(boundary,[dict(observation=root,state=0,range0=np.ones(net.T),range1=np.ones(net.T))],
                           [rows])[0][0]
    return np.ascontiguousarray(result),perf_counter_ns()-t


def creation(ns, net, native, label, frozen):
    from neural_boundary import Provider
    horizon='full' if label=='full' else 'd1'
    mode='profile' if label in ('full','fixed_frozen_leaves') else 'nested'
    blueprint=frozen if label in ('network_blueprint','fixed_frozen_leaves') else None
    adaptive=(dict(rule=0,low=16,check=16,tolerance=.0002,commitments=True,
                   neural=label!='exact_feedback',forget=True) if mode=='nested' else None)
    if label=='exact_feedback':
        iterations,tolerance,check=1024,1.e-8,16
        adaptive=None
    else:
        iterations,tolerance,check=256,0.,0
    search=ns.Search(native,'materialized',horizon,mode,blueprint=blueprint,nested_iterations=iterations,
                     nested_tolerance=tolerance,nested_check=check,adaptive=adaptive)
    if adaptive:
        search.set_neural(Provider(net,search))
    return search


def curves(ns,net,native,tree,frozen,direct_cost,score):
    from decision_search import DecisionSearch
    # The diagnostic graft preserves every frozen descendant row and substitutes only prefix decisions.
    probe=DecisionSearch(ns,native,'d1')
    below=np.unique(np.concatenate(list(probe.rows.values())))
    initial_net=net.states_evaluated
    direct_calls=initial_net
    all_curves={}
    for label in ('cold','persistent','network_blueprint','exact_feedback','fixed_frozen_leaves','full'):
        before=net.states_evaluated
        cumulative=direct_cost if label in ('network_blueprint','fixed_frozen_leaves') else 0
        search=None
        previous=0
        rows=[]
        for rounds in ROUNDS:
            if label=='exact_feedback' and rounds>4096:
                break
            t=perf_counter_ns()
            if search is None or label=='cold':
                search=creation(ns,net,native,label,frozen)
                previous=0
                cumulative=0 if label=='cold' else cumulative
                before=net.states_evaluated if label=='cold' else before
            built=perf_counter_ns()
            search.advance(rounds-previous)
            searched=perf_counter_ns()
            profile=search.stitch_accumulated() if label in ('cold','persistent','network_blueprint') else search.stitch()
            deployed=perf_counter_ns()
            cumulative+=deployed-t
            work=dict(search.work())
            nc=exact_score(ns,native,profile,tree)
            if label!='full':
                graft=profile.copy()
                graft[below]=frozen[below]
                prefix_only=exact_score(ns,native,graft,tree)
            else:
                prefix_only=None
            rows.append(dict(rounds=rounds,nc=nc,delta=nc-score,ns=cumulative,setup_ns=built-t,
                             search_ns=searched-built,readout_ns=deployed-searched,work=work,
                             history_visits=visit(work),moment_rows=int(work['rows_updated']+work['nested_rows_updated']),
                             nnue_states=net.states_evaluated-before+(direct_calls if label in ('network_blueprint','fixed_frozen_leaves') else 0),
                             frozen_descendant_nc=prefix_only,peak_engine_bytes=sum(search.memory().values())))
            previous=rounds
        all_curves[label]=rows
    for cold,persistent in zip(all_curves['cold'],all_curves['persistent'],strict=True):
        assert cold['nc']==persistent['nc'], (native,cold['rounds'],cold['nc'],persistent['nc'])
    return all_curves


def resolve_audit(driver, ns, native, net, tree):
    import decision_search
    Original=decision_search.DecisionSearch
    raw_check=[]; raw_solve=[]; events=[]
    class Resolve(Original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            local=self.local
            class Local:
                def check(self,*args,**kw):
                    result=local.check(*args,**kw)
                    raw_check.append(result)
                    return result

                def solve(self,*args,**kw):
                    result=local.solve(*args,**kw)
                    raw_solve.append(dict(result['work']))
                    return result
            self.local=Local()

        def timed_entry_ranges(self, profile):
            ranges,cost=super().timed_entry_ranges(profile)
            for o,rs in ranges.items():
                reference=self.path_ranges(profile,o)
                assert all(np.allclose(a,b,rtol=0,atol=1.e-14) for a,b in zip(rs,reference,strict=True))
            return ranges,cost

        def invoke(self,observation,r0,r1):
            checks,solves=len(raw_check),len(raw_solve)
            policy,row=super().invoke(observation,r0,r1)
            raw_histories=sum(int(w['histories']) for w in raw_check[checks:])
            raw_histories+=sum(visit(w) for w in raw_solve[solves:])
            raw_rows=sum(int(w['rows_updated']+w['nested_rows_updated']) for w in raw_solve[solves:])
            assert row['histories']==raw_histories and row['rows_updated']==raw_rows
            return policy,row

        def deploy(self,profile):
            result,records=super().deploy(profile)
            events.append(dict(records=records,entry=self.entry_cost,
                               nc=exact_score(ns,native,result,tree)))
            return result,records

    before_inference=net.states_evaluated
    # The #108 driver expects this frozen network instance's instrumentation to start at zero.
    net.states_evaluated=0
    decision_search.DecisionSearch=Resolve
    try:
        rows,_=driver.trial(ns,native,net,dict(horizon='d1',iterations=256,check=16,rounds_per_row=256),
                            64,'resolve',0)
    finally:
        decision_search.DecisionSearch=Original
        net.states_evaluated+=before_inference
    accumulated=0
    for row,event in zip(rows,events,strict=True):
        work=row['native_work_delta']
        resolved=event['records']
        entry=event['entry']
        accumulated+=visit(work)+entry['histories']+sum(x['histories'] for x in resolved)
        assert row['entry_ranges_histories']==entry['histories'] and row['entry_ranges_ns']==entry['ns']
        assert row['exact_deployed']==event['nc']
        assert row['cumulative_private_histories']==accumulated
        assert row['regret_updates']==work['rows_updated']+work['nested_rows_updated']+sum(x['rows_updated'] for x in resolved)
        assert row['interventions']==work['neural_candidates']-work['neural_accepted']+sum(x['intervention'] for x in resolved)
        assert row['invocations']==len(resolved)+1
        assert row['row_ns']==row['root_ns']+entry['ns']+sum(x['ns'] for x in resolved)
        assert row['move_ns']==max([row['root_ns']]+[x['ns']+entry['ns'] for x in resolved])
        row['resolution']=event
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('driver_training',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--game',choices=('kuhn','kuhn13'),required=True)
    parser.add_argument('--mode',choices=('curves','resolve'),required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).parent))
    from certify_native_root_s0 import make_plan
    args.move_budget_ns=2_000_000_000 if args.game=='kuhn' else 5_000_000_000
    plan=make_plan(args,load(args.matrix))
    sys.path.insert(0,str(args.driver_training))
    import native_s0_driver as driver
    from four_quadrant_cfr import materialized
    driver.TAU=.0002
    native=driver.NATIVE[args.game]
    ns, engine=driver.engine_for(plan,native)
    assert engine['core']['head']==PIN and engine['core']['engine_ref']==ENGINE and engine['core']['source_equal']
    controller=driver.controller_training(plan)
    tree=materialized(native).data
    seed_reports={}
    for seed in plan['seeds']:
        t=perf_counter_ns()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'checkpoint.npz'
            subprocess.run([sys.executable,'-I',str(args.driver_training/'s0_export.py'),str(controller),
                            str(driver.checkpoint_path(plan,seed)),str(out)],check=True)
            with np.load(out,allow_pickle=False) as data:
                export=driver.Export({key:data[key] for key in data.files})
        net,model=driver.engine_network(export,native,ns,'cpp')
        checks=driver.parity(model,export)
        frozen,direct_cost=direct(net)
        base=exact_score(ns,native,frozen,tree)
        direct_states=net.states_evaluated
        direct_calls=net.forwards
        repetitions=[direct(net)[1] for _ in range(32)]
        net.states_evaluated=direct_states
        if args.mode=='curves':
            rows=curves(ns,net,native,tree,frozen,direct_cost,base)
        else:
            rows=resolve_audit(driver,ns,native,net,tree)
            assert all(r['move_ns']<=args.move_budget_ns for r in rows)
            for row in rows:
                row['delta_search']=row['exact_deployed']-base
        seed_reports[str(seed)]=dict(direct=dict(nc=base,charged_ns=direct_cost,repeat_charged_ns=repetitions,
                                               nnue_states=direct_states,nnue_calls=direct_calls),
                                     rows=rows,parity=checks,total_elapsed_ns=perf_counter_ns()-t)
        print(args.game,args.mode,seed,base,flush=True)
    gate=paired_gate({int(seed):r['rows'] for seed,r in seed_reports.items()},('exact_deployed',),plan['target']) if args.mode=='resolve' else None
    write(args.output,dict(plan=plan,engine=engine,inference=driver.inference_provenance('cpp'),seed_reports=seed_reports,
                           mode=args.mode,gate=gate))


if __name__=='__main__':
    main()
