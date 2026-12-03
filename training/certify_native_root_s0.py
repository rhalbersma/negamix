# SPDX-License-Identifier: BSL-1.0
"""Versioned-plan wrapper and independent root-invocation accounting for #108."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from calibration_state import identifier,load,paired_gate,verified,write

ENGINE='78c19ed08e9e5faee0ca6f3327a6c627feba3941'
DRIVER='0fa825fd0e531afd21e182d139a27c040699d24a'
HISTORY_KEYS=('histories','nested_histories','provisional_histories','continuation_histories','boundary_histories')


def audit_trial(driver):
    original=driver.trial
    evidence=[]

    def trial(ns,native,net,conf,rows,mode,warmup):
        if mode!='root' or warmup:
            raise ValueError('root audit only, with no strategic warm-up')
        from four_quadrant_cfr import exploit,materialized
        search_class=ns.Search
        score=ns.exploit
        tree=materialized(native).data
        snapshots=[]
        scores=[]

        class Search:
            def __init__(self,*args,**kwargs):
                self.engine=search_class(*args,**kwargs)
                snapshots.append((dict(self.engine.work()), int(net.states_evaluated)))

            def __getattr__(self,key):
                return getattr(self.engine,key)

            def work(self):
                work = self.engine.work()
                snapshots.append((dict(work), int(net.states_evaluated)))
                return work

        def checked(game,profile):
            native_score=float(score(game,profile))
            reference=exploit(np.asarray(profile),tree)
            scores.append(abs(native_score-reference))
            return native_score

        ns.Search=Search
        ns.exploit=checked
        try:
            trace,aux=original(ns,native,net,conf,rows,mode,warmup)
        finally:
            ns.Search=search_class
            ns.exploit=score
        initial, *snapshots = snapshots
        previous, nnue = initial
        recon=[]
        corrected_cumulative = 0
        for row,(counters,cumulative_nnue),error in zip(trace,snapshots,scores,strict=True):
            raw={k:int(counters[k]-previous.get(k,0)) for k in HISTORY_KEYS}
            rows_updated=int(sum(counters[k]-previous.get(k,0) for k in ('rows_updated','nested_rows_updated')))
            interventions=int(sum(sign*(counters[k]-previous.get(k,0))
                                  for sign,k in ((1,'neural_candidates'),(-1,'neural_accepted'))))
            requests=int(counters['boundary_requests']-previous.get('boundary_requests',0))
            check=dict(private_histories=int(sum(raw.values())),regret_updates=rows_updated,
                       nnue_evaluations=cumulative_nnue-nnue,interventions=interventions,public_expansions=requests)
            raw_differences={k:row[k]-v for k,v in check.items()}
            corrected_cumulative += check['private_histories']
            reconciled_differences = dict(raw_differences)
            reconciled_differences['private_histories'] += raw['boundary_histories']
            row_ns_delta=row['root_ns']-row['search_ns']-row['stitch_ns']
            recon.append(dict(fit=row['fit'],walks=raw,reported_minus_replayed=raw_differences,
                              after_boundary_charge_minus_replayed=reconciled_differences,
                              corrected_private_histories=check['private_histories'],
                              corrected_cumulative_private_histories=corrected_cumulative,
                              exact_score_delta=error,root_clock_delta_ns=row_ns_delta))
            previous=counters
            nnue=cumulative_nnue
        evidence.append(recon)
        return trace,aux

    driver.trial=trial
    return evidence


def make_plan(args,matrix):
    cert=matrix['games'][args.game]['E']
    if cert['status']!='Certified':
        raise ValueError('Phase E is not certified')
    for seed,record in cert['seeds'].items():
        verified(args.workspace,record['artifact'])
        window=load(verified(args.workspace,record['window_artifact']))
        if not paired_gate({int(s):load(verified(args.workspace,r['window_artifact']))
                            for s,r in cert['seeds'].items()},record['context'],cert['identity']['threshold'])['passed']:
            raise ValueError('Phase E windows do not reproduce the archived gate')
    return dict(game=args.game,parent=identifier(cert),target=cert['identity']['threshold'],s8_revision=ENGINE,
                workspace=str(args.workspace.resolve()),seats=2,seeds=[0,42],window=32,
                checkpoints={s:r['artifact'] for s,r in cert['seeds'].items()},
                decision_budget=dict(version=1,move_budget_ns=args.move_budget_ns))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--game',choices=('kuhn','kuhn13'),required=True)
    parser.add_argument('--move-budget-ns',type=int,required=True)
    parser.add_argument('--driver-training',type=Path,required=True)
    parser.add_argument('--local-gap',type=float)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.driver_training))
    import native_s0_driver as driver

    if args.local_gap is not None:
        driver.TAU=args.local_gap
    plan=make_plan(args,load(args.matrix))
    plan_path=args.output/f'{args.game}-plan.json'
    result_path=args.output/f'{args.game}-result.json'
    write(plan_path,plan)
    recon=audit_trial(driver)
    start=perf_counter()
    driver.run(plan_path,result_path)
    result=load(result_path)
    assert result['request_id']==identifier(plan)
    assert result['engine_revision']==ENGINE
    assert result['budget']['source']=='plan'
    assert result['budget']['version']==1
    assert result['engine_pin']['head']==DRIVER
    assert result['engine_pin']['source_equal']
    binary=result['engine_pin']['binary']
    assert binary['build_graph_up_to_date'] is True
    assert result['move_budget_ns']==args.move_budget_ns
    checks=[row for seq in recon for row in seq]
    work_pass=all(not any(r['after_boundary_charge_minus_replayed'].values()) and r['root_clock_delta_ns']==0 for r in checks)
    score_pass=all(r['exact_score_delta']<=1e-12 for r in checks)
    parity_pass=all(0<=result['parity'][k]<=1e-8 for k in
                    ('policy_max_abs','value_max_abs','incremental_accumulator_max_abs'))
    trials={int(k):v for k,v in result['trials'].items()}
    assert len(trials)==len(recon)==2
    gate=paired_gate(trials,('exact_deployed',),plan['target'])
    budget_pass=all(0<r['move_ns']<=args.move_budget_ns for rows in trials.values() for r in rows[-32:])
    report=dict(game=args.game,elapsed_wall_s=perf_counter()-start,work_pass=work_pass,score_pass=score_pass,
                parity_pass=parity_pass,budget_pass=budget_pass,gate=gate,
                status='Certified' if all((work_pass,score_pass,parity_pass,budget_pass,gate['passed'])) else 'Failed gate',
                reconciliation=dict(zip(('0','42'),recon)))
    write(args.output/f'{args.game}-audit.json',report)
    for k in ('status','work_pass','score_pass','parity_pass','budget_pass','gate','elapsed_wall_s'):
        print(k,report[k],flush=True)


if __name__=='__main__':
    main()
