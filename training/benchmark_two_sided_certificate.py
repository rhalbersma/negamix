# SPDX-License-Identifier: BSL-1.0
"""Replay evolutionary allocation controls using #149's exact pinned offers."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

import benchmark_directional_certificate as replay
from two_sided_certificate_allocation import RULES, TwoSidedSearch, active
from verify_strategic_proposals import TOL


def run(engine,graph,base,candidate,anchor,limit,exact,mode,oracle,request,cap,
        intersection=True,last_tie=False,force=False):
    if mode not in RULES:
        return replay.run_frontier(engine,graph,base,candidate,anchor,limit,exact,
                                   mode,oracle,request,cap,intersection,last_tie,force)
    started = perf_counter()
    solver = TwoSidedSearch(engine,graph,base,candidate,anchor,limit,False,
                            mode,oracle,intersection,last_tie)
    solver.threshold = request.threshold
    trace = []
    transitions = []
    prev = (-float('inf'),float('inf'))
    observer_seconds = 0.
    while True:
        t = perf_counter()
        lo,hi = solver.interval(0.)
        assert lo-TOL<=exact<=hi+TOL
        if intersection:
            assert prev[0]-TOL<=lo<=hi+TOL<=prev[1]+2*TOL
        prev = lo,hi
        decision = request.decide(lo,hi,TOL)
        trace.append((solver.total,solver.visits,lo,hi,decision,len(solver.frontier)))
        if not solver.frontier:
            assert abs(lo-exact)<=TOL and abs(hi-exact)<=TOL
            break
        if solver.total > cap or (not force and decision != 'unresolved'):
            break
        upper = active(solver.upper,solver.frontier)
        lower = active(solver.lower,solver.frontier)
        live = set(solver.frontier)
        widths = {i:b.upper-b.lower for i,b in solver.frontier.items()}
        overlap = sum(widths[i] for i in sorted(upper & lower))
        union = sum(widths[i] for i in sorted(upper | lower))
        before = solver.total
        switches = solver.upper.action_switches,solver.lower.action_switches
        changes = solver.upper.switches,solver.lower.switches
        maintenance = solver.upper.invalidations+solver.lower.invalidations
        scans = solver.scan_work
        influence = solver.selection_influence_work
        observer_seconds += perf_counter()-t
        t = perf_counter()
        solver.advance()
        elapsed = perf_counter()-t
        t = perf_counter()
        choice = solver.last_choice
        next_lo,next_hi = solver.interval(0.)
        next_upper = active(solver.upper,solver.frontier)
        next_lower = active(solver.lower,solver.frontier)
        transitions.append(dict(work=solver.total-before, seconds=elapsed,
            scans=solver.scan_work-scans,influence_queries=solver.selection_influence_work-influence,
            upper_switch=solver.upper.action_switches-switches[0],
            lower_switch=solver.lower.action_switches-switches[1],
            upper_choice_changes=solver.upper.switches-changes[0], lower_choice_changes=solver.lower.switches-changes[1],
            maintenance=solver.upper.invalidations+solver.lower.invalidations-maintenance,
            agreement=overlap/union if union else None,
            reactivated_upper=len((next_upper-upper)&live),
            reactivated_lower=len((next_lower-lower)&live),
            upper_prediction=widths[choice.row]*(choice.row in upper),
            lower_prediction=widths[choice.row]*(choice.row in lower),
            upper_actual=max(0.,hi-next_hi),lower_actual=max(0.,next_lo-lo),
            direction=choice.direction))
        observer_seconds += perf_counter()-t
    return dict(trace=trace,seconds=perf_counter()-started-observer_seconds,
                observer_seconds=observer_seconds,oracle_lookups=solver.evaluations,
                switches=solver.upper.switches,identity=request.candidate_id,
                expansions=len(trace)-1,transitions=transitions,
                scans=solver.scan_work,influence_queries=solver.selection_influence_work,
                influence_maintenance=solver.upper.invalidations+solver.lower.invalidations)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifacts',type=Path)
    p.add_argument('baseline149',type=Path)
    p.add_argument('reference150',type=Path)
    p.add_argument('baseline150',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    prior = json.loads(args.baseline149.read_bytes())
    published = json.loads(args.baseline150.read_bytes())
    assert hashlib.sha256((args.artifacts/'ld4.npz').read_bytes()).hexdigest()==published['teacher_sha256']
    result = {name:replay.benchmark(name,args,prior[name]['cases'],published,
                                    modes=RULES,run_solver=run)
              for name in ('kuhn','lp3','ld4')}
    print(json.dumps(result,allow_nan=False,default=lambda x:x.item(),separators=(',',':')))
