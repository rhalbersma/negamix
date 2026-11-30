"""Local state and continuation recovery controls. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from kuhn_ladder import OWNERS, tree
from local_scale_mmd import Experiment, LocalRun, scale_init, start_policy
from strategic_acceleration import GameChart

DISRUPT = 2200
APPROX_STEPS = 24
HORIZON = 5200
GATE = 1e-6


def selected_rows(chart):
    if chart.name=='perturbed':
        return np.array([0])
    return np.array([0,2])


def approximate_force(ex, z, rows):
    p = ex.frame.decode(z)
    exact = ex.raw_force(p)
    if ex.chart.name=='perturbed':
        rounded = np.round(4*ex.A)/4
        exact[0] = rounded@p[1]
    else:
        continuation = p.copy()
        continuation[3:] = ex.chart.neutral[3:]
        exact[rows] = ex.raw_force(continuation)[rows]
    return ex.frame.project(exact)


def local_trace(chart,method,params,seed,control):
    ex = Experiment(chart)
    state = LocalRun(ex,method,params,start_policy(chart,seed),seed+523)
    rows = selected_rows(chart)
    coordinates = np.isin(ex.frame.rows,rows)
    blue = ex.frame.encode(chart.neutral)
    scores = np.empty(HORIZON+1)
    approximate_work = 0
    for t in range(len(scores)):
        if t==DISRUPT:
            if control in ('statistics','complete') and state.r is not None:
                state.r[rows] = scale_init(method,ex.B)[rows]
            if control=='magnet':
                state.m[coordinates] = state.z[coordinates]
            if control=='complete':
                state.z[coordinates] = blue[coordinates]
                state.m[coordinates] = blue[coordinates]
        scores[t] = ex.exploit(chart.realization(ex.frame.decode(state.z)))
        if t<HORIZON:
            field = None
            if control=='approximate' and DISRUPT<=t<DISRUPT+APPROX_STEPS:
                def field(z):
                    nonlocal approximate_work
                    approximate_work += int(chart.name=='kuhn')
                    return approximate_force(ex,z,rows)
            state.advance(t,field)
    return scores,ex.calls,state.probe_calls,approximate_work


def cfr_trace(chart,seed,control):
    rows = selected_rows(chart)
    p = start_policy(chart,seed)
    regret = np.zeros_like(p)
    scores = np.empty(HORIZON+1)
    approximate_work = 0
    for t in range(len(scores)):
        if t==DISRUPT and control in ('regrets','complete'):
            regret[rows] = 0.
            if control=='complete':
                p[rows] = chart.neutral[rows]
        scores[t] = chart.exploit(chart.realization(p))
        if t==HORIZON:
            break
        approximate = control=='approximate' and DISRUPT<=t<DISRUPT+APPROX_STEPS
        for seat in (0,1):
            if chart.name=='perturbed':
                matrix = chart.matrix if seat==0 else -chart.matrix.T
                if seat==0 and approximate:
                    matrix = np.round(4*matrix)/4
                g = (matrix@p[1-seat])[None,:]
                which = [seat]
            else:
                g_all = tree(p[:,1].reshape(4,3))[0].reshape(p.shape)
                if approximate and seat==0:
                    future = p.copy()
                    future[3:] = chart.neutral[3:]
                    g_all[rows] = tree(future[:,1].reshape(4,3))[0].reshape(p.shape)[rows]
                    approximate_work += 1
                which = np.flatnonzero(np.repeat(OWNERS,3)==seat)
                g = g_all[which]
            regret[which] = np.maximum(0.,regret[which]+g-(p[which]*g).sum(axis=1,keepdims=True))
            mass = regret[which].sum(axis=1,keepdims=True)
            p[which] = np.divide(regret[which],mass,out=chart.neutral[which].copy(),where=mass>0)
    return scores,2*HORIZON+approximate_work,0,approximate_work


def summarize(scores,base,control,work,derivatives,extra):
    restored = DISRUPT+(APPROX_STEPS if control=='approximate' else 0)
    level = max(GATE,1.1*float(np.median(base[DISRUPT-100:DISRUPT])))
    violation = np.flatnonzero(scores[restored:]>level)
    last = int(violation[-1])+1 if len(violation) else 0
    recovered = last if restored+last+99<len(scores) else None
    return dict(before=float(scores[DISRUPT-1]),post_peak=float(scores[DISRUPT:DISRUPT+200].max()),
                excess_peak=float((scores-base)[DISRUPT:DISRUPT+200].max()),
                final=float(scores[-1]),final_excess=float(scores[-1]-base[-1]),
                retained_progress=float(1-scores[-1]/max(scores[0],GATE)),
                updates_after_restore=recovered,recovery_threshold=level,
                passes=work,derivative_passes=derivatives,additional_approximate_work=extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    source = json.loads(args.benchmark.read_text())
    name = source['game']
    if name not in ('perturbed','kuhn'):
        raise ValueError('Recovery controls use the qualifying small-game variants.')
    chart = GameChart(name)
    chart.warmup()
    seeds = sorted({r['seed'] for r in source['runs']})
    chosen = {}
    for r in source['runs']:
        peers = [other for other in source['runs'] if (other['method'],other['config'])==
                 (r['method'],r['config'])]
        if any(row['gate'] is None for row in peers):
            continue
        cutoff = max(row['gate_confirmed'] for row in peers)
        info = (cutoff,r['config'],r['params'])
        if r['method'] not in chosen or info<chosen[r['method']]:
            chosen[r['method']] = info
    args.output.mkdir(parents=True,exist_ok=False)
    summary = []
    with gzip.open(args.output/'curves.csv.gz','wt',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['game','method','seed','intervention','step','exploitability','uninterrupted'])
        for name,config in [*chosen.items(),('cfr+',None)]:
            for seed in seeds:
                if name=='cfr+':
                    evaluate = lambda control: cfr_trace(chart,seed,control)
                    controls = ('regrets','complete','approximate')
                else:
                    evaluate = lambda control: local_trace(chart,name,config[2],seed,control)
                    controls = ('magnet','complete','approximate')
                    if name!='range':
                        controls = ('statistics',*controls)
                base,*_ = evaluate('uninterrupted')
                for control in controls:
                    scores,work,derivatives,extra = evaluate(control)
                    report = summarize(scores,base,control,work,derivatives,extra)
                    summary.append(dict(method=name,seed=seed,control=control,**report))
                    for t in np.unique(np.r_[0,DISRUPT-1,DISRUPT,DISRUPT+1,DISRUPT+24,
                                           np.arange(DISRUPT,HORIZON+1,100),HORIZON]):
                        writer.writerow([chart.name,name,seed,control,t,scores[t],base[t]])
    (args.output/'summary.json').write_text(json.dumps(dict(
        game=chart.name,disruption_step=DISRUPT,temporary_updates=APPROX_STEPS,
        horizon=HORIZON,selected=chosen,runs=summary),separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
