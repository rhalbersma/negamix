# SPDX-License-Identifier: BSL-1.0
"""Bounded frozen fitting and proposal admission diagnostics on certified LD6."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_ld6_transition import metrics, proposal_difference, restored, split_fit, stability
from belief_bootstrap_net import policy_targets
from calibration_state import load, verified
from nnue_loop import ClosedLoop

ALPHAS = (0., 1/64, 1/16, 1/4, 1.)


def proposal_metrics(run, target):
    teacher = policy_targets(run.game,target)[run.rows]
    with torch.no_grad():
        raw = run.current_net(run.game.features).policy[run.rows].numpy()
    p = run.read(run.current_net)
    return dict(**proposal_difference(run,target,p),
                exact_proposal_milli=1000*run.backend.exploit(p),
                proposal_training_loss=float(np.mean((raw-teacher)[run.legal.numpy()]**2)))


def pretrain(cfg, seed, checkpoint):
    run, _, _ = restored(cfg,seed,'C',checkpoint)
    if run.optimizers:
        raise ValueError('expected empty proposal optimizer state')
    reference = run.state[0].copy()
    baseline = stability(run)
    out = []
    start = perf_counter()
    for fit in range(17):
        if fit in (0,1,2,4,8,16):
            out.append(dict(fits=fit,adam_steps=run.adam_steps,wall_seconds=perf_counter()-start,
                            **proposal_metrics(run,reference)))
        if fit < 16:
            ClosedLoop.fit(run,run.current_net,reference,'current')
    after = stability(run)
    for k in ('strategic','playing','playing_adam'):
        assert baseline[k] == after[k], k
    for k in ('teacher_rounds','lifetime_fits','schedule_rounds','playing_adam_steps'):
        assert baseline['clocks'][k] == after['clocks'][k], k
    return out


def admission(cfg, seed, checkpoint, threshold):
    result = {}
    for alpha in ALPHAS:
        run, _, _ = restored(cfg,seed,'C',checkpoint)
        before = run.state[0].copy()
        proposed = (1-alpha)*before+alpha*run.read(run.current_net)
        gap = proposal_difference(run,before,proposed)
        trace = split_fit(run,proposed,True)
        exact = trace['teacher_updated']
        report = trace['playing_fit']
        guard = dict(current=trace['proposal_inserted']['exact_current'] < threshold,
                     teacher_average=exact['exact_average'] < threshold,
                     deployment=max(report[k] for k in ('teacher_conditioned','autonomous_own',
                                                          'autonomous_learned')) < threshold)
        result[str(alpha)] = dict(gap=gap,trace=trace,global_exact_oracle=guard)
        del run
        gc.collect()
    run, _, _ = restored(cfg,seed,'B',checkpoint)
    control = split_fit(run,run.state[0].copy(),False)
    zero = result['0.0']['trace']
    assert zero['teacher_state']==control['teacher_state'] and zero['playing_digest']==control['playing_digest']
    return dict(points=result,b_control=control)


def exact_guard_probe(cfg,seed,checkpoint,threshold):
    run, _, _ = restored(cfg,seed,'C',checkpoint)
    reference = run.state[0].copy()
    fresh = run.read(run.current_net)
    admissible = []
    screen = {}
    for alpha in (1/256,1/512,1/1024,1/4096):
        proposal = (1-alpha)*reference+alpha*fresh
        value = run.backend.exploit(proposal)
        screen[str(alpha)] = dict(exact_current=value,current_pass=value<threshold)
        if value<threshold:
            admissible.append(alpha)
    del run
    gc.collect()
    tests = []
    for alpha in dict.fromkeys(admissible[:1]+admissible[-1:]):
        run, _, _ = restored(cfg,seed,'C',checkpoint)
        trace = split_fit(run,(1-alpha)*reference+alpha*fresh,True)
        tested = trace['playing_fit']
        tests.append(dict(alpha=alpha,trace=trace,
                          teacher_average_pass=trace['teacher_updated']['exact_average']<threshold,
                          deployment_pass=max(tested[k] for k in ('teacher_conditioned','autonomous_own',
                                                                  'autonomous_learned'))<threshold))
        if tests[-1]['teacher_average_pass'] and tests[-1]['deployment_pass']:
            break
        del run
        gc.collect()
    return dict(screen=screen,tests=tests)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('--track',choices=('pretrain','admission','guard'),required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = load(args.matrix)['games']['ld6']['B']
    assert record['status']=='Certified'
    cfg = record['identity']['config']
    threshold = record['identity']['threshold']
    for seed in ('0','42'):
        source = record['seeds'][seed]['artifact']
        checkpoint = verified(args.runs,source)
        start = perf_counter()
        if args.track=='pretrain':
            data = pretrain(cfg,int(seed),checkpoint)
        elif args.track=='admission':
            data = admission(cfg,int(seed),checkpoint,threshold)
        else:
            data = exact_guard_probe(cfg,int(seed),checkpoint,threshold)
        verified(args.runs,source)
        print(json.dumps(dict(seed=int(seed),source=source,threshold=threshold,
                              elapsed=perf_counter()-start,results=data),allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
