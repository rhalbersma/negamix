"""Fixed 256-seat-work Leduc control. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path

import numpy as np

from local_scale_mmd import COMMON, METHODS, PERIOD, Experiment, LocalRun, start_policy
from strategic_acceleration import GameChart, PUBLISHED


def trial(chart,method,params,seed,global_scale):
    ex = Experiment(chart)
    if global_scale:
        ex.B.fill(1.)
    p = start_policy(chart,seed)
    run = LocalRun(ex,method,params,p,523+seed)
    cfr = chart.cfr(p)
    totals = None
    step = 0
    while True:
        plans = next(cfr) if params is None else chart.realization(ex.frame.decode(run.z))
        if totals is None:
            totals = [np.zeros_like(x) for x in plans]
        for total,x in zip(totals,plans):
            total += (step+1)*x
        used = 2*(step if params is None else ex.calls)
        cost = 2
        if method.startswith('probe') and step%PERIOD==0:
            cost += 4*int(method[-1])
        if used+cost>256:
            break
        if params is not None:
            run.advance(step)
        step += 1
    return dict(work=used,step=step,current=ex.exploit(plans),
                average=ex.exploit(tuple(x/((step+1)*(step+2)/2) for x in totals)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    chart = GameChart('leduc')
    chart.warmup()
    runs = []
    arms = [('cfr+','range',None,None,False)]
    for name,(eta,alpha,gamma) in [('published',PUBLISHED),('global',chart.params)]:
        arms.append((name,'range',None,(eta,eta*alpha,gamma),True))
    for method in METHODS:
        arms.extend((method,method,config,params,False) for config,params in (
            ('common-1',COMMON[0]),('common-2',COMMON[1]),('tuned',pilot['selected'][method])))
    for label,method,config,params,global_scale in arms:
        for seed in (0,42,7):
            runs.append(dict(method=label,config=config,seed=seed,
                             **trial(chart,method,params,seed,global_scale)))
    args.output.write_text(json.dumps(runs,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
