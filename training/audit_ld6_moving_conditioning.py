# SPDX-License-Identifier: BSL-1.0
"""Bounded moving-teacher continuation of the LD6 tiny-Played diagnostic."""
import argparse
from pathlib import Path
import random
from time import perf_counter
import json

import numpy as np
import torch

from audit_ld6_target_sensitivity import ALPHA, teacher_target
from audit_ld6_transition import digest,metrics,optimizers,restored
from calibration_state import load, verified
from nnue_loop import ClosedLoop
from audit_ld6_belief_conditioning import mass, route


def repeat(args, stage, seed, source, expected, treatment):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    run,_,_=restored(stage['identity']['config'],seed,'C',source)
    initial_round=run.rounds
    initial_adam=run.fitter.adam_steps
    states=tuple(x.copy() for x in run.state)
    initial_proposal=run.read(run.current_net)
    b=teacher_target(run,initial_round,states,initial_proposal,'exact')
    denominator=float(mass(run.game,b).sum())
    run.state=tuple(x.copy() for x in states)
    run.rounds=initial_round
    for fit in range(1,4):
        t0=perf_counter()
        round0=run.rounds
        run.fits_done+=1
        run.schedule_rounds+=run.cfg.batch
        proposal=run.read(run.current_net)
        snapshot=teacher_target(run,round0,run.state,proposal,'played')
        if fit==1:
            assert [digest(x) for x in run.state]==expected['teacher_state']
        ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        target=snapshot.tensors(run.game)
        fitter=run.fitter
        original,handle=route(fitter,treatment,mass(run.game,snapshot),denominator,1.)
        assert handle is None
        try:
            run.last_update=fitter.fit(target,run.schedule_rounds,128)
        finally:
            fitter.losses=original
        run.snapshot=snapshot
        score=metrics(run)
        print(json.dumps(dict(seed=seed,treatment=treatment,alpha=ALPHA,fit=fit,elapsed_s=perf_counter()-t0,
                              deployment=score,cumulative_strategic_rounds=run.rounds-initial_round,
                              cumulative_playing_adam=fitter.adam_steps-initial_adam,
                              proposal_adam_steps=run.adam_steps,playing_digest=digest(run.playing.state_dict()),
                              playing_adam_digest=digest(optimizers(run)['playing'])),allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('guard',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage=load(args.matrix)['games']['ld6']['B']
    seed=args.seed
    item=stage['seeds'][str(seed)]['artifact']
    source=verified(args.runs,item)
    guard={r['seed']:r for r in map(json.loads,args.guard.read_text().splitlines())}
    test=next(row for row in guard[seed]['results']['tests'] if row['alpha']==ALPHA)
    for recipe in ('original','mass'):
        repeat(args,stage,seed,source,test['trace'],recipe)
    verified(args.runs,item)


if __name__=='__main__':
    main()
