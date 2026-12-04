# SPDX-License-Identifier: BSL-1.0
"""Replay the exact independent proposal and teacher trajectory for LD6 C."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_ld6_target_sensitivity import teacher_target,ALPHA
from audit_ld6_transition import digest,restored
from calibration_state import load,verified
from nnue_loop import ClosedLoop


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage=load(args.matrix)['games']['ld6']['B']
    artifact=stage['seeds'][str(args.seed)]['artifact']
    source=verified(args.runs,artifact)
    run,_,_=restored(stage['identity']['config'],args.seed,'C',source)
    for row in map(json.loads,args.trace.read_text().splitlines()):
        t=perf_counter()
        proposal=run.read(run.current_net)
        assert digest(proposal)==row['starting_proposal_digest'],row['fit']
        before=run.state[0].copy()
        replacement=(1-ALPHA)*before+ALPHA*proposal
        movement=.5*np.abs(before-replacement).sum(1)
        pre=run.backend.exploit(before)
        post=run.backend.exploit(replacement)
        raw=run.backend.exploit(proposal)
        run.schedule_rounds+=run.cfg.batch
        teacher_target(run,run.rounds,run.state,proposal,'played')
        ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        assert run.adam_steps==row['proposal_adam_steps']
        print(json.dumps(dict(seed=args.seed,fit=row['fit'],proposal_admitted=True,
                             pre=pre,post=post,raw=raw,tv_mean=float(movement.mean()),tv_max=float(movement.max()),
                             alpha=ALPHA,seconds=perf_counter()-t),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
