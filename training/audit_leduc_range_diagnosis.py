# SPDX-License-Identifier: BSL-1.0
"""Exact own-range vs teacher-range row grafts for saved LP3 checkpoints."""
import argparse
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from audit_ld6_residual_factorial import deployed
from audit_ld6_residual_routes import response
from calibration_state import load
from generic_neural_tree import forward
from nnue_loop import Targets
from audit_leduc_priority import cfg_for,phase_snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('evidence',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--fit',type=int,default=32)
    args=parser.parse_args()
    torch.set_num_threads(1)
    reference=load(args.matrix)['games']['lp3']['B']
    row=next(x for x in map(json.loads,args.evidence.read_text().splitlines()) if x.get('fit')==args.fit)
    artifact=row['checkpoint']
    t=perf_counter()
    resp=json.loads(subprocess.check_output(['gh','api',f"repos/rhalbersma/negamix/git/blobs/{artifact['blob']}"]))
    data=base64.b64decode(resp['content'])
    assert hashlib.sha256(data).hexdigest()==artifact['sha256']
    run,setup=cfg_for(reference['identity'],args.seed)
    run.setup=run.fitter.setup=replace(setup,phase='B')
    fd=os.memfd_create('leduc-projection-diagnostic')
    try:
        with os.fdopen(os.dup(fd),'wb') as stream:
            stream.write(data)
        run.restore(Path(f'/proc/self/fd/{fd}'))
    finally:
        os.close(fd)
    game=run.game
    teacher=phase_snapshot(run)
    own=deployed(run,teacher,'own')
    snapshot=deployed(run,teacher,'snapshot')
    exact=run.backend.exploit
    baseline=exact(own)
    counterfactual=exact(snapshot)
    assert abs(baseline-row['autonomous_own'])<1e-12
    assert abs(counterfactual-row['teacher_conditioned'])<1e-12
    own_target=Targets(game,own)
    joint_tv=.5*np.abs(teacher.joint-own_target.joint).sum((1,2))
    _,owner,info,chance,_,_,_,_,counts,seats,_=game.tree
    receipt=np.zeros(len(counts))
    for seat in (0,1):
        p,_=response(own,game.tree,seat)
        reach=forward(p,game.tree)
        branch=owner==1-seat
        np.add.at(receipt,info[branch],chance[branch]*reach[branch,seat])
    substitutions=[]
    for o in np.unique(game.row_obs):
        rows=game.row_obs==o
        test=own.copy()
        test[rows]=snapshot[rows]
        values=exact(test)
        substitutions.append(dict(obs=int(o),single_gain=baseline-values,posterior_tv=float(joint_tv[o]),
                                  policy_tv_max=float((.5*np.abs(test[rows]-own[rows]).sum(1)).max()),
                                  br_opponent_cf_mass=float(receipt[rows].sum())))
    patched=own.copy()
    ranked=sorted(substitutions,key=lambda row:(-row['single_gain'],row['obs']))
    cumulative=[]
    for rec in ranked[:16]:
        o=rec['obs']
        rows=game.row_obs==o
        patched[rows]=snapshot[rows]
        cumulative.append(dict(obs=o,score=exact(patched)))
    print(json.dumps(dict(seed=args.seed,fit=args.fit,checkpoint=artifact,own=baseline,teacher_conditioned=counterfactual,
                          counted_scores=len(substitutions)+len(cumulative)+2,seconds=perf_counter()-t,
                          single=ranked,cumulative=cumulative),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
