# SPDX-License-Identifier: BSL-1.0
"""Read-only Phase B transition diagnostic."""
from dataclasses import replace
import json, os
from pathlib import Path
import numpy as np
import torch
from repair_ld4_a import Ref, deployment, OBS
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, snapshot_targets

torch.set_num_threads(1)
root=Path(os.environ['LD_LATE'])
for seed in (0,42):
    cfg=Experiment('ld4',seed,'sparse',128,adam='persistent')
    run,base=make_run('ld4',seed,(256,64),'negamix','equal',cfg)
    cold=tuple(x.copy() for x in run.state)
    run.setup=run.fitter.setup=replace(base,phase='B')
    run.restore(root/'A'/str(seed)/'resume.pt.gz',fork=True)
    ref=Ref(run.game)
    rows=ref.rows[(0,)]
    before=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    run.state,run.rounds=cold,0
    run.backend.advance(run.state,0,17)
    after=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    for label,snap in [('A-exit',before),('B-first-teacher-batch-before-fit',after)]:
        deploy,_=deployment(run,snap,ref)
        own=ref.audit_posterior(deploy['autonomous_own'][0])
        teacher=ref.audit_posterior(snap.sigma)
        print(json.dumps(dict(seed=seed,point=label,teacher=ref.evaluate(snap.sigma)[1],
            exact={k:v[3] for k,v in deploy.items()},teacher_range=teacher['ranges'].tolist(),
            own_range=own['ranges'].tolist(),posterior_tv=float(.5*np.abs(teacher['joint']-own['joint']).sum()),
            sensitivity=(.5*np.abs(deploy['teacher_conditioned'][1][rows]-
                        deploy['autonomous_own'][1][rows]).sum(1)).tolist(),
            policy_target_drift=(.5*np.abs(snap.policy_target[rows]-before.policy_target[rows]).sum(1)).tolist())))
