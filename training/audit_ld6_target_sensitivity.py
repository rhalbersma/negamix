# SPDX-License-Identifier: BSL-1.0
"""Read-only comparison of B and tiny-admission C fit targets on LD6."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_ld6_transition import restored
from audit_ld6_replacement_trace import teacher_step
from calibration_state import load, verified
from nnue_loop import snapshot_targets

ALPHA=1/4096


def teacher_target(run,start,saved,proposal,mode):
    run.state=tuple(a.copy() for a in saved)
    run.rounds=start
    internal=run.state[0].copy()
    replacement=(1-ALPHA)*internal+ALPHA*proposal
    if mode=='played':
        run.state[0][:]=replacement
    shadow=replacement.copy() if mode=='shadow' else None
    for clock in range(start+1,start+run.cfg.batch+1):
        teacher_step(run,clock,internal,shadow)
    return snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)


def compare_targets(game,base,other):
    tv=.5*np.abs(base.policy_target-other.policy_target).sum(-1)
    range_tv=.5*np.abs(base.ranges-other.ranges).sum(-1)
    joint_tv=.5*np.abs(base.joint-other.joint).sum((1,2))
    min_reach=np.exp(base.log_reach[game.row_obs,game.seat[game.row_obs],game.row_rank])
    far=np.argsort(tv)[-8:][::-1]
    overlap=base.value_mask & other.value_mask
    value=np.abs(other.values-base.values)[overlap]
    prior_active=base.policy_target > 0
    new_active=other.policy_target > 0
    root_mass=game.posterior(game.inputs(base.sigma))[1]
    obs=int(joint_tv.argmax())
    return dict(policy_tv_mean=float(tv.mean()),policy_tv_max=float(tv.max()),
                strategy_support_additions=int(np.count_nonzero(new_active & ~prior_active)),
                strategy_support_losses=int(np.count_nonzero(prior_active & ~new_active)),
                max_range_tv=float(range_tv.max()),range_mask_changes=int(np.count_nonzero(base.range_defined!=other.range_defined)),
                value_mask_changes=int(np.count_nonzero(base.value_mask!=other.value_mask)),value_common_rmse=float(np.sqrt((value*value).mean())),
                value_common_max=float(value.max()),max_joint_tv=float(joint_tv[obs]),max_joint_tv_obs=obs,
                reference_public_mass_at_max_joint_tv=float(root_mass[obs]),
                root_mass_weighted_joint_tv=float(np.average(joint_tv,weights=root_mass)),
                possible_mask_changes=int(np.count_nonzero(base.possible!=other.possible)),
                worst_rows=[dict(row=int(i),obs_rank=game.game.groups[i].tolist(),tv=float(tv[i]),
                                 reference_own_reach=float(min_reach[i])) for i in far])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    certified=load(args.matrix)['games']['ld6']['B']
    assert certified['status']=='Certified'
    for seed in ('0','42'):
        evidence=certified['seeds'][seed]['artifact']
        checkpoint=verified(args.runs,evidence)
        run,_,_=restored(certified['identity']['config'],int(seed),'C',checkpoint)
        original=tuple(a.copy() for a in run.state)
        clock=run.rounds
        proposed=run.read(run.current_net)
        baseline=teacher_target(run,clock,original,proposed,'exact')
        comparisons={}
        for mode in ('played','shadow'):
            target=teacher_target(run,clock,original,proposed,mode)
            comparisons[mode]=compare_targets(run.game,baseline,target)
        verified(args.runs,evidence)
        print(json.dumps(dict(seed=int(seed),alpha=ALPHA,rounds=run.cfg.batch,results=comparisons),
                         allow_nan=False),flush=True)


if __name__=='__main__':
    main()
