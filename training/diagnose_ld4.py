# SPDX-License-Identifier: BSL-1.0
"""Locate exploitability in a stopped LD4 calibration phase."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch

from calibration_state import load, verified
from generic_neural_tree import forward
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, action_values, deployed_policy_log, snapshot_targets


def diagnose(root, phase, seed):
    record = load(root/phase/'result.json')
    checkpoint = verified(root,record['seeds'][str(seed)]['checkpoint'])
    cfg = Experiment('ld4',seed,'sparse',128,adam='persistent')
    run,_ = make_run('ld4',seed,(256,64),'negamix','equal',cfg)
    if (checkpoint.parent/'rejected-candidate.pt.gz').is_file():
        checkpoint = checkpoint.parent/'rejected-candidate.pt.gz'
    saved = run.restore(checkpoint,fork=True)
    run.setup = run.fitter.setup = type(run.setup)(**saved['setup'])
    game = run.game
    snapshot = snapshot_targets(game,run.snapshot_policy(),run.setup.tremble,run.setup)
    ranges = torch.from_numpy(snapshot.ranges)
    teacher_q = snapshot.action_values
    _,raw = deployed_policy_log(game,run.playing,'learned',run.setup,values=teacher_q)
    own_q = action_values(game,np.exp(raw['log_policy_rows']))
    reach = forward(snapshot.sigma,game.tree)
    _, actor, info, chance, *_ = game.tree
    decision = actor>=0
    mass = np.bincount(info[decision],weights=(chance*reach[:,0]*reach[:,1])[decision],
                       minlength=len(game.row_obs))
    for mode,q in (('snapshot',teacher_q),('own',own_q),('learned',own_q)):
        strategy,_ = deployed_policy_log(game,run.playing,mode,run.setup,ranges,values=q)
        base = run.backend.exploit(strategy)
        for label,select in (
            ('opening',game.row_obs==0),
            ('low-reach',mass<1e-4),
            ('other-reach',mass>=1e-4),
        ):
            hybrid = strategy.copy()
            hybrid[select] = snapshot.sigma[select]
            gain = base-run.backend.exploit(hybrid)
            print(json.dumps(dict(seed=seed,phase=phase,mode=mode,group=label,rows=int(select.sum()),
                                  exploitability_milli=base*1000,substitution_gain_milli=gain*1000,
                                  teacher_reach=float(mass[select].sum())),allow_nan=False))
        if mode=='own' and base>=.001:
            left,right,_ = game.posterior_factors(game.inputs(strategy))
            teacher_left,teacher_right,_ = game.posterior_factors(game.inputs(snapshot.sigma))
            network_override,_ = deployed_policy_log(game,run.playing,'snapshot',run.setup,ranges,values=q)
            witnesses = []
            for obs,path in enumerate(game.rules.public):
                select = game.row_obs==obs
                hybrid = strategy.copy()
                hybrid[select] = snapshot.sigma[select]
                gain = base-run.backend.exploit(hybrid)
                hybrid[select] = network_override[select]
                override_gain = base-run.backend.exploit(hybrid)
                tv = .5*np.abs(np.outer(left[obs],right[obs])-
                               np.outer(teacher_left[obs],teacher_right[obs])).sum()
                witnesses.append(dict(seed=seed,phase=phase,mode=mode,observation=obs,
                                      bids_zero_based=[bid-1 for bid in path],
                                      substitution_gain_milli=gain*1000,posterior_tv=float(tv),
                                      same_network_teacher_range_gain_milli=override_gain*1000,
                                      teacher_reach=float(mass[select].sum())))
            for row in sorted(witnesses,key=lambda row:row['substitution_gain_milli'],reverse=True)[:3]:
                print(json.dumps(row,allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('phase',choices=tuple('ABCDE'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in (0,42):
        diagnose(args.output,args.phase,seed)


if __name__=='__main__':
    main()
