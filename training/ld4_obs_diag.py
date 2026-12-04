# SPDX-License-Identifier: BSL-1.0
"""Per-public-state teacher-substitution gains of an LD4 checkpoint in each deployment context."""
import json, sys
from pathlib import Path
import numpy as np, torch
from generic_neural_tree import forward
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, action_values, deployed_policy_log, snapshot_targets

def main(path, seed, top=5):
    torch.set_num_threads(1)
    run,_ = make_run('ld4',seed,(256,64),'negamix','equal',Experiment('ld4',seed,'sparse',128,adam='persistent'))
    saved = run.restore(Path(path),fork=True)
    run.setup = run.fitter.setup = type(run.setup)(**saved['setup'])
    game = run.game
    snap = snapshot_targets(game,run.snapshot_policy(),run.setup.tremble,run.setup)
    ranges = torch.from_numpy(snap.ranges)
    _,raw = deployed_policy_log(game,run.playing,'learned',run.setup,values=snap.action_values)
    own_q = action_values(game,np.exp(raw['log_policy_rows']))
    reach = forward(snap.sigma,game.tree)
    _, actor, info, chance, *_ = game.tree
    d = actor>=0
    mass = np.bincount(info[d],weights=(chance*reach[:,0]*reach[:,1])[d],minlength=len(game.row_obs))
    out = {}
    for mode,q in (('snapshot',snap.action_values),('own',own_q),('learned',own_q)):
        strat,_ = deployed_policy_log(game,run.playing,mode,run.setup,ranges,values=q)
        base = run.backend.exploit(strat)
        rows = []
        for obs,pth in enumerate(game.rules.public):
            sel = game.row_obs==obs
            if not sel.any(): continue
            h = strat.copy(); h[sel] = snap.sigma[sel]
            rows.append((float((base-run.backend.exploit(h))*1000), obs, [b-1 for b in pth], float(mass[sel].sum())))
        rows.sort(reverse=True)
        out[mode] = dict(milli=base*1000, top=rows[:top])
        print(json.dumps(dict(path=str(path),seed=seed,mode=mode,milli=base*1000,top=rows[:top])),flush=True)
    return out

if __name__=='__main__':
    main(sys.argv[1], int(sys.argv[2]))
