# SPDX-License-Identifier: BSL-1.0
"""Read-only, trusted LD4 checkpoints: value residuals versus pooled CBVs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from incremental_strategic_dp import Graph, initialise
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, Targets, action_values, deployed_policy_log, snapshot_targets
from verify_strategic_proposals import TOL, SequenceBR, best_responses, forward


@torch.no_grad()
def audit(path):
    raw = path.read_bytes()
    with gzip.open(path,'rb') as source:
        saved = torch.load(source,map_location='cpu',weights_only=False)
    cfg = Experiment(**saved['cfg'])
    if cfg.game != 'ld4':
        raise ValueError('This fixture is pinned to the archived W64 LD4 architecture')
    run, _ = make_run('ld4',cfg.seed,(256,64),'negamix','equal',cfg)
    run.state = saved['state']
    run.game = LD6Benchmark('ld4')
    run.setup = type(run.setup)(**saved['setup'])
    game = run.game
    net_state = saved['playing']
    width,accumulator2 = net_state['shared.weight'].shape
    run.playing = NegamixNNUE(len(game.features.vocabulary),game.channels,game.width,
                              accumulator=accumulator2//2,width=width,
                              joint_input=run.setup.belief_input=='joint',
                              independent_chance=getattr(game,'independent_chance',False)).double()
    run.playing.load_state_dict(net_state)
    run.playing.eval()
    game = run.game
    snapshot = snapshot_targets(game,run.snapshot_policy(),run.setup.tremble,run.setup)
    _,raw_play = deployed_policy_log(game,run.playing,'learned',run.setup,values=snapshot.action_values)
    own_q = (snapshot.action_values if run.setup.q_source=='oracle' else
             action_values(game,np.exp(raw_play['log_policy_rows'])))
    own,_ = deployed_policy_log(game,run.playing,'own',run.setup,values=own_q)
    learned,_ = deployed_policy_log(game,run.playing,'learned',run.setup,values=own_q)
    contexts = {}
    for label,ref,ranges in (('teacher',snapshot,torch.from_numpy(snapshot.ranges)),
                            ('own',Targets(game,own),None),
                            ('learned',Targets(game,learned),None)):
        if label == 'own':
            ranges = torch.from_numpy(ref.ranges)
        tensors = ref.tensors(game)
        prediction = run.playing(game.features,tensors['compatibility'],tensors['type_mask'],
                                tensors['legal'],ranges)['values'].numpy()
        reach = forward(ref.sigma,game.tree)
        records = []
        br = best_responses(ref.sigma,game.tree)
        for seat in (0,1):
            engine = SequenceBR(game.game,seat)
            graph = Graph.from_engine(engine)
            v,_,continuation,_ = initialise(engine.coefficients(ref.sigma),graph.rows)
            assert abs(v[0]-br[seat])<=TOL
            ids = np.flatnonzero(game.game.seats==seat)
            histories = (game.tree[1]==seat)
            masses = np.bincount(game.tree[2][histories],
                                weights=(game.tree[3]*reach[:,1-seat])[histories],
                                minlength=len(game.row_obs))
            for i,j in enumerate(ids):
                obs,hand = game.row_obs[j],game.row_rank[j]
                mass = masses[j]
                assert abs(mass-ref.cf_mass[obs,seat,hand])<=TOL
                value = ref.values[obs,seat,hand]
                pred = prediction[obs,seat,hand]
                cfv = ref.cfv[obs,seat,hand]
                records.append(dict(row=int(j),observation=int(obs),type=int(hand),seat=seat,
                     counterfactual_mass=float(mass),predicted_conditional=float(pred),
                     profile_conditional=float(value),profile_cfv=float(cfv),
                     predicted_cfv=float(mass*pred),best_response_cfv=float(continuation[i])))
        contexts[label] = dict(rows=records,br=br.tolist())
    return dict(sha256=hashlib.sha256(raw).hexdigest(),checkpoint=path.name,seed=cfg.seed,
                fits=saved.get('fits_done'),contexts=contexts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',nargs='+',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps([audit(path) for path in args.checkpoints],allow_nan=False))
