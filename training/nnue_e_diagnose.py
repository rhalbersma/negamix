# SPDX-License-Identifier: BSL-1.0
"""Phase-E diagnostics on a checkpoint: convention checks and the public path into rare off-path states.

1. Conventions (asserted on a copy that performs one further batch):
   * the behaviour PDCFR+ consumes at the batch boundary is the policy head under learned beliefs, untrembled;
   * every deployment is the tremble (1 - eps) pi + eps uniform of the policy head's untrembled output;
   * belief and value supervision use the trembled post-batch snapshot; policy supervision its untrembled rows.
2. Paths: for each requested public state, every ancestor decision of the player who can deviate into it, with
   the target's probability (the snapshot policy, untrembled), the network's untrembled policy in the learned and
   own-strategy contexts, the trembled deployment and the resulting log-reach error per type.
"""

from argparse import ArgumentParser
import copy
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from closed_loop_cfr import Experiment
from nnue_loop import NNUELoop, Setup, deployed_policy, snapshot_targets, tremble


def load(path):
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    run = NNUELoop(Experiment(**data['cfg']), Setup(**data['setup']))
    run.restore(path)
    return run


def conventions(run):
    run = copy.deepcopy(run)
    game, eps = run.game, run.setup.tremble
    expected_behaviour = deployed_policy(game, run.playing, 'learned')[0]
    seen = []
    advance = run.backend.advance

    def spy(state, *args, **kw):
        seen.append(state[0].copy())
        return advance(state, *args, **kw)

    run.backend.advance = spy
    run.update()
    legal = game.legal[game.row_obs][:, :expected_behaviour.shape[1]]
    checks = dict(
        behaviour_is_untrembled_learned_head=bool(np.array_equal(seen[0], expected_behaviour)),
        behaviour_min_legal_probability=float(seen[0][legal].min()),
        tremble_floor=eps/legal.sum(1).max())
    head = deployed_policy(game, run.playing, 'learned')[0]
    deployed = deployed_policy(game, run.playing, 'learned', eps=eps)[0]
    checks['deployment_is_trembled_head'] = bool(np.allclose(deployed, tremble(game, head, eps), rtol=0, atol=1e-15))
    snap = run.snapshot
    target = run.snapshot_policy()
    checks['policy_target_is_untrembled_snapshot'] = bool(np.array_equal(snap.policy_target, target))
    checks['belief_value_targets_use_trembled_snapshot'] = bool(np.array_equal(snap.sigma, tremble(game, target, eps)))
    ref = snapshot_targets(game, target, eps)
    checks['joint_matches_trembled_posterior'] = bool(np.array_equal(snap.joint, ref.joint))
    checks['values_match_trembled_values'] = bool(np.array_equal(snap.values, ref.values))
    checks['snapshot_kind'] = run.setup.target_kind()
    return checks


def ancestors(game, obs):
    chain = []
    while game.parent[obs, 0] >= 0:
        prev, action = game.parent[obs]
        chain.append((int(prev), int(action)))
        obs = prev
    return chain[::-1]


def paths(run, observations):
    game, eps = run.game, run.setup.tremble
    target = run.snapshot_policy()
    snap = snapshot_targets(game, target, eps)
    learned_head = deployed_policy(game, run.playing, 'learned')[0]
    own_deployed, _ = deployed_policy(game, run.playing, 'own', snap.tensors(game)['ranges'], eps)
    legal = game.legal[game.row_obs][:, :target.shape[1]]
    own_head = (own_deployed - eps*legal/legal.sum(1, keepdims=True))/(1 - eps)
    index = {(int(o), int(k)): i for i, (o, k) in enumerate(zip(game.row_obs, game.row_rank))}
    out = {}
    for obs in observations:
        deviator = 1 - int(game.seat[obs])
        steps = []
        for prev, action in ancestors(game, obs):
            if game.seat[prev] != deviator:
                continue
            rows = [index[(prev, k)] for k in range(game.channels) if (prev, k) in index]
            pick = lambda p: [float(p[i, action]) for i in rows]
            t, lh, oh = pick(target), pick(learned_head), pick(own_head)
            dep_t = [(1 - eps)*x + eps/legal[i].sum() for x, i in zip(t, rows)]
            dep_o = [(1 - eps)*x + eps/legal[i].sum() for x, i in zip(oh, rows)]
            steps.append(dict(observation=prev, action=action, target=t, head_learned=lh, head_own=oh,
                              deployed_target=dep_t, deployed_own=dep_o,
                              log_ratio_own=[float(np.log(b/a)) for a, b in zip(dep_t, dep_o)]))
        total = np.sum([s['log_ratio_own'] for s in steps], axis=0).tolist() if steps else []
        out[int(obs)] = dict(deviating_seat=deviator, steps=steps, log_reach_error_own=total)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--observations', type=int, nargs='+', default=[50, 53, 87, 19])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for path in args.checkpoints:
        run = load(path)
        entry = dict(conventions=conventions(run) if run.setup.phase == 'E' else None,
                     paths=paths(run, args.observations))
        report[str(path)] = entry
        print(path)
        if entry['conventions']:
            print('  conventions', entry['conventions'])
        for obs, info in entry['paths'].items():
            print('  obs %d (deviator seat %d) log-reach error own %s' % (
                obs, info['deviating_seat'], np.round(info['log_reach_error_own'], 2).tolist()))
            for st in info['steps']:
                print('    at obs %3d action %d  target %s  head(learned) %s  head(own) %s' % (
                    st['observation'], st['action'], ['%.1e' % x for x in st['target']],
                    ['%.1e' % x for x in st['head_learned']], ['%.1e' % x for x in st['head_own']]))
    args.output.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
