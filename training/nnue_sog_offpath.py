# SPDX-License-Identifier: BSL-1.0
"""Independent best-response-continuation diagnostics for frozen NNUE checkpoints."""
import argparse
import gzip
import json
from pathlib import Path

from numba import njit
import numpy as np
import torch

from generic_neural_tree import best_responses, forward
from nnue_loop import Experiment, NNUELoop, Setup, deployed_policy, deployed_policy_log, snapshot_targets
from perturbation import action_values


@njit
def deviation_scores(p, tree):
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reaches = forward(p, tree)
    scores = np.zeros((len(counts), width))
    values = np.zeros(2)
    for seat in range(2):
        for h in range(len(owners)):
            if owners[h] != -1:
                continue
            row, action = seq[seat, h]
            value = (1 - 2*seat)*chance[h]*reaches[h, 1-seat]*payoff[h]
            if row < 0:
                values[seat] += value
            else:
                scores[row, action] += value
        for row in range(len(counts) - 1, -1, -1):
            if seats[row] != seat:
                continue
            value = np.max(scores[row, :counts[row]])
            ancestor, action = parent[row]
            if ancestor < 0:
                values[seat] += value
            else:
                scores[ancestor, action] += value
    return values, scores


def analyze(run, p):
    game = run.game
    tree = game.tree
    values, scores = deviation_scores(p, tree)
    np.testing.assert_allclose(values, best_responses(p, tree), atol=1e-12, rtol=1e-12)
    target = game.targets(p)
    ids = game.row_obs, game.seat[game.row_obs], game.row_rank
    mass = target.opponent_mass[ids]
    reach = game.inputs(p)[ids]
    rare = (reach <= np.quantile(reach, .1)) & (mass > 0)
    legal = np.arange(p.shape[1])[None, :] < tree[-3][:, None]
    gap = np.where(legal, scores, -np.inf).max(axis=1) - (p*scores).sum(axis=1)
    conditional = np.divide(gap, mass, out=np.zeros_like(gap), where=mass > 0)
    labels = sorted(np.flatnonzero(rare), key=lambda r: -conditional[r])[:8]
    return dict(exploitability=float(values.mean()), response_values=values.tolist(),
                rare_threshold=float(np.quantile(reach, .1)), rare_count=int(rare.sum()),
                worst_rare=[dict(row=int(r), observation=int(ids[0][r]), seat=int(ids[1][r]),
                                 type=int(ids[2][r]), own_reach=float(reach[r]), cf_mass=float(mass[r]),
                                 cf_deviation_gain=float(gap[r]), conditional_deviation_gain=float(conditional[r]))
                            for r in labels])


@torch.no_grad()
def checkpoint(path):
    with gzip.open(path, 'rb') as stream:
        saved = torch.load(stream, weights_only=False)
    progress = saved['progress']
    game, setup = progress['game'], Setup(**saved['setup'])
    run = NNUELoop(Experiment(**saved['cfg']), setup)
    run.state = saved['state']
    run.playing.load_state_dict(saved['playing'])
    snapshot = snapshot_targets(run.game, run.snapshot_policy(), setup.tremble, setup)
    exact = progress['arm'] in ('sog-pv', 'policy')
    _, learned = deployed_policy_log(run.game, run.playing, 'learned', setup, values=snapshot.action_values)
    auto = action_values(run.game, np.exp(learned['log_policy_rows']))
    own = action_values(run.game, deployed_policy(run.game, run.playing, 'own')[0]) if exact else auto
    modes = {'own': own, 'learned': auto, 'snapshot': snapshot.action_values}
    contexts = {}
    for mode, value in modes.items():
        p, _ = deployed_policy_log(run.game, run.playing, mode, setup, torch.from_numpy(snapshot.ranges), value)
        contexts[mode] = analyze(run, p)
        np.testing.assert_allclose(contexts[mode]['exploitability'], progress[f'deployed_{mode}'],
                                   atol=1e-12, rtol=1e-12)
    return dict(game=game, seed=progress['seed'], arm=progress['arm'], formulation=progress['formulation'],
                phase=setup.phase, contexts=contexts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.paths:
        print(json.dumps(checkpoint(path), sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
