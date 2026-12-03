# SPDX-License-Identifier: BSL-1.0
"""Native S0, stage 1: export a frozen calibration checkpoint with the code that produced it.

Run by `native_s0_driver.py` in a separate, isolated interpreter (`python -I`) whose import path is the controller
checkout's `training/` directory only. Nothing here imports this repository's training code, so the checkpoint is read,
its game chart built and its reference outputs computed by the controller's own implementation (read-only).

    python -I s0_export.py CONTROLLER_TRAINING CHECKPOINT OUTPUT.npz
    python -I s0_export.py CONTROLLER_TRAINING --chart GAME OUTPUT.npz      (chart only, no checkpoint)

The export holds:
  * the network weights (NegamixNNUE state dict, float64) and the architecture read from their shapes;
  * the chart fingerprint the native engine must reproduce (public states, rows, seats, public parents, depths,
    legal actions, chance compatibility, type masks, sparse public features, payoff scale);
  * deterministic range probes (uniform own ranges, Dirichlet(1) seeds 0-2, and a probe with exact zeros and 1e-12
    entries) and the reference outputs at every public state: typed conditional values (value head), the policy
    head, and the full-recompute feature-transformer accumulators (EmbeddingBag + bias, before CReLU);
  * exploitabilities of two deterministic test profiles (uniform; Dirichlet(1) rows, seed 7) in the chart's units.
"""

import gzip
import json
import subprocess
import sys
from pathlib import Path


def main(controller, checkpoint, output):
    sys.path.insert(0, str(controller))
    import numpy as np
    import torch
    from closed_loop_cfr import Experiment
    from negamix_nnue import NegamixNNUE
    from nnue_loop import NNUELoop, Setup

    torch.set_num_threads(1)
    with gzip.open(checkpoint, 'rb') as stream:
        data = torch.load(stream, weights_only=False)
    game = NNUELoop(Experiment(**data['cfg']), Setup(**data['setup'])).game
    sd = {k: v.detach().to(torch.float64) for k, v in data['playing'].items()}
    features, acc = sd['transform.weight'].shape
    width = sd['shared.weight'].shape[0]
    T = sd['belief.weight'].shape[0]//2
    A = sd['policy.weight'].shape[0]//(2*T)
    joint = sd['strategic.weight'].shape[1] == width + 2*T + T*T
    independent = bool(getattr(game, 'independent_chance', False))
    net = NegamixNNUE(features, T, A, accumulator=acc, width=width, joint_input=joint,
                      independent_chance=independent).double()
    net.load_state_dict(sd)
    net.eval()

    N = len(game.parent)
    mask = np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)
    rng = [np.random.default_rng(k) for k in range(4)]
    probes = [mask.astype(float)] + [rng[k].dirichlet(np.ones(T), size=(N, 2))*mask for k in range(3)]
    z = rng[3].dirichlet(np.ones(T), size=(N, 2))
    z = np.where(rng[3].random((N, 2, T)) < .3, 0., z)
    z = np.where(rng[3].random((N, 2, T)) < .1, 1e-12, z)
    probes.append(z*mask)
    probes = np.stack(probes)                                                     # [P, N, 2, T]
    factors = getattr(game, 'chance_factors', None) if independent else None
    compat = tuple(torch.from_numpy(c) for c in factors) if factors is not None else torch.from_numpy(game.chance)
    values, policy = [], []
    with torch.no_grad():
        accumulators = (net.transform(game.features.indices, game.features.offsets) + net.transform_bias).numpy()
        for r in probes:
            out = net(game.features, compat, torch.from_numpy(mask), torch.from_numpy(game.legal),
                      torch.from_numpy(r), need_joint=False)
            values.append(out['values'].numpy())
            policy.append(out['policy'].numpy())
    counts = np.asarray(game.game.counts)
    uniform = np.zeros((len(counts), game.width))
    for i, c in enumerate(counts):
        uniform[i, :c] = 1./c
    dirichlet = np.zeros_like(uniform)
    g7 = np.random.default_rng(7)
    for i, c in enumerate(counts):
        dirichlet[i, :c] = g7.dirichlet(np.ones(c))
    try:
        revision = subprocess.run(['git', '-C', str(controller), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                  check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unknown'
    meta = dict(cfg=data['cfg'], setup=data['setup'], controller_revision=revision, accumulator=int(acc),
                width=int(width), types=int(T), actions=int(A), joint_input=bool(joint), independent_chance=independent,
                rounds=int(data.get('progress', {}).get('rounds', -1)), scale=float(game.scale))
    np.savez_compressed(
        output, meta=json.dumps(meta), weight_names=np.array(sorted(sd)), **{f'w:{k}': v.numpy() for k, v in sd.items()},
        row_obs=game.row_obs, row_rank=game.row_rank, seat=game.seat, parent=game.parent, depth=game.depth,
        legal=game.legal, chance=game.chance, type_mask=mask, counts=counts,
        feature_indices=game.features.indices.numpy(), feature_offsets=game.features.offsets.numpy(),
        vocabulary=np.int64(len(game.features.vocabulary)), probes=probes, ref_values=np.stack(values),
        ref_policy=np.stack(policy), ref_accumulators=accumulators, test_uniform=uniform, test_dirichlet=dirichlet,
        exploit_uniform=np.float64(game.exploit(uniform)), exploit_dirichlet=np.float64(game.exploit(dirichlet)),
        **({'chance_factors_0': factors[0], 'chance_factors_1': factors[1]} if factors is not None else {}))


CHART_CFG = dict(seed=0, mode='sparse', steps=128, batch=17, topology='materialized', adam='persistent')
CHART_SETUP = dict(phase='E', recipe='equal')


def chart(controller, game_name, output):
    """Chart-only export (no checkpoint): the fingerprint and the test-profile exploitabilities of `game_name` as the
    controller's code builds it (S0 verification of a game adapter before any network exists)."""
    sys.path.insert(0, str(controller))
    import numpy as np
    from closed_loop_cfr import Experiment
    from nnue_loop import NNUELoop, Setup

    game = NNUELoop(Experiment(game=game_name, **CHART_CFG), Setup(**CHART_SETUP)).game
    counts = np.asarray(game.game.counts)
    profiles = [np.zeros((len(counts), game.width)) for _ in range(3)]
    for k, p in enumerate(profiles):
        g = np.random.default_rng(k)
        for i, c in enumerate(counts):
            p[i, :c] = 1./c if k == 0 else g.dirichlet(np.ones(c))
    np.savez_compressed(output, row_obs=game.row_obs, row_rank=game.row_rank, seat=game.seat, parent=game.parent,
                        depth=game.depth, legal=game.legal, chance=game.chance, counts=counts,
                        feature_indices=game.features.indices.numpy(), feature_offsets=game.features.offsets.numpy(),
                        vocabulary=np.int64(len(game.features.vocabulary)), scale=np.float64(game.scale),
                        profiles=np.stack(profiles), exploits=np.array([game.exploit(p) for p in profiles]))


if __name__ == '__main__':
    if sys.argv[2] == '--chart':
        chart(Path(sys.argv[1]), sys.argv[3], Path(sys.argv[4]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
