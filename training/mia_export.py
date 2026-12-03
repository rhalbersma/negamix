# SPDX-License-Identifier: BSL-1.0
"""Mia network adapter, stage 1: export a frozen Mia NNUE with the controller's own code (read-only, isolated).

    python -I mia_export.py CONTROLLER_TRAINING CHECKPOINT OUTPUT.npz      (checkpoint: mia_nnue.py's torch.save dict)
    python -I mia_export.py CONTROLLER_TRAINING --random SEED OUTPUT.npz   (an untrained network, for smoke tests)

The controller's Mia network is a NegamixNNUE over Mia's public rows (turn state, throw, claim) with 21 roller
types and one receiver type (`mia_nnue.Encoder`). For each deployment context ('learned': the network's own belief
head; 'own': exact beliefs of its own decoded policy, as `mia_nnue.deployment_outputs`) the export holds the decoded
reduced profile of every turn state, the value head at every roller row (seat 0, per roll, cash units), and the
controller's exact best-response interval and profile values for that profile. Weights are exported for parity of
other inference paths.
"""

import sys
from pathlib import Path


def main(controller, source, output, seed=None):
    sys.path.insert(0, str(controller))
    import numpy as np
    import torch
    from mia import START, best_response_interval, profile_values, states
    from mia_nnue import ACTIONS, TYPES, Encoder, forward_chunks
    from negamix_nnue import NegamixNNUE

    torch.set_num_threads(1)
    encoder = Encoder()
    if seed is not None:
        model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, joint_input=False,
                            independent_chance=True).double().initialize(30000 + seed)
    else:
        sd = torch.load(source, weights_only=False)['model']
        acc, width = sd['transform.weight'].shape[1], sd['shared.weight'].shape[0]
        model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, accumulator=acc, width=width, joint_input=False,
                            independent_chance=True).double()
        model.load_state_dict(sd)
    model.eval()
    with torch.no_grad():                    # mia_nnue.deployment_outputs without the teacher context
        learned = forward_chunks(encoder, model, None)
        own = forward_chunks(encoder, model, encoder.beliefs(encoder.decode(learned['policy'])))
    out = {}
    roller = np.array([encoder.roller[key, 0] for key in states()])
    for name, o in (('learned', learned), ('own', own)):
        profile = encoder.decode(o['policy'])
        for (c, n), (p, d) in profile.items():
            out[f'{name}/{c}/{n}/sender'] = p
            out[f'{name}/{c}/{n}/receiver'] = d
        out[f'{name}/roller_values'] = o['values'][roller, 0].numpy()          # [states, 21], throw 0, cash units
        lo, hi = best_response_interval(profile)
        out[f'{name}/interval'] = np.array([lo, hi])
        values = profile_values(profile)
        out[f'{name}/profile_values'] = np.array([values[k] for k in states()])
    out['states'] = np.array(states())
    for k, v in model.state_dict().items():
        out[f'w:{k}'] = v.numpy()
    np.savez_compressed(output, **out)


if __name__ == '__main__':
    if sys.argv[2] == '--random':
        main(Path(sys.argv[1]), None, Path(sys.argv[4]), int(sys.argv[3]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
