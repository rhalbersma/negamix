"""Measure shared-backbone loss gradients on saved replay. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from neural_only import SCALE
from neural_wide import Net, belief_ce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resume', type=Path, help='Trusted baseline checkpoint')
    args = parser.parse_args()
    torch.set_num_threads(1)
    snapshot = torch.load(args.resume, weights_only=False)
    model = Net(snapshot['config']['width'])
    model.load_state_dict(snapshot['model'])
    backbone = [p for layer in (model.ft, model.h1, model.h2) for p in layer.parameters()]
    buffer = snapshot['buffer']
    arrays = [torch.cat([sample[0][i] for sample in buffer]) for i in range(6)]
    weights = np.concatenate([sample[1] for sample in buffer])
    weights = .5 * weights / weights.sum() + .5 / len(weights)
    rng = np.random.default_rng(42)
    norms, cosines = [], []
    names = ('value', 'cfv', 'policy', 'belief')
    for _ in range(16):
        ids = rng.choice(len(weights), 1024, p=weights)
        f, mass, target, policy, legal, beliefs = [a[ids] for a in arrays]
        value, cfv, logits = model(f, mass, legal)
        losses = (F.mse_loss(value, (target[:, 0] * mass[:, 0]).sum(1) / SCALE),
                  2 * F.mse_loss(cfv, target / SCALE),
                  -.12 * (policy * logits.log_softmax(-1)).sum(-1).mean(),
                  .1 * belief_ce(model.belief_logits(f), beliefs))
        vectors = torch.stack([torch.cat([g.flatten() for g in
                               torch.autograd.grad(loss, backbone, retain_graph=True)])
                               for loss in losses])
        norms.append(vectors.norm(dim=1).numpy())
        unit = F.normalize(vectors, dim=1)
        cosines.append((unit @ unit.T).numpy())
    print(json.dumps(dict(epoch=snapshot['epoch'], batches=16, objectives=names,
                          weighted_gradient_norm=np.mean(norms, axis=0).tolist(),
                          gradient_cosine=np.mean(cosines, axis=0).tolist()), indent=2))


if __name__ == '__main__':
    main()
