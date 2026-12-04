# SPDX-License-Identifier: BSL-1.0
"""Read-only exact observer for P2 deployment-policy checkpoint exports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from verify_strategic_proposals import TOL, SequenceBR, best_responses, materialized


def deployed_rows(game, checkpoint):
    with np.load(checkpoint,allow_pickle=False) as data:
        if not np.array_equal(data['groups'],game.groups):
            raise ValueError('checkpoint public-state and private-type order differs')
        result = np.asarray(data['deployed'],dtype=float)
    legal = np.arange(game.data[-1])[None,:] < game.counts[:,None]
    if result.shape != legal.shape:
        raise ValueError('checkpoint policy shape differs')
    if not np.all(np.isfinite(result)) or np.any(result < 0) or np.any(result[~legal]):
        raise ValueError('invalid probabilities or nonzero padding')
    if not np.allclose(result.sum(axis=1),1.,atol=TOL,rtol=0.):
        raise ValueError('unnormalized policy')
    return result


def score(name, checkpoint):
    game = materialized(name)
    rows = deployed_rows(game,checkpoint)
    reference = best_responses(rows,game.data)
    br = []
    for seat in (0,1):
        engine = SequenceBR(game,seat)
        br.append(engine.reduce(engine.coefficients(rows)))
    np.testing.assert_allclose(br,reference,atol=TOL,rtol=0.)
    return dict(game=name,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                seat_br_native=br,half_nashconv_native=sum(br)/2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game')
    parser.add_argument('checkpoint',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(score(args.game,args.checkpoint),allow_nan=False))
