# SPDX-License-Identifier: BSL-1.0
"""Teacher difficulty and equilibrium-selection audit for LP13, LP3 and KP13.

Compares the frozen Phase A teacher with the moving Phase B teacher of each game: row entropy, support,
near-determinism, reach concentration and exact per-observation strategic sensitivity, plus the distance
between the two teachers and the exact exploitability along the row-wise (behaviour) and realization-plan
(sequence-form) interpolations between them."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_lp13_common import (load_run, observation_sensitivity, realization_weight, row_difficulty,
                               sequence_mixture)
from generic_neural_tree import policy
from nnue_capacity_ladder import frozen_teacher

ROOT = Path(__file__).resolve().parents[1]


def a_teacher(game_name, game):
    if game_name == 'lp13':
        state, rounds, path = frozen_teacher(ROOT, 'lp13', ROOT/'results/leduc-ranks/lp13/equilibrium.npz')
    else:
        state, rounds, path = frozen_teacher(ROOT, 'leduc' if game_name == 'lp3' else game_name, None)
    return policy(state[2], game.game.counts), rounds, str(Path(path).relative_to(ROOT) if Path(path).is_absolute() else path)


def describe(run, sigma, label, exact):
    game = run.game
    weight = realization_weight(game, sigma)
    sens = observation_sensitivity(exact, game, sigma)
    order = np.sort(np.clip(sens, 0, None))[::-1]
    total = order.sum()
    return dict(label=label, exploit_mbb=1e3*exact(sigma), **row_difficulty(game, sigma, weight),
                sensitivity_total=float(total), sensitivity_top10_share=float(order[:10].sum()/total),
                sensitivity_n50=int(np.searchsorted(np.cumsum(order)/total, .5)+1))


def pair(run, first, second, exact):
    game = run.game
    w1, w2 = realization_weight(game, first), realization_weight(game, second)
    tv = .5*np.abs(first-second).sum(1)
    multi = game.game.counts > 1
    out = dict(tv_mean=float(tv[multi].mean()), tv_weighted_first=float((w1*tv).sum()/w1.sum()),
               tv_weighted_second=float((w2*tv).sum()/w2.sum()), tv_max=float(tv.max()),
               rows_tv_over_0p1=float((tv[multi] > .1).mean()))
    for lam in (.25, .5, .75):
        out[f'behaviour_mix_{lam}_mbb'] = 1e3*exact((1-lam)*first + lam*second)
        out[f'sequence_mix_{lam}_mbb'] = 1e3*exact(sequence_mixture(first, second, lam, game.tree))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for game_name, labels in (('lp13', ('BR-064', 'BR-080')), ('lp3', ('B3R-112', 'B3R-160'))):
        for seed in (0,):     # the teacher is seed-independent; the seed only selects the checkpoint
            for label in labels:
                run, _, _ = load_run(game_name, label, seed)
                exact = run.backend.exploit
                A, a_rounds, a_path = a_teacher(game_name, run.game)
                B = policy(run.state[2], run.game.game.counts)
                rows.append(dict(game=game_name, checkpoint=label, a_teacher=a_path, a_rounds=a_rounds,
                                 b_rounds=run.rounds, A=describe(run, A, 'A', exact),
                                 B=describe(run, B, 'B', exact), A_vs_B=pair(run, A, B, exact)))
                print(json.dumps(rows[-1]), flush=True)
    args.output.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))


if __name__ == '__main__':
    main()
