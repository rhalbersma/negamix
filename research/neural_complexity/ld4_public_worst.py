# SPDX-License-Identifier: BSL-1.0
"""Exact worst pure deviation of one LD4 public state, and its realization-weighted KL cost.

For a frozen teacher and public observation s (repository numbering), enumerate every
assignment of pure actions to the acting seat's four information sets at s (one per
own die), leave everything else at the teacher, and report the largest increase of
the opponent's best-response value (that seat's exploitability, native units). The
realization-weighted KL of the deviation (teacher || deviation with the Phase C-E
quantal tremble floor) is reported with the joint-reach weights c * own * opp of
ld4_exploiter_weights.py. This is the Corollary R witness of
docs/neural-representation-complexity.md, section 3. No training. Single-threaded.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ld4_exploiter_weights as W  # noqa: E402

TREMBLE = 0.0002324   # docs/ld4-calibration.md, quantal tremble


def worst(path, seats, A, obs):
    _, rows = W.load_rows(path, seats)
    bids = tuple(b - 1 for b in W.public_states()[obs])
    p = len(bids) % 2
    o = 1 - p
    q_of = (lambda xp: -(A.T @ xp)) if p == 0 else (lambda xp: A @ xp)
    base = W.best_response(seats[o], q_of(W.realization(seats[p], rows[p])))
    infos = [seats[p].keys[(bids, d)] for d in range(W.FACES)]
    k = len(seats[p].labels[infos[0]])
    best, arg = 0., None
    for combo in itertools.product(range(k), repeat=len(infos)):
        trial = list(rows[p])
        for i, a in zip(infos, combo):
            trial[i] = np.eye(k)[a]
        inc = W.best_response(seats[o], q_of(W.realization(seats[p], trial))) - base
        if inc > best:
            best, arg = inc, combo
    x = [W.realization(s, r) for s, r in zip(seats, rows)]
    cost = 0.
    if arg is not None:
        for i, a in zip(infos, arg):
            c = sum(ch for ch, _ in seats[p].opponent[i])
            own = x[p][seats[p].parent[i]]
            opp = sum(ch * x[o][s] for ch, s in seats[p].opponent[i]) / c
            target = rows[p][i]
            dev = (1 - TREMBLE) * np.eye(k)[a] + TREMBLE / k
            kl = float(np.sum(target * np.log(np.maximum(target, 1e-300) / dev)))
            cost += c * own * opp * kl
    return dict(observation=obs, bids=list(bids), seat=p, worst_increase=best,
                actions=list(arg) if arg else None, realization_weighted_kl_cost=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('teachers', nargs='+', help='name=path.npz')
    parser.add_argument('--groups', type=Path)
    parser.add_argument('--observations', type=int, nargs='+', default=[1, 129])
    args = parser.parse_args()
    W.args_groups = args.groups
    seats, A = W.enumerate_ld4()
    report = dict(game='ld4', tremble=TREMBLE, teachers={})
    for spec in args.teachers:
        name, path = spec.split('=', 1)
        report['teachers'][name] = [worst(path, seats, A, obs) for obs in args.observations]
        print(name, json.dumps(report['teachers'][name], default=W.plain), flush=True)
    args.output.write_text(json.dumps(report, indent=1, default=W.plain) + '\n')


if __name__ == '__main__':
    main()
