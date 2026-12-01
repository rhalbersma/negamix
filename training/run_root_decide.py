"""Work to a certified accept/reject verdict on the blueprint's root policy.

SPDX-License-Identifier: BSL-1.0.

For each frozen blueprint and tolerance epsilon, decide whether
Delta(p_blueprint) <= epsilon from witness bounds. The candidate is fixed.
Methods: 'zero' (blueprint witnesses only), 'uniform' (full-depth CFR on G;
its average is lowered into G_p for u_p and l_p), 'pinned' (CFR on G and on
G_p in equal shares) and 'directed' (each chunk to the stream whose bound
gap to the verdict threshold is larger). Verdicts are checked against the
exact LP oracle.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses
from pinned_root import Bounds, pin_game, root_rows, security_lp
from root_decision import Stream
from run_nested_negamix import stage_states

EPS = (1e-2, 1e-3, 1e-4, 1e-5)


def decide(game, p, eps, method, optimizer, budget, chunk):
    rows = root_rows(game, 0)
    pin = pin_game(game, 0, rows, p)
    n, m = len(game.data[1]), len(pin.game.data[1])
    work = n                                   # pinning
    A = Stream(game, p, optimizer)
    P = Stream(pin.game, pin.lower(p), optimizer)
    best = Bounds(np.inf, -np.inf, np.inf, -np.inf)

    def observe(aw, pw):
        nonlocal work
        rg = best_responses(aw, game.data)
        rp = [best_responses(pin.lower(aw), pin.game.data), best_responses(pw, pin.game.data)]
        work += 2*n + 4*m
        u_p = min(float(r[1]) for r in rp)
        l_p = max(-float(r[0]) for r in rp)
        return Bounds(min(float(rg[1]), u_p), -float(rg[0]), u_p, l_p)

    best = best.tighten(observe(p, pin.lower(p)))
    verdict = best.decide(eps)
    if method == 'zero' or verdict != 'unresolved':
        return verdict, work, best
    while work < budget:
        if method == 'uniform':
            which = 'A'
        elif method == 'pinned':
            which = 'A' if A.visits <= P.visits else 'P'
        else:
            # Directed: acceptance needs u_p down (P) and l* up (A); rejection needs
            # l_p up (P) and u* down (A). Move the side with the larger gap.
            accept_gap = best.upper - eps
            reject_gap = eps - best.lower
            if accept_gap <= reject_gap:
                which = 'P' if (best.u_p - best.l_p) >= (best.u_star - best.l_star) else 'A'
            else:
                which = 'P' if (best.u_p - best.l_p) >= (best.u_star - best.l_star) else 'A'
            if A.visits < .25*(A.visits+P.visits):
                which = 'A'
            elif P.visits < .25*(A.visits+P.visits):
                which = 'P'
        work += (A if which == 'A' else P).run(chunk)
        best = best.tighten(observe(A.average, P.average))
        verdict = best.decide(eps)
        if verdict != 'unresolved':
            break
    return verdict, work, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=('kuhn', 'leduc'), required=True)
    args = parser.parse_args()
    game = load_game(args.game)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    budget = 1e7 if args.game == 'leduc' else 3e6
    with gzip.open(args.inputs/f'{args.game}-raw.json.gz', 'rt') as s:
        runs = [r for r in json.load(s) if r['neural']]
    out = []
    for run in runs:
        for stage, step, kind, p, _, _ in stage_states(game, args.game, run, args.inputs/f"{run['tag']}.npz",
                                                       True, False):
            delta = security_lp(pin_game(game, 0, rows, p).game, 0).value - star
            for eps in EPS:
                for method in ('zero', 'uniform', 'pinned', 'directed'):
                    verdict, work, b = decide(game, p, eps, method, run['optimizer'], budget, 8)
                    correct = (verdict == 'unresolved' or (verdict == 'accept') == (delta <= eps))
                    assert correct, (args.game, stage, kind, eps, method, verdict, delta)
                    out.append(dict(game=args.game, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                                    kind=kind, epsilon=eps, method=method, verdict=verdict, work=work,
                                    delta=delta, upper=b.upper, lower=b.lower))
        print(run['tag'], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt') as s:
        s.write('\n'.join(json.dumps(r) for r in out))


if __name__ == '__main__':
    main()
