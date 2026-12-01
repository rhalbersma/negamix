"""Adversarial search matrix: NNUE (+search) against Ivey (+search), exact ground truth.

SPDX-License-Identifier: BSL-1.0.

For a frozen NNUE checkpoint N (realisation-average policy), Codex's PR #49
exact-supervised zero-lookahead best-response NNUE ("Ivey",
`nnue_recovery_ivey.train`, unchanged) is trained for each seat against N.

Matrix for each seat, budgets 0, 1, ..., 1024 independently for both sides:
  * NNUE + search: the certified search of `search_matrix` ('certified'
    family) or the raw full-width CFR+ search ('cfr+'), frozen weights;
  * Ivey + search: k iterations of single-seat CFR+ for Ivey's seat against
    Ivey's model of its opponent, the ORIGINAL frozen blueprint, starting
    from Ivey's deployed policy (an exact responder cannot improve against
    its unchanged target: sanity check);
  * adaptive Ivey: the exact best response to the actual deployed
    search-enhanced strategy (ground truth; equals that seat's contribution
    to exploitability).
Cells hold Ivey's exact payoff minus its seat's game value (its gain).
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model
from generic_neural_tree import best_responses, evaluate, forward
from nnue_recovery_ivey import deployed, train
from pinned_root import security_lp
from search_matrix import BUDGETS, search_cells

ROWS = (4, 16, 64, 256, 1024)


def seat_value(game, p, seat):
    _, v = evaluate(p, forward(p, game.tree), game.tree, 0)
    return (1 - 2*seat)*float(v)


def ivey_search(game, ivey, target, seat, budgets):
    """Single-seat CFR+ for `seat` against the fixed target; average snapshots per budget."""
    g = game.game
    rows = np.flatnonzero(g.seats == seat)
    p = target.copy()
    p[rows] = ivey[rows]
    regret = .1*p
    avg = np.zeros_like(p)
    out = {0: p.copy()}
    for t in range(1, max(budgets) + 1):
        reach = forward(p, g.data)
        q, _ = evaluate(p, reach, g.data, seat)
        own = reach[g.data[6], seat]
        for i in rows:
            n = g.counts[i]
            avg[i, :n] += t*own[i]*p[i, :n]
            base = p[i, :n] @ q[i, :n]
            regret[i, :n] = np.maximum(regret[i, :n] + q[i, :n] - base, 0.)
            m = regret[i, :n].sum()
            p[i, :n] = regret[i, :n]/m if m > 0 else 1./n
        if t in budgets:
            snap = p.copy()
            for i in rows:
                n = g.counts[i]
                m = avg[i, :n].sum()
                snap[i, :n] = avg[i, :n]/m if m > 0 else ivey[i, :n]
            out[t] = snap
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['kuhn', 'leduc'])
    parser.add_argument('--steps', type=int, default=768)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for name in args.games:
        game = Benchmark(name)
        star0 = security_lp(game.game, 0).value         # opponent payoff at seat 0's optimum
        values = {0: -star0, 1: star0}                   # each seat's game value
        with gzip.open(args.output/f'ivey-{name}.jsonl.gz', 'wt') as stream:
            for it in ROWS:
                ck = load(args.checkpoints/f'nnue-{name}-pdcfr+-s0-it{it}.pt.gz')
                net = model(game, ck['cfg'], True)
                net.load_state_dict(ck['net'])
                blueprint = rollout(game, net, True)[0]
                cells = search_cells(game, blueprint)
                for seat in (0, 1):
                    stats = train(game, blueprint, seat, 13, args.steps,
                                  args.output/f'ivey-{name}-it{it}-seat{seat}.pt.gz')
                    ivey_net = model(game, dict(variant='D', width=64, seed=13, seat=seat), False)
                    ivey_net.load_state_dict(load(args.output/f'ivey-{name}-it{it}-seat{seat}.pt.gz')['net'])
                    ivey = deployed(game, ivey_net, blueprint, seat)
                    isearch = ivey_search(game, ivey, blueprint, seat, set(BUDGETS))
                    rows = np.flatnonzero(game.game.seats == seat)
                    for fam in ('certified', 'cfr+'):
                        nn_profiles = [None]*len(BUDGETS)
                        # Rebuild deployed NNUE+search strategies for this family.
                        from search_matrix import full_width, components
                        snaps = full_width(game, blueprint, 'cfr+')
                        inc, inc_r = blueprint.copy(), list(components(game, blueprint))
                        seat_rows = [game.game.seats == s for s in (0, 1)]
                        for j, k in enumerate(BUDGETS):
                            cand = snaps[k][0]
                            if fam == 'cfr+':
                                nn_profiles[j] = cand
                                continue
                            if k:
                                r = components(game, cand)
                                for s, comp in ((0, 1), (1, 0)):
                                    if r[comp] < inc_r[comp] - 1e-15:
                                        inc[seat_rows[s]] = cand[seat_rows[s]]
                                        inc_r[comp] = r[comp]
                            nn_profiles[j] = inc.copy()
                        matrix = []
                        for ki in BUDGETS:
                            row = []
                            for q in nn_profiles:
                                play = q.copy()
                                play[rows] = isearch[ki][rows]
                                row.append(seat_value(game, play, seat) - values[seat])
                            matrix.append(row)
                        adaptive = [float(best_responses(q, game.tree)[seat]) - values[seat] for q in nn_profiles]
                        stream.write(json.dumps(dict(game=name, train=it, seat=seat, family=fam, ivey=stats,
                                                     matrix=matrix, adaptive=adaptive,
                                                     blueprint_exploit=game.exploit(blueprint))) + '\n')
                        stream.flush()
                print(name, it, flush=True)


if __name__ == '__main__':
    main()
