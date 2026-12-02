# SPDX-License-Identifier: BSL-1.0
"""S7d: recursive (depth-limited) correction feasibility, against the exact full-subtree corrective solve.

For held-out S7a contexts whose network candidate fails the exact check, three corrections are compared:
  exact     the S4/S6 corrective solve: fresh nested PDCFR+ on the whole remaining subtree (first check at n0, chunks of
            n0, at most 256 / LD6 32 iterations, tau = 1e-2);
  window    `window_correct`: PDCFR+ only on the subtree's rows above an inner horizon (boundary depth + k public
            decision levels), the inner boundary valued by the network's value head at the window's current ranges
            (one batched call per seat update), for the same iteration budget; below the inner horizon the network
            reconstructs the continuation at the inner ranges of the window's average policy; the composed
            continuation is accepted only by the exact typed best-response check over the full subtree (`Local.check`).
Storage is accounted separately (bytes): persistent strategic storage (none for either corrector: both are transient
per evaluation), allocated solver storage (PDCFR+ tables + topology + scratch of the allocated forest), the
reconstruction buffer (composed continuation, rows of the full subtree), the inference workspace (largest forward),
the exact check's working set (its continuation policy, best-response accumulators and typed arrays), and the
network parameters.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import load
from neural_boundary import BASES, FrozenNetwork
from search_evaluation import Context
from search_training import CUTS, SPLITS, duplicates, load_contexts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7'/'s7d'
TAU = 1e-2
CASES = {'ld6': [('d2', 2, (2, 3)), ('d4', 4, (2, 3))], 'leduc': [('d2', None, (2, 3)), ('round', None, (2,))]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--arm', default='original')
    parser.add_argument('--per-case', type=int, default=24)
    args = parser.parse_args()
    ns = load()
    game = args.game
    playing = None if args.arm == 'original' else ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-{args.seed}-{args.arm}.pt.gz'
    net = FrozenNetwork(ROOT/BASES[(game, args.seed)], playing=playing)
    from search_training import DATA
    cuts = [c for c in CUTS[game] if (DATA/f'{game}-{c}.npz').exists()] if 'CUTS' in globals() else None
    data = load_contexts(game, cuts=cuts)
    ctx = Context(ns, game)
    it, n0 = (32, 4) if game == 'ld6' else (256, 16)
    w8 = net.A*8
    rows = []
    rng = np.random.default_rng(11)
    for cut, obs, inners in CASES[game]:
        if cut not in data:
            continue
        d = data[cut]
        m = (np.isin(d['split'], [SPLITS.index('heldout'), SPLITS.index('test')])) & ~duplicates(d)
        if obs is not None:
            m &= d['observation'] == obs
        cand = rng.permutation(np.flatnonzero(m))
        local = ctx.local[cut]
        picked = 0
        for k in cand:
            if picked >= args.per_case:
                break
            o = int(d['observation'][k])
            r0, r1 = ctx.native(cut, o, d['range'][k])
            state = list(ctx.boundary[cut]).index(o)
            rec = net.reconstruct(ctx.boundary[cut], [dict(state=state, observation=o, range0=r0, range1=r1)], ctx.rows[cut])[0][0]
            chk = local.check(o, r0, r1, np.ascontiguousarray(rec))
            if not np.isfinite(chk['gap']) or chk['gap'] <= TAU:
                continue                     # only contexts that need a correction
            picked += 1
            sub_rows = len(ctx.rows[cut][state])
            t0 = perf_counter()
            exact = local.solve(o, r0, r1, it, TAU, n0)
            exact_seconds = perf_counter() - t0
            row = dict(cut=cut, k=int(k), observation=o, kind=int(d['kind'][k]), candidate_gap=float(chk['gap']),
                       subtree_rows=sub_rows,
                       exact=dict(gap=float(exact['gap']), iterations=int(exact['iterations']),
                                  accepted=bool(exact['gap'] <= TAU), histories=int(exact['work']['nested_histories']),
                                  seconds=exact_seconds,
                                  # 4 PDCFR+ tables + policy + q + realization weights, full subtree (topology excluded)
                                  allocated=dict(strategic=4*sub_rows*w8, policy=3*sub_rows*w8)),
                       windows=[])
            for k_inner in inners:
                depth = int(ctx.boundary[cut][o]['depth']) + k_inner
                inner = f'd{depth}'
                calls = [0]
                net.forwards = net.states_evaluated = net.max_states = 0

                def provider(queries):
                    calls[0] += 1
                    b = {q['observation']: q for q in queries}
                    return net.values(b, queries)
                budgets, b_ = [], n0
                while b_ < it:
                    budgets.append(b_)
                    b_ *= 2
                budgets.append(it)
                total_hist, window_hist, check_hist, seconds, attempts = 0, 0, 0, 0., []
                failed = None
                for budget in budgets:     # restart with doubled budgets until the exact check accepts (<= 2x work)
                    t0 = perf_counter()
                    try:
                        win = ns.window_correct(game, cut, o, r0, r1, inner, budget, provider)
                    except (ValueError, RuntimeError) as error:
                        failed = str(error)
                        break
                    composed = np.zeros((net.game.row_obs.shape[0], net.A))
                    composed[np.asarray(win['rows'])] = win['policy']
                    inner_states = win['inner']
                    rec_bytes = 0
                    if inner_states:
                        iloc = ns.Local(game, inner)
                        irows = {r['observation']: np.asarray(r['rows']) for r in iloc.rows()}
                        bd = {q['observation']: q for q in inner_states}
                        queries = [dict(state=j, observation=q['observation'], range0=q['range0'], range1=q['range1'])
                                   for j, q in enumerate(inner_states)]
                        rows_of = [irows[q['observation']] for q in inner_states]
                        out = net.reconstruct(bd, queries, rows_of)
                        for j, (lp, _, _) in enumerate(out):
                            composed[rows_of[j]] = lp
                            rec_bytes += lp.size*8
                    full = local.check(o, r0, r1, np.ascontiguousarray(composed[ctx.rows[cut][state]]))
                    seconds += perf_counter() - t0
                    window_hist += int(win['work']['nested_histories'])
                    check_hist += int(full['histories'])
                    attempts.append(dict(budget=budget, gap=float(full['gap'])))
                    if full['gap'] <= TAU:
                        break
                if failed is not None:
                    row['windows'].append(dict(inner=inner, failed=failed))
                    continue
                row['windows'].append(dict(
                    inner=inner, gap=float(full['gap']), accepted=bool(full['gap'] <= TAU), window_rows=len(win['rows']),
                    inner_states=len(inner_states), provider_calls=calls[0], forwards=net.forwards, attempts=attempts,
                    histories=window_hist + check_hist, window_histories=window_hist, check_histories=check_hist,
                    seconds=seconds,
                    allocated=dict(window_strategic=int(win['strategic_bytes']), window_topology=int(win['topology_bytes']),
                                   window_scratch=int(win['scratch_bytes']), reconstruction_buffer=rec_bytes,
                                   composed_policy=sub_rows*w8, check_accumulators=sub_rows*w8,
                                   inference_workspace=net.workspace_bytes(max(net.max_states, 1)))))
            rows.append(row)
            print(game, cut, o, 'cand %.3g' % chk['gap'], 'exact %.2g %d' % (exact['gap'], exact['work']['nested_histories']),
                  [(w['inner'], round(w.get('gap', np.nan), 4), w.get('histories')) for w in row['windows']], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(game=game, seed=args.seed, arm=args.arm, network_bytes=net.parameter_bytes(), cases=rows)
    (OUT/f'window-{game}-{args.seed}-{args.arm}.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
