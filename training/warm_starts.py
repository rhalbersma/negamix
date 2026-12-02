# SPDX-License-Identifier: BSL-1.0
"""S7e: optimizer-compatible warm starts of the corrective nested PDCFR+ solve (PDCFR+ itself unchanged).

On held-out S7a contexts where the network's reconstructed continuation pi fails the exact check (initial gap > tau),
the corrective solve (fixed rule: checks at n0, 2 n0, ..., at most 256 / LD6 32 iterations, tau 1e-2) starts from:
  cold      uniform current policy, zero regrets, average and innovation, clock 0 (the fresh solve of S3-S6);
  policy    current = pi, everything else as cold (S6 'init');
  compat-k  current = pi, regrets r(I, a) = k G(I) pi(a | I) with G(I) the L1 instantaneous regret of row I under pi
            (one extra typed pass per seat, counted), innovation 0, average 0, and the iteration clock offset by k
            (the first update runs at t = k + 1, so the PDCFR+ discount d(t - 1) = (t-1)^2.3 / ((t-1)^2.3 + 1) of the
            initial regrets is nonzero; at clock 0 it is d(0) = 0 and any initial regret is erased); k = 1, 4, 16.
Reported separately: the initial gap of pi (equilibrium-policy accuracy) and the work to acceptance (optimizer-state
quality): nested history visits including the extra pass, iterations, accepted (tolerance satisfied) or exhausted
(run to the maximum with gap > tau) and the final gap. To separate the two, pi is also taken from a controlled
source: the context's exact target continuation mixed with uniform, (1 - lam) target + lam uniform, lam = 0.02 and
0.1 (sources 'target-0.02', 'target-0.1'); 'network' is the network's reconstruction.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from native_search import load
from neural_boundary import BASES, FrozenNetwork
from search_evaluation import Context
from search_training import CUTS, DATA, SPLITS, duplicates, load_contexts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7'/'s7e'
TAU = 1e-2
VARIANTS = {'cold': None, 'policy': (0., 0), 'compat-1': (1., 1), 'compat-4': (4., 4), 'compat-16': (16., 16)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--arm', default='original')
    parser.add_argument('--per-cut', type=int, default=60)
    args = parser.parse_args()
    ns = load()
    game = args.game
    playing = None if args.arm == 'original' else ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-{args.seed}-{args.arm}.pt.gz'
    net = FrozenNetwork(ROOT/BASES[(game, args.seed)], playing=playing)
    cuts = [c for c in CUTS[game] if (DATA/f'{game}-{c}.npz').exists()]
    data = load_contexts(game, cuts=cuts)
    ctx = Context(ns, game)
    it, n0 = (32, 4) if game == 'ld6' else (256, 16)
    rng = np.random.default_rng(13)
    records = []
    for cut in data:
        d = data[cut]
        m = (d['split'] == SPLITS.index('heldout')) & ~duplicates(d)
        picked = 0
        for k in rng.permutation(np.flatnonzero(m)):
            if picked >= args.per_cut:
                break
            o = int(d['observation'][k])
            r0, r1 = ctx.native(cut, o, d['range'][k])
            state = list(ctx.boundary[cut]).index(o)
            pi = net.reconstruct(ctx.boundary[cut], [dict(state=state, observation=o, range0=r0, range1=r1)], ctx.rows[cut])[0][0]
            pi = np.ascontiguousarray(pi)
            loc = ctx.local[cut]
            initial = loc.check(o, r0, r1, pi)['gap']
            if not np.isfinite(initial) or initial <= TAU:
                continue
            picked += 1
            off = d['policy_offset']
            target = d['policy'][off[k]:off[k + 1]].astype(float)
            legal = (net.game.legal[net.game.row_obs[ctx.rows[cut][state]]][:, :net.A]).astype(float)
            uni = legal/legal.sum(1, keepdims=True)
            for source, init in (('network', pi), ('target-0.02', .98*target + .02*uni), ('target-0.1', .9*target + .1*uni)):
                init = np.ascontiguousarray(init)
                g0 = loc.check(o, r0, r1, init)['gap']
                rec = dict(cut=cut, k=int(k), observation=o, source=source, initial_gap=float(g0),
                           rows_below=int(d['rows_below'][k]))
                for name, v in VARIANTS.items():
                    kw = {} if v is None else dict(init_policy=init, regret_scale=v[0], clock=v[1])
                    s = loc.solve(o, r0, r1, it, TAU, n0, **kw)
                    rec[name] = dict(iterations=int(s['iterations']), gap=float(s['gap']),
                                     accepted=bool(s['accepted_early'] or s['gap'] <= TAU),
                                     histories=int(s['work']['nested_histories']))   # includes the compat regret pass
                records.append(rec)
    summary = {}
    for source in ('network', 'target-0.02', 'target-0.1'):
        rs = [r for r in records if r['source'] == source]
        ig = np.array([r['initial_gap'] for r in rs])
        out = dict(n=len(rs), initial_gap=dict(q10=float(np.quantile(ig, .1)), q50=float(np.median(ig)),
                                               q90=float(np.quantile(ig, .9)), below_tau=float(np.mean(ig <= TAU))))
        for name in VARIANTS:
            h = np.array([r[name]['histories'] for r in rs], float)
            c = np.array([r['cold']['histories'] for r in rs], float)
            acc = np.array([r[name]['accepted'] for r in rs])
            g = np.array([r[name]['gap'] for r in rs])
            out[name] = dict(work_vs_cold=float(h.sum()/max(c.sum(), 1)), median_ratio=float(np.median(h/np.maximum(c, 1))),
                             accepted=float(acc.mean()), exhausted=int((~acc).sum()),
                             exhausted_gap_max=float(g[~acc].max()) if (~acc).any() else None,
                             iterations_mean=float(np.mean([r[name]['iterations'] for r in rs])))
        summary[source] = out
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(game=game, seed=args.seed, arm=args.arm, variants={k: v for k, v in VARIANTS.items()},
                  summary=summary, records=records)
    (OUT/f'warm-{game}-{args.seed}-{args.arm}.json').write_text(json.dumps(result, indent=1, default=float) + '\n')
    for source, out in summary.items():
        print(game, args.arm, source, out['initial_gap'],
              {k: (round(out[k]['work_vs_cold'], 3), round(out[k]['accepted'], 3)) for k in VARIANTS}, flush=True)


if __name__ == '__main__':
    main()
