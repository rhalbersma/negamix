# SPDX-License-Identifier: BSL-1.0
"""S7b measurements of a network (frozen base or S7 retrained) on S7a contexts and in equilibrium play.

Context measurements (a fixed stratified selection: up to 120 (LD6: 40) contexts per (cut, split, kind; train half
that), plus up to 60 per split at LD6 obs 2 and obs 4; selection rng 7):
* the exact conditional saddle gap of the network's reconstructed continuation at the context's ranges
  (`FrozenNetwork.reconstruct`, checked by `Local.check`), acceptance at tau = 1e-2;
* work-weighted acceptance: each context weighted by the nested history work of the cold fixed-rule corrective solve
  it would otherwise need (fresh nested PDCFR+, first check at n0, chunks of n0, at most 256 / LD6 32 iterations,
  tau 1e-2; cached per context), i.e. the share of corrective work saved;
* per-type value error of the value head against the exact on-policy (`onpolicy`) and best-response (`br`) typed
  targets of the context, on types with counterfactual mass, by the type's own range: zero, tiny (< 1e-6 of the
  seat's maximum), regular.
Equilibrium play: #64/#71's three contexts (teacher-conditioned, own-strategy, learned-belief) of the checkpoint's
own teacher snapshot and perturbation, exact exploitability.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import load
from neural_boundary import BASES, FrozenNetwork
from nnue_loop import deployed_policy, deployed_policy_log, snapshot_targets
from perturbation import action_values
from search_training import CUTS, KINDS, SPLITS, duplicates, load_contexts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7'/'s7b'
CAP, TAU, TINY = {'leduc': 120, 'ld6': 40}, 1e-2, 1e-6


def selection(game, data):
    rng = np.random.default_rng(7)
    sel = {}
    for cut, d in data.items():
        idx = set()
        dup = duplicates(d)
        for sp in ('train', 'heldout', 'test', 'benchmark'):
            for kind in KINDS:
                m = np.flatnonzero((d['split'] == SPLITS.index(sp)) & (d['kind'] == KINDS.index(kind)) & ~dup)
                cap = CAP[game]//2 if sp == 'train' else CAP[game]
                if len(m):
                    idx.update(rng.choice(m, min(cap, len(m)), replace=False).tolist())
            if game == 'ld6':
                m = np.flatnonzero((d['split'] == SPLITS.index(sp)) & np.isin(d['observation'], (2, 4)) & ~dup)
                if len(m):
                    idx.update(rng.choice(m, min(60, len(m)), replace=False).tolist())
        sel[cut] = np.array(sorted(idx))
    return sel


class Context:
    def __init__(self, ns, game):
        self.game = game
        self.local, self.boundary, self.rows = {}, {}, {}
        for cut in CUTS[game]:
            loc = ns.Local(game, cut)
            self.local[cut] = loc
            info = ns.Search(game, 'procedural', cut, 'profile').info()['boundary']
            self.boundary[cut] = {int(b['observation']): b for b in info}
            self.rows[cut] = [np.asarray(r['rows']) for r in loc.rows()]

    def native(self, cut, o, x):
        b = self.boundary[cut][o]
        return [np.ascontiguousarray(x[s, np.asarray(b[f'channels{s}'])]) for s in (0, 1)]


def costs(ns, ctx, game, data, sel):
    path = OUT/f'costs-{game}.npz'
    cache = dict(np.load(path)) if path.exists() else {}
    it, n0 = (32, 4) if game == 'ld6' else (256, 16)
    changed = False
    for cut, idx in sel.items():
        key = f'{cut}'
        have = cache.get(key + '_index', np.zeros(0, int))
        val = cache.get(key + '_cost', np.zeros(0))
        lookup = dict(zip(have.tolist(), val.tolist()))
        d = data[cut]
        for k in idx:
            if int(k) in lookup:
                continue
            o = int(d['observation'][k])
            r0, r1 = ctx.native(cut, o, d['range'][k])
            sol = ctx.local[cut].solve(o, r0, r1, it, TAU, n0)
            lookup[int(k)] = float(sol['work']['nested_histories'])
            changed = True
        keys = np.array(sorted(lookup))
        cache[key + '_index'], cache[key + '_cost'] = keys, np.array([lookup[k] for k in keys])
    if changed:
        np.savez_compressed(path, **cache)
    return {cut: dict(zip(cache[f'{cut}_index'].tolist(), cache[f'{cut}_cost'].tolist())) for cut in sel}


def play(net):
    """#64/#71's teacher-conditioned, own-strategy and learned-belief exploitability (exact)."""
    run, game = net.run, net.game
    setup = run.setup
    eps = setup.tremble
    teacher = snapshot_targets(game, run.snapshot_policy(), eps, setup)
    tens = teacher.tensors(game)
    out = {}
    if setup.classic():
        for mode in ('snapshot', 'own', 'learned'):
            p, _ = deployed_policy(game, net.net, mode, tens['ranges'], eps)
            out[mode] = run.backend.exploit(p)
    else:
        values = teacher.action_values
        auto = values
        if setup.perturbation == 'quantal' and setup.q_source == 'self':
            _, learned = deployed_policy_log(game, net.net, 'learned', setup, values=values)
            auto = action_values(game, np.exp(learned['log_policy_rows']))
        for mode in ('snapshot', 'own', 'learned'):
            p, _ = deployed_policy_log(game, net.net, mode, setup, tens['ranges'], values if mode == 'snapshot' else auto)
            out[mode] = run.backend.exploit(p)
    return out


def summarize(records):
    out = {}
    groups = {}
    for r in records:
        for g in (f"{r['split']}/{r['kind']}", f"{r['split']}/all", 'all') + ((f"{r['split']}/obs{r['observation']}",) if r['key'] else ()):
            groups.setdefault(g, []).append(r)
    for g, rs in groups.items():
        gaps = np.array([r['gap'] for r in rs])
        ok = np.isfinite(gaps)
        acc = ok & (gaps <= TAU)
        cost = np.array([r['cost'] for r in rs])
        errs = {}
        for cls in ('regular', 'tiny', 'zero'):
            e = np.concatenate([r['err']['shortfall'][cls] for r in rs]) if rs else np.zeros(0)
            errs[f'violation_{cls}'] = dict(n=int(len(e)), rate=float(np.mean(e > 1e-9)) if len(e) else None,
                                            max=float(e.max()) if len(e) else None,
                                            mean_positive=float(np.mean(np.maximum(e, 0))) if len(e) else None)
        for target in ('onpolicy', 'br'):
            for cls in ('regular', 'tiny', 'zero'):
                e = np.concatenate([r['err'][target][cls] for r in rs]) if rs else np.zeros(0)
                errs[f'{target}_{cls}'] = dict(n=int(len(e)), mean=float(e.mean()) if len(e) else None,
                                               max=float(e.max()) if len(e) else None)
        out[g] = dict(n=len(rs), reached=int(ok.sum()), acceptance=float(acc.sum()/max(ok.sum(), 1)),
                      work_weighted_acceptance=float(cost[acc].sum()/max(cost[ok].sum(), 1e-300)),
                      gap_q50=float(np.median(gaps[ok])) if ok.any() else None,
                      gap_q90=float(np.quantile(gaps[ok], .9)) if ok.any() else None, value_error=errs)
    return out


def evaluate(ns, net, game, data, sel, ctx, cost):
    records = []
    for cut, idx in sel.items():
        d = data[cut]
        for k in idx:
            o = int(d['observation'][k])
            r0, r1 = ctx.native(cut, o, d['range'][k])
            state = list(ctx.boundary[cut]).index(o)
            local, v0, v1 = net.reconstruct(ctx.boundary[cut], [dict(state=state, observation=o, range0=r0, range1=r1)],
                                            ctx.rows[cut])[0]
            chk = ctx.local[cut].check(o, r0, r1, np.ascontiguousarray(local))
            b = ctx.boundary[cut][o]
            err = {t: {c: [] for c in ('regular', 'tiny', 'zero')} for t in ('onpolicy', 'br', 'shortfall')}
            for s, (v, x) in enumerate(((v0, r0), (v1, r1))):
                ch = np.asarray(b[f'channels{s}'])
                m = d['mass'][k, s, ch] > 0
                top = x.max() if len(x) else 0.
                cls = np.where(x == 0, 'zero', np.where(x <= TINY*top, 'tiny', 'regular'))
                for t in ('onpolicy', 'br'):
                    e = np.abs(v - d[t][k, s, ch])
                    for c in ('regular', 'tiny', 'zero'):
                        err[t][c].extend(e[m & (cls == c)].tolist())
                short = d['br'][k, s, ch] - v      # > 0: the prediction is below the exact typed best response
                for c in ('regular', 'tiny', 'zero'):
                    err['shortfall'][c].extend(short[m & (cls == c)].tolist())
            err = {t: {c: np.asarray(v) for c, v in x.items()} for t, x in err.items()}
            records.append(dict(cut=cut, k=int(k), observation=o, split=SPLITS[d['split'][k]], kind=KINDS[d['kind'][k]],
                                gap=float(chk['gap']), cost=cost[cut][int(k)], err=err,
                                key=game == 'ld6' and o in (2, 4)))
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', required=True, help="'original' or an S7b arm")
    parser.add_argument('--playing', default=None, help='S7 state dict (default: results/native-search/s7/s7b/<game>-<seed>-<arm>.pt.gz)')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    ns = load()
    t0 = perf_counter()
    playing = None if args.arm == 'original' else (args.playing or OUT/f'{args.game}-{args.seed}-{args.arm}.pt.gz')
    net = FrozenNetwork(ROOT/BASES[(args.game, args.seed)], playing=playing)
    data = load_contexts(args.game)
    sel = selection(args.game, data)
    ctx = Context(ns, args.game)
    cost = costs(ns, ctx, args.game, data, sel)
    records = evaluate(ns, net, args.game, data, sel, ctx, cost)
    result = dict(game=args.game, seed=args.seed, arm=args.arm, base=BASES[(args.game, args.seed)],
                  playing=None if playing is None else str(playing), play=play(net), contexts=summarize(records),
                  per_context=[dict(cut=r['cut'], k=r['k'], gap=r['gap']) for r in records], seconds=perf_counter() - t0)
    out = Path(args.output or OUT/f'eval-{args.game}-{args.seed}-{args.arm}.json')
    out.write_text(json.dumps(result, indent=1, default=float) + '\n')
    a = result['contexts']
    print(args.game, args.seed, args.arm, result['play'],
          {g: (round(a[g]['acceptance'], 3), round(a[g]['work_weighted_acceptance'], 3)) for g in sorted(a) if g.endswith('/all')},
          f"{result['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
