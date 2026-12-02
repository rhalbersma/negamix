# SPDX-License-Identifier: BSL-1.0
"""S7b diagnostic: are continuation targets a function of the boundary ranges, and does a lower imitation loss mean a
smaller exact gap?

1. Target continuity. For pairs of train-split search contexts at the same boundary state whose normalized ranges are
   within total variation 0.02 per seat, the total variation between their target policies at the boundary rows with
   own reach (mean over rows). Fresh targets (`s7a`) against consistent-selection targets warm-started from the
   reference equilibrium (`s7a-ref`).
3. Memorization (`--memorize`): the first 40 train contexts of Leduc d2 fitted alone with full-batch Adam (lr 1e-3,
   3,000 steps) from the seed-0 base; policy KL on those rows and the exact gap of the reconstructed continuations
   at the same contexts, at 1,000 and 3,000 steps; and the boundary rows alone.
2. Imitation loss against exact gap. For a network, the policy KL to the target per row of the training rows (boundary
   rows and deeper rows of the subtree, by depth below the boundary) on train and held-out search contexts.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from neural_boundary import BASES, FrozenNetwork
from search_training import CUTS, KINDS, SPLITS, SearchRows, load_contexts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7'/'s7b'


def continuity(net, data, radius=.02, cap=4000, seed=5):
    g = net.game
    rng = np.random.default_rng(seed)
    out = []
    for cut, d in data.items():
        m = np.flatnonzero((d['split'] == SPLITS.index('train')) & (d['kind'] == KINDS.index('search')))
        off = d['policy_offset']
        for o in np.unique(d['observation'][m]):
            idx = m[d['observation'][m] == o]
            r = d['range'][idx]
            tot = r.sum(-1, keepdims=True)
            rn = np.divide(r, tot, out=np.zeros_like(r), where=tot > 0)
            rows_o = None
            pols = []
            for k in idx:
                rows = d['policy_rows'][off[k]:off[k + 1]]
                sel = g.row_obs[rows] == o
                pols.append(d['policy'][off[k]:off[k + 1]][sel])
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    if np.abs(rn[a] - rn[b]).sum(-1).max()/2 <= radius:
                        actor = int(g.seat[o])
                        reach = (rn[a, actor] > 0) & (rn[b, actor] > 0)
                        ranks = g.row_rank[d['policy_rows'][off[idx[a]]:off[idx[a] + 1]]][g.row_obs[d['policy_rows'][off[idx[a]]:off[idx[a] + 1]]] == o]
                        use = reach[ranks]
                        if use.any():
                            out.append(float(.5*np.abs(pols[a][use] - pols[b][use]).sum(-1).mean()))
    out = np.asarray(out)
    if len(out) > cap:
        out = rng.choice(out, cap, replace=False)
    return dict(pairs=int(len(out)), tv_mean=float(out.mean()) if len(out) else None,
                tv_q90=float(np.quantile(out, .9)) if len(out) else None, share_above_0_1=float(np.mean(out > .1)) if len(out) else None)


def imitation(net, data, split):
    g = net.game
    sel = lambda d: (d['split'] == SPLITS.index(split)) & (d['kind'] == KINDS.index('search')) & (np.arange(len(d['split'])) % 5 == 0)
    S = SearchRows(net, data, sel)
    obs, n = S.obs, len(S)
    with torch.no_grad():
        compat = tuple(torch.from_numpy(c[obs]) for c in net.factors) if net.factors is not None else torch.from_numpy(g.chance[obs])
        out = net.net(g.features.subset(torch.from_numpy(obs)), compat, torch.from_numpy(net.type_mask[obs]),
                      torch.from_numpy(g.legal[obs]), torch.from_numpy(S.ranges.astype(float)), need_joint=False)
    pol = out['policy'].numpy()[np.arange(n), g.seat[obs]]
    kl = (np.where(S.policy > 0, S.policy*np.log(np.maximum(S.policy, 1e-300)/np.maximum(pol, 1e-300)), 0)).sum(-1)
    kl = (kl*S.pweight).sum(-1)/np.maximum(S.pweight.sum(-1), 1)
    depth = np.array([g.depth[o] - g.depth[int(data[c]['observation'][k])] for o, (c, k) in zip(obs, S.source)])
    return {f'd+{j}': dict(rows=int((depth == j).sum()), kl=float(kl[depth == j].mean())) for j in np.unique(depth)}


def memorize(steps=(1000, 3000)):
    import numpy as np
    from native_search import load
    from search_evaluation import Context
    from search_training import Trainer, train_select
    ns = load()
    data = load_contexts('leduc', ['d2'])
    d = data['d2']
    out = {}
    for name, only_boundary in (('all rows', False), ('boundary rows only', True)):
        keep = np.flatnonzero(train_select(d) & ((d['observation'] == 8) if only_boundary else True))[:40]
        tr = Trainer('leduc', 0, 'search', data=data, recipe=dict(fits=1, steps=128, batch=256))
        S = SearchRows(tr.frozen, data, lambda dd: np.isin(np.arange(len(dd['split'])), keep))
        if only_boundary:
            b = np.flatnonzero(S.obs == 8)
            for f in ('obs', 'ranges', 'policy', 'pweight', 'values', 'vweight', 'weights'):
                setattr(S, f, getattr(S, f)[b])
        tr.search = S
        opt = torch.optim.Adam(tr.net.parameters(), lr=1e-3)
        batch = tr.search_batch(len(S.obs))
        ctx = Context(ns, 'leduc')
        rec = []
        for j in range(1, max(steps) + 1):
            opt.zero_grad()
            total, terms = tr.loss(batch, True)
            total.backward()
            opt.step()
            if j in steps:
                gaps = []
                with torch.no_grad():
                    for k in keep:
                        o = int(d['observation'][k])
                        r0, r1 = ctx.native('d2', o, d['range'][k])
                        st = list(ctx.boundary['d2']).index(o)
                        pol = tr.frozen.reconstruct(ctx.boundary['d2'], [dict(state=st, observation=o, range0=r0, range1=r1)],
                                                    ctx.rows['d2'])[0][0]
                        gaps.append(ctx.local['d2'].check(o, r0, r1, np.ascontiguousarray(pol))['gap'])
                g = np.array(gaps)
                rec.append(dict(steps=j, rows=int(len(S.obs)), policy_kl=float(terms['policy']),
                                gap_median=float(np.nanmedian(g)), accepted=float(np.nanmean(g <= 1e-2))))
        out[name] = rec
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', default='leduc')
    parser.add_argument('--arms', default='original,mixed,mixed-ref')
    parser.add_argument('--memorize', action='store_true')
    args = parser.parse_args()
    if args.memorize:
        res = memorize()
        (OUT/'memorize-leduc.json').write_text(json.dumps(res, indent=1) + '\n')
        print(json.dumps(res, indent=1))
        return
    game = args.game
    base = FrozenNetwork(ROOT/BASES[(game, 0)])
    result = dict(game=game, continuity={})
    for name, directory in (('fresh', None), ('reference', ROOT/'results'/'native-search'/'s7'/'s7a-ref')):
        if directory is not None and not (directory/f'{game}-{CUTS[game][0]}.npz').exists():
            continue
        result['continuity'][name] = continuity(base, load_contexts(game, data_dir=directory))
    data = load_contexts(game)
    result['imitation'] = {}
    for arm in args.arms.split(','):
        playing = None if arm == 'original' else OUT/f'{game}-0-{arm}.pt.gz'
        if playing is not None and not playing.exists():
            continue
        net = FrozenNetwork(ROOT/BASES[(game, 0)], playing=playing)
        result['imitation'][arm] = {sp: imitation(net, data, sp) for sp in ('train', 'heldout')}
    (OUT/f'selection-{game}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
