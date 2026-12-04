# SPDX-License-Identifier: BSL-1.0
"""Exact fixtures for docs/lp13-strategic-projection.md: equilibrium selection, range divergence, splicing and
interpolation between independently computed equilibria of Kuhn, KP13, LP3 and LP13. Tabular only; no neural fitting.

Run from a checkout of PR #105 at 42fe014 (needs its training/ modules and results/leduc-ranks/*.npz):
    PYTHONPATH=<checkout>/training python lp13_projection.py <checkout>
"""
import sys, unittest.mock as _m
for _n in ('torch', 'torch.nn', 'torch.nn.functional', 'torch.optim'):
    sys.modules.setdefault(_n, _m.MagicMock())
from pathlib import Path
import numpy as np
from four_quadrant_cfr import materialized
from generic_neural_tree import forward, best_responses

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')

def nc(p, tree):                                     # exploitability (half NashConv), game units
    return max(0., float(best_responses(p, tree).sum()) / 2.)

def setup(g):
    children, owners, info, chance = g.data[0], g.data[1], g.data[2], g.data[3]
    n = len(owners); nchance = np.zeros(n, int)
    for h in range(n):                               # children have larger indices (pre-order)
        for c in children[h]:
            if c < 0: break
            nchance[c] = nchance[h] + (owners[h] == -2)
    hist = [[] for _ in g.counts]
    for h in range(n):
        if owners[h] >= 0: hist[info[h]].append(h)
    rnd = np.array([nchance[hs[0]] for hs in hist])  # chance layers above the infoset (2 = after the board in Leduc)
    return dict(hist=[np.array(h) for h in hist], rnd=rnd, obs=g.groups[:, 0], chance=chance)

def masses(p, g, S):
    r = forward(p, g.data); joint = r[:, 0] * r[:, 1] * S['chance']
    own = r[np.arange(len(r)), np.maximum(g.data[1], 0)] * S['chance']
    m = np.array([joint[h].sum() for h in S['hist']])          # P(reach I) under the profile (public mass x range)
    o = np.array([own[h].max() if len(h) else 0. for h in S['hist']])  # own realization weight (chance-free proxy)
    return m, o

def ranges(m, g):
    obs = g.groups[:, 0]; seat = g.seats
    key = obs * 2 + seat; tot = np.bincount(key, m, minlength=key.max() + 1)
    return m / np.maximum(tot[key], 1e-300), tot[key]

def analyse(name, pA, pB, labA, labB):
    g = materialized(name); S = setup(g); u = 1000. / 1.            # mBB (Leduc) or milli-units: x 1000
    k = g.counts; mask = np.arange(pA.shape[1])[None, :] < k[:, None]
    out = [f'{name}: {len(k)} infosets; NC {labA} {nc(pA, g.data) * u:.3g}, {labB} {nc(pB, g.data) * u:.3g} (milli units)']
    mA, oA = masses(pA, g, S); mB, oB = masses(pB, g, S)
    tv = 0.5 * np.abs(pA - pB).sum(1)
    w = mB / mB.sum()                                          # infoset weights under the target (B)
    eps = 1e-6
    q = np.where(mask, np.maximum(pA, eps), 0); q = q / q.sum(1, keepdims=True)
    kl = np.where(mask & (pB > 0), pB * np.log(np.maximum(pB, 1e-300) / np.maximum(q, 1e-300)), 0).sum(1)
    out.append(f'   behaviour: mean TV unweighted {tv.mean():.3f}, reach-weighted {w @ tv:.3f}; KL({labB}||{labA}, eps 1e-6)'
               f' unweighted {kl.mean():.3f}, reach-weighted {w @ kl:.3f}; reached infosets with TV > 0.1:'
               f' {np.sum((tv > .1) & (mB > 1e-9))}/{np.sum(mB > 1e-9)}')
    sup = lambda p: np.sum((p > 1e-9) & mask) / mask.sum()
    out.append(f'   support fraction (actions with prob > 1e-9): {labA} {sup(pA):.3f}, {labB} {sup(pB):.3f};'
               f' pure reached infosets {labA} {np.mean((pA.max(1) > 1 - 1e-9)[mB > 1e-9]):.3f}, {labB} {np.mean((pB.max(1) > 1 - 1e-9)[mB > 1e-9]):.3f}')
    rA, PA = ranges(mA, g); rB, PB = ranges(mB, g)
    # range TV per (public state, acting seat), weighted by the target's public mass
    key = g.groups[:, 0] * 2 + g.seats; ks = np.unique(key)
    tvr = np.array([0.5 * np.abs(rA[key == c] - rB[key == c]).sum() for c in ks])
    pm = np.array([PB[key == c][0] for c in ks]); pm = pm / pm.sum()
    big = [(c, t) for c, t in zip(ks, tvr)]
    out.append(f'   ranges (acting seat, per public state): TV mean {tvr.mean():.3f}, public-mass-weighted {pm @ tvr:.3f},'
               f' max {tvr.max():.3f}; public states with TV > 0.1: {np.sum(tvr > .1)}/{len(ks)}')
    for r in sorted(set(S['rnd'])):
        sel = S['rnd'] == r; sk = np.isin(ks, np.unique(key[sel]))
        out.append(f'      chance layer {r}: range TV weighted {pm[sk] @ tvr[sk] / max(pm[sk].sum(), 1e-300):.3f};'
                   f' behaviour TV reach-weighted {w[sel] @ tv[sel] / max(w[sel].sum(), 1e-300):.3f}')
    # splices
    def splice(sel): p = pA.copy(); p[sel] = pB[sel]; return nc(p, g.data) * u
    res = []
    for r in sorted(set(S['rnd'])):
        res.append(f'{labA} with {labB} at chance layer {r}: {splice(S["rnd"] == r):.3g}')
    for s in (0, 1):
        res.append(f'{labA} with {labB} for seat {s} (all layers): {splice(g.seats == s):.3g}')
    out.append('   splices (NC): ' + '; '.join(res))
    # interpolation: behavioural vs realization-weighted (stays in the equilibrium set)
    row = []
    for t in (.25, .5, .75):
        pb = (1 - t) * pA + t * pB
        num = (1 - t) * oA[:, None] * pA + t * oB[:, None] * pB; den = num.sum(1, keepdims=True)
        pr = np.where(den > 0, num / np.maximum(den, 1e-300), pb)
        row.append(f't={t}: behavioural {nc(pb, g.data) * u:.3g}, realization {nc(pr, g.data) * u:.3g}')
    out.append('   interpolation NC: ' + '; '.join(row))
    # within-seat random splices by public state: equilibrium set is not closed under public-state mixing
    rng = np.random.default_rng(0); worst = 0.; obs = g.groups[:, 0]; uo = np.unique(obs)
    for _ in range(20):
        pick = set(rng.choice(uo, len(uo) // 2, replace=False)); worst = max(worst, splice(np.isin(obs, list(pick))))
    out.append(f'   random public-state splices (20 draws, half the public states from {labB}): worst NC {worst:.3g}')
    print('\n'.join(out), flush=True)

if __name__ == '__main__':
    base = ROOT / 'results' / 'leduc-ranks'
    for name in sys.argv[2:] or ('kuhn', 'kuhn13', 'lp3', 'lp13'):
        d = base / name
        lp = np.load(d / 'equilibrium.npz')['policy']
        nrm = lambda av: av / np.where(av.sum(1, keepdims=True) > 0, av.sum(1, keepdims=True), 1)
        av = {alt: nrm(np.load(d / f'{alt}.npz')['average']) for alt in ('pdcfr+', 'cfr+')}
        analyse(name, lp, av['pdcfr+'], 'LP', 'pdcfr+')
        analyse(name, lp, av['cfr+'], 'LP', 'cfr+')
        analyse(name, av['cfr+'], av['pdcfr+'], 'cfr+', 'pdcfr+')
