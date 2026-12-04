# SPDX-License-Identifier: BSL-1.0
"""Coherent (all rows at the same rate t) paths between two exact LP13 equilibria: behavioural, logit-geometric and
realization interpolation. Companion of lp13_transit.py (row-independent tabular descent).

    PYTHONPATH=<checkout>/training python lp13_geodesic.py <checkout> [game]
"""
import sys, unittest.mock as _m
for _n in ('torch', 'torch.nn', 'torch.nn.functional', 'torch.optim'):
    sys.modules.setdefault(_n, _m.MagicMock())
from pathlib import Path
import numpy as np
from four_quadrant_cfr import materialized
from lp13_transit import nc, own_reach

ROOT = Path(sys.argv[1]); GAME = sys.argv[2] if len(sys.argv) > 2 else 'lp13'
g = materialized(GAME); d = ROOT / 'results' / 'leduc-ranks' / GAME
nrm = lambda a: a / np.where(a.sum(1, keepdims=True) > 0, a.sum(1, keepdims=True), 1)
lp = np.load(d / 'equilibrium.npz')['policy']; pd = nrm(np.load(d / 'pdcfr+.npz')['average'])
cf = nrm(np.load(d / 'cfr+.npz')['average'])
mask = np.arange(lp.shape[1])[None, :] < g.counts[:, None]
print(f'{GAME}: NC (mBB) along coherent paths, t = 0.1 ... 0.9')
for lab, a, b in (('LP -> PDCFR+', lp, pd), ('CFR+ -> PDCFR+', cf, pd)):
    xa, xb = own_reach(a, g), own_reach(b, g)
    for kind in ('behavioural', 'geometric (logit)', 'realization'):
        row = []
        for t in (.1, .25, .5, .75, .9):
            if kind == 'behavioural': p = (1 - t) * a + t * b
            elif kind == 'realization':
                num = (1 - t) * xa[:, None] * a + t * xb[:, None] * b; den = num.sum(1, keepdims=True)
                p = np.where(den > 0, num / np.maximum(den, 1e-300), (1 - t) * a + t * b)
            else:
                la = np.log(np.where(mask, np.maximum(a, 1e-6), 1.)); lb = np.log(np.where(mask, np.maximum(b, 1e-6), 1.))
                z = np.where(mask, (1 - t) * la + t * lb, -np.inf); z -= z.max(1, keepdims=True); p = np.exp(z); p = p / p.sum(1, keepdims=True)
            row.append(f'{nc(p, g.data):.3g}')
        print(f'   {lab:15s} {kind:18s}: ' + ' '.join(row), flush=True)
