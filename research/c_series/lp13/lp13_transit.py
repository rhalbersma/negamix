# SPDX-License-Identifier: BSL-1.0
"""Tabular transit fixture for docs/lp13-strategic-projection.md: softmax-logit gradient descent from one exact
equilibrium (start) to another (target) under different supervision losses. Tabular = unlimited capacity, no shared
representation, exact inputs: any exploitability valley is caused by equilibrium selection plus the loss alone.

    PYTHONPATH=<checkout>/training python lp13_transit.py <checkout> [game]
"""
import sys, unittest.mock as _m
for _n in ('torch', 'torch.nn', 'torch.nn.functional', 'torch.optim'):
    sys.modules.setdefault(_n, _m.MagicMock())
from pathlib import Path
import numpy as np
from four_quadrant_cfr import materialized
from generic_neural_tree import forward, best_responses

ROOT = Path(sys.argv[1]); GAME = sys.argv[2] if len(sys.argv) > 2 else 'lp13'

def nc(p, tree): return max(0., float(best_responses(p, tree).sum()) / 2.) * 1000.

def own_reach(p, g):
    r = forward(p, g.data); reps = g.data[6]
    return r[reps, g.seats]

def softmax(z, mask):
    z = np.where(mask, z, -np.inf); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def run(g, start, target, mode, steps=3000, lr=2., every=100, smooth=1e-6):
    k = g.counts; mask = np.arange(start.shape[1])[None, :] < k[:, None]
    z = np.log(np.where(mask, np.maximum(start, smooth), 1.))                      # network-like smoothed start
    xs, xt = own_reach(start, g), own_reach(target, g)
    xs = xs / xs.max(); xt = xt / xt.max(); anchor = softmax(z, mask)
    path = []
    for s in range(steps + 1):
        b = softmax(z, mask)
        if s % every == 0: path.append(nc(b, g.data))
        t = min(1., s / (0.6 * steps))                                            # ramp for the anchored target
        if mode == 'teacher-weighted':   w, tgt = xt, target
        elif mode == 'unweighted':       w, tgt = np.ones_like(xt), target
        elif mode == 'student-weighted': w, tgt = own_reach(b, g) / max(own_reach(b, g).max(), 1e-300), target
        else:                                                                     # realization-anchored interpolation
            num = (1 - t) * xs[:, None] * anchor + t * xt[:, None] * target; den = num.sum(1, keepdims=True)
            w = ((1 - t) * xs + t * xt); tgt = np.where(den > 0, num / np.maximum(den, 1e-300), target)
        z -= lr * w[:, None] * (b - tgt) * mask                                    # gradient of sum_I w_I CE(tgt_I, b_I)
    return np.array(path)

if __name__ == '__main__':
    g = materialized(GAME); d = ROOT / 'results' / 'leduc-ranks' / GAME
    lp = np.load(d / 'equilibrium.npz')['policy']
    nrm = lambda a: a / np.where(a.sum(1, keepdims=True) > 0, a.sum(1, keepdims=True), 1)
    pd = nrm(np.load(d / 'pdcfr+.npz')['average']); cf = nrm(np.load(d / 'cfr+.npz')['average'])
    print(f'{GAME}: tabular transit, 3000 logit-GD steps (lr 2 < 4 = stability limit of softmax CE, start smoothed at 1e-6), NC in mBB at every 100 steps;'
          ' reported: start, max along path, step of max, end')
    for lab, a, b in (('LP -> PDCFR+', lp, pd), ('CFR+ -> PDCFR+', cf, pd), ('LP -> LP (same selection)', lp, lp)):
        for mode in ('teacher-weighted', 'student-weighted', 'unweighted', 'anchored'):
            p = run(g, a, b, mode)
            print(f'   {lab:26s} {mode:17s}: start {p[0]:7.3f}  max {p.max():7.3f} (step {100 * p.argmax():4d})  end {p[-1]:7.3f}'
                  f'   path {" ".join(f"{v:.2g}" for v in p[::5])}', flush=True)
