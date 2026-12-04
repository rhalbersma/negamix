"""F2 (I1) as specified: chi-square over 2**20 LD4 rollouts from the env stream. SPDX-License-Identifier: BSL-1.0.

A rollout draws the deal and every action from the ``env`` stream under a fixed random profile and records the
terminal (public terminal node, die0, die1).  Exact cell probabilities are chance x both reaches.  Cells with
expected count < 5 are pooled (one pooled cell).  Also checks that no other stream was drawn.
"""

import json
import sys
import time

import numpy as np
from scipy.stats import chisquare

from lseries_kernel import PublicTree, Subgame, reaches
from lseries_rng import Streams


def run(n=1 << 20, entropy=20261208, chunk=1 << 16):
    tree = PublicTree()
    sub = Subgame(tree, 0)
    rng0 = np.random.default_rng(99)
    sigma = {}
    for nd in sub.decisions:
        p = rng0.random((4, len(tree.children[nd]))) + .05
        sigma[nd] = p / p.sum(1, keepdims=True)
    R = reaches(sub, np.ones((2, 4)), sigma)
    terms = sub.terminals
    index = {t: k for k, t in enumerate(terms)}
    exact = np.array([[tree.chance[a, b] * R[t][0][a] * R[t][1][b] for a in range(4) for b in range(4)] for t in terms]).ravel()
    st = Streams(entropy)
    env = st['env']
    counts = np.zeros(len(terms) * 16, dtype=np.int64)
    start = time.time()
    done = 0
    while done < n:
        m = min(chunk, n - done)
        deal = env.integers(0, 16, m)
        h = np.stack([deal // 4, deal % 4])
        node = np.zeros(m, dtype=np.int64)
        u = env.random((10, m))
        for depth in range(10):
            live = tree.actor[node] >= 0
            if not live.any():
                break
            for nd in np.unique(node[live]):
                sel = np.flatnonzero(node == nd)
                actor = tree.actor[nd]
                cdf = np.cumsum(sigma[nd][h[actor, sel]], axis=1)
                a = (u[depth, sel][:, None] > cdf).sum(1)
                a = np.minimum(a, cdf.shape[1] - 1)
                node[sel] = np.asarray(tree.children[nd])[a]
        cell = np.array([index[t] for t in node]) * 16 + h[0] * 4 + h[1]
        counts += np.bincount(cell, minlength=len(counts))
        done += m
    expected = exact * n
    big = expected >= 5
    obs = np.r_[counts[big], counts[~big].sum()]
    exp = np.r_[expected[big], expected[~big].sum()]
    p = chisquare(obs, exp).pvalue
    return dict(rollouts=n, entropy=entropy, cells=int(len(exact)), cells_tested=int(big.sum()) + 1,
                exact_total=float(exact.sum()), pvalue=float(p), passed=bool(p > 1e-3),
                draws={k: st[k].draws for k in ('env', 'iteration', 'search', 'replay', 'model')},
                seconds=time.time() - start)


if __name__ == '__main__':
    out = run()
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(out)
