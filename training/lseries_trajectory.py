"""G-L0/3d Part A: trajectory-distribution audit of ``lseries_dataset.trajectory`` against persistent-deal self-play.
SPDX-License-Identifier: BSL-1.0.

Self-play semantics: one private deal (h0, h1) ~ C is drawn per episode and persists; each acting seat plays its
own type's action probabilities.  The public-state probability under a fixed behaviour profile sigma is then

    P(n) = sum_{h0,h1} C[h0,h1] pi_0(n | h0) pi_1(n | h1) = r_0(n)^T C r_1(n)            (closed form)

with r_s(n) the own reach products from all-ones root ranges (the PBS ranges).  The conditional deal distribution
at n is the Bayes posterior  C * outer(r_0, r_1) / P(n).

The G-L0/3c generator (``deal='uniform_type'``) instead redraws the acting type uniformly at every decision, so a
public action a is taken with probability mean_h sigma(a | h).  That is neither self-play nor a stated coverage
distribution: it ignores the acting seat's posterior and can take actions of probability zero under the current
PBS (zero-probability public states, empty ranges).

This module provides three independent computations: explicit deal enumeration, the closed form, and samplers;
plus an exact enumeration of the re-solving generator's path distribution (branching over the sampled iteration).
"""

import numpy as np
from scipy.stats import chi2

from lseries_kernel import IterationSampler, Solver, Subgame, reaches


def random_profile(tree, rng, zero_frac=0.):
    """Fixed behaviour profile on every decision node; with zero_frac, some (type, action) entries are exactly 0."""
    out = {}
    for n in range(len(tree.actor)):
        if tree.actor[n] < 0:
            continue
        k = len(tree.children[n])
        p = rng.dirichlet(np.ones(k), size=tree.hands)
        if zero_frac > 0. and k > 1:
            z = rng.random(p.shape) < zero_frac
            z[np.arange(tree.hands), rng.integers(k, size=tree.hands)] = False   # keep one action per type
            p = np.where(z, 0., p)
            p /= p.sum(1, keepdims=True)
        out[n] = p
    return out


def occupancy_closed(tree, profile):
    R = reaches(Subgame(tree, 0), np.ones((2, tree.hands)), profile)
    C = tree.chance
    return np.array([R[n][0] @ C @ R[n][1] for n in range(len(tree.actor))]), R


def occupancy_enumerated(tree, profile):
    """Independent: explicit loop over deals and a depth-first walk with scalar probabilities."""
    P = np.zeros(len(tree.actor))
    post = np.zeros((len(tree.actor), tree.hands, tree.hands))
    for h0 in range(tree.hands):
        for h1 in range(tree.hands):
            c = tree.chance[h0, h1]
            if c <= 0.:
                continue
            stack = [(0, c)]
            while stack:
                n, p = stack.pop()
                P[n] += p
                post[n, h0, h1] += p
                if tree.actor[n] < 0:
                    continue
                h = (h0, h1)[tree.actor[n]]
                for a, ch in enumerate(tree.children[n]):
                    stack.append((ch, p * profile[n][h, a]))
    return P, post


def occupancy_uniform_type(tree, profile):
    """Exact public-node distribution of the G-L0/3c per-decision uniform-type sampler under a fixed profile."""
    P = np.zeros(len(tree.actor))
    P[0] = 1.
    for n in range(len(tree.actor)):             # nodes are created in DFS pre-order: parents first
        if tree.actor[n] >= 0:
            for a, ch in enumerate(tree.children[n]):
                P[ch] += P[n] * profile[n][:, a].mean()
    return P


def sample_terminals(tree, profile, n, rng, mode):
    """Counts of terminal nodes and of (node, deal) visits; mode 'persistent' or 'uniform_type'."""
    H = tree.hands
    term = np.zeros(len(tree.actor))
    visits = np.zeros((len(tree.actor), H, H))
    flat = tree.chance.ravel() / tree.chance.sum()
    for _ in range(n):
        d = int(rng.choice(H * H, p=flat))
        h = (d // H, d % H)
        node = 0
        while True:
            visits[node, h[0], h[1]] += 1
            if tree.actor[node] < 0:
                term[node] += 1
                break
            s = tree.actor[node]
            typ = h[s] if mode == 'persistent' else int(rng.integers(H))
            a = int(rng.choice(len(tree.children[node]), p=profile[node][typ]))
            node = tree.children[node][a]
    return term, visits


def chisquare(counts, probs, min_expected=5.):
    counts, probs = np.asarray(counts, float).ravel(), np.asarray(probs, float).ravel()
    N = counts.sum()
    exp = N * probs
    big = exp >= min_expected
    if (~big).any():
        o = np.r_[counts[big], counts[~big].sum()]
        e = np.r_[exp[big], exp[~big].sum()]
    else:
        o, e = counts[big], exp[big]
    keep = e > 0
    stat = float((((o - e) ** 2)[keep] / e[keep]).sum())
    df = int(keep.sum()) - 1
    impossible = float(counts[probs <= 0.].sum())                    # observed mass on probability-zero cells
    return dict(stat=stat, df=df, p=float(chi2.sf(stat, df)) if df > 0 else 1., impossible=impossible)


# ---------------------------------------------------------------- exact distribution of the re-solving generator

def range_key(r):
    return tuple(np.round(np.asarray(r).ravel(), 12))


class SolveCache:
    """Deterministic memo of the generator's per-subgame solves (same Solver, same inputs ⇒ same profiles)."""

    def __init__(self, tree, horizon, T, oracle):
        self.tree, self.horizon, self.T, self.oracle, self.store = tree, horizon, T, oracle, {}

    def __call__(self, node, r):
        key = (node, r.tobytes())
        if key not in self.store:
            self.store[key] = Solver(Subgame(self.tree, node, self.horizon), r, oracle=self.oracle).run(self.T)
        return self.store[key]


def exact_generator(tree, cache, deal='persistent', sampler='played_only', max_subgames=None):
    """Exact probability of every recorded path signature (sequence of (node, ranges)) of the generator."""
    C, T = tree.chance, cache.T
    w = IterationSampler(sampler).weights(T)
    out = {}

    def emit(sig, p):
        out[sig] = out.get(sig, 0.) + p

    def rec(node, r, p, sig, nsub):
        if (tree.actor[node] < 0 or (nsub > 0 and (r[0].sum() <= 0 or r[1].sum() <= 0))
                or (max_subgames is not None and nsub == max_subgames)):
            emit(sig, p)
            return
        solver = cache(node, r)
        for t, wt in enumerate(w):
            if wt > 0:
                walk(node, r, p * wt, sig, solver.profile(t), nsub)

    def walk(cur, r, p, sig, prof, nsub):
        if cur not in prof:
            rec(cur, r, p, sig, nsub + 1)
            return
        sig = sig + ((cur, range_key(r)),)
        s = tree.actor[cur]
        z = r[0] @ C @ r[1]
        for a, ch in enumerate(tree.children[cur]):
            r2 = r.copy()
            r2[s] = r2[s] * prof[cur][:, a]
            pa = (r2[0] @ C @ r2[1]) / z if deal == 'persistent' else prof[cur][:, a].mean()
            if pa > 0.:
                walk(ch, r2, p * pa, sig, prof, nsub)

    rec(0, np.ones((2, tree.hands)), 1., (), 0)
    return out


def signature(path):
    return tuple((n, range_key(r)) for n, r in path)
