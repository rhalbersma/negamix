# SPDX-License-Identifier: BSL-1.0
"""Alternating PDCFR+ on matrix games, transcribing optimizer.hpp apply_seat (Kind 3).

Records every quantity the proof ledger names, so the ledger's identities and
inequalities can be checked step by step. Float64; tolerances are relative.
"""
import numpy as np

ALPHA, GAMMA = 2.3, 5


def disc(prev, alpha=ALPHA):
    return 0. if prev <= 0 else prev**alpha / (prev**alpha + 1.)


class Seat:
    def __init__(self, n):
        self.n = n
        self.p = np.full(n, 1. / n)
        self.R = np.zeros(n)
        self.Z = None          # prediction that produced p (None before t=2)
        self.avg = np.zeros(n)
        self.log = []

    def update(self, Q, t):
        """One apply_seat row update at regret clock t, average clock t."""
        fade = ((t - 1.) / t) ** GAMMA
        dprev, dcur = disc(t - 1), disc(t)
        self.avg = fade * self.avg + self.p
        g = Q - self.p @ Q
        b = dprev * self.R
        Rn = np.maximum(0., b + g)
        k = np.maximum(0., -b - g)
        Zn = np.maximum(0., dcur * Rn + g)
        s = Zn.sum()
        pn = Zn / s if s > 0 else np.full(self.n, 1. / self.n)
        self.log.append(dict(t=t, p=self.p.copy(), g=g, b=b, R=Rn, k=k,
                             Z=None if self.Z is None else self.Z.copy(),
                             Zn=Zn, pn=pn, d=dcur, dprev=dprev))
        self.R, self.Z, self.p = Rn, Zn, pn


def run(M, T):
    """Player 0 (rows) maximizes x^T M y, updates first; player 1 sees x_{t+1}."""
    X, Y = Seat(M.shape[0]), Seat(M.shape[1])
    xs, ys = [X.p.copy()], [Y.p.copy()]
    for t in range(1, T + 1):
        X.update(M @ Y.p, t)
        Y.update(-(M.T @ X.p), t)
        xs.append(X.p.copy()); ys.append(Y.p.copy())
    return X, Y, np.array(xs), np.array(ys)   # xs[t] = x_{t+1} for t>=0 index shift


def nashconv(M, x, y):
    return (M @ y).max() - (x @ M).min()
