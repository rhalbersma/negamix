"""Incremental LD6 private-history log factors. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
import sys

import numpy as np

from ld6 import FACES, actions, seat


@dataclass(frozen=True, slots=True)
class LogFactor:
    # Float factors carry support in -inf; integer factors store a packed mask.
    values: np.ndarray
    support: np.ndarray | None
    quantum: float
    error: float = 0.0

    @classmethod
    def encode(cls, logs, mode, error=0.0):
        live = np.isfinite(logs)
        centered = np.full(logs.shape, -np.inf)
        if live.any():
            centered[live] = logs[live] - logs[live].max()
        if mode == 'exact':
            return cls(centered, None, 0., error)
        quantum = 1 / 256 if mode == 'fine' else 1 / 8
        codes = np.rint(-centered[live] / quantum)
        largest = codes.max(initial=0)
        if mode == 'clipped':
            values = np.zeros(logs.size, dtype=np.uint8)
            values[live] = np.minimum(codes, 255)
            return cls(values, np.packbits(live), quantum,
                       np.inf if largest > 255 else error + quantum)
        if mode not in ('adaptive', 'fine'):
            raise ValueError(mode)
        if largest > 65535:
            # Preserve the already accumulated error; this step adds no quantization.
            return cls(centered, None, 0., error)
        dtype = np.uint8 if largest <= 255 and mode == 'adaptive' else np.uint16
        values = np.zeros(logs.size, dtype=dtype)
        values[live] = codes
        return cls(values, np.packbits(live), quantum, error + quantum)

    def live(self):
        if self.support is None:
            return np.isfinite(self.values)
        return np.unpackbits(self.support, count=self.values.size).astype(bool)

    def logs(self):
        if self.support is None:
            return self.values
        return np.where(self.live(), -self.quantum * self.values, -np.inf)

    def probability(self):
        values = np.exp(self.logs())
        total = values.sum()
        return values / total if total else values

    def observe(self, likelihood, mode):
        likelihood = np.asarray(likelihood)
        if likelihood.shape != self.values.shape or not np.all((likelihood >= 0) & (likelihood <= 1)):
            raise ValueError('action likelihoods must match the private histories and lie in [0, 1]')
        with np.errstate(divide='ignore'):
            return self.encode(self.logs() + np.log(likelihood), mode, self.error)

    def roll(self):
        # A fresh uniform die appends a base-six suffix. No requantization.
        support = None if self.support is None else np.packbits(np.repeat(self.live(), FACES))
        return LogFactor(np.repeat(self.values, FACES), support, self.quantum, self.error)

    @property
    def bytes(self):
        return sys.getsizeof(self) + sys.getsizeof(self.values) + (
            0 if self.support is None else sys.getsizeof(self.support))


def root(mode):
    return LogFactor.encode(np.zeros(FACES), mode), LogFactor.encode(np.zeros(1), mode)


def successor(parent, action, factors, likelihood, mode):
    """Update the acting seat, then append the fresh roll on accept."""
    actor = seat(parent)
    children = list(factors)
    children[actor] = factors[actor].observe(likelihood, mode)
    if action == 'accept':
        children[actor] = children[actor].roll()
    return tuple(children)


def posterior(factors):
    out = tuple(factor.probability() for factor in factors)
    if not all(p.any() for p in out):
        return tuple(np.zeros_like(p) for p in out)
    return out


def posterior_tv(left, right):
    """Joint TV in linear working memory. An undefined posterior has zero mass."""
    p, q = left
    r, s = right
    return .5 * sum(np.abs(a * q - b * s).sum() for a, b in zip(p, r))


def enumerate_factors(mode, policy, public, frontier=None):
    """Replay the supplied policy, retaining only factors on the active DFS path."""
    prefixes = None if frontier is None else {
        path[:n] for path in frontier for n in range(len(path) + 1)
    }

    def walk(path, factors):
        yield path, factors
        for slot, action in enumerate(actions(path)):
            if action != 'doubt':
                token = 0 if action == 'accept' else action
                child = path + (token,)
                if child in public and (prefixes is None or child in prefixes):
                    likelihood = policy(path)[:, slot]
                    yield from walk(child, successor(path, action, factors, likelihood, mode))
    return walk((), root(mode))
