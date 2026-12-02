# SPDX-License-Identifier: BSL-1.0
"""Local occupation-flow CFR controls for the cash-game benchmark."""

from numba import njit
import numpy as np


MODES = ('cfr+', 'dcfr+', 'pdcfr+', 'h', 'b', 'bh')


@njit
def sender_q(sender, receiver, contest, continuation, q):
    n, k = continuation.shape
    out = np.zeros_like(sender)
    next_value = 0.
    for j in range(n-1, -1, -1):
        value = 0.
        for x in range(21):
            own_value = 0.
            for m in range(k):
                d = receiver[j, m, 0]
                out[j, x, m] = d*contest[x, m]+(1-d)*continuation[j, m]
                own_value += sender[j, x, m]*out[j, x, m]
            if j+1 < n:
                out[j, x, k] = next_value
                own_value += sender[j, x, k]*next_value
            value += q[x]*own_value
        next_value = value
    return out


@njit
def sender_flow(sender, contest, q):
    n, _, width = sender.shape
    k = width-1
    flux = np.empty_like(sender)
    challenged = np.zeros((n, k))
    signals = np.zeros((n, k))
    carry = 1.
    for j in range(n):
        later = 0.
        for x in range(21):
            reach = q[x]*carry
            for m in range(width):
                mass = reach*sender[j, x, m]
                flux[j, x, m] = mass
                if m < k:
                    signals[j, m] += mass
                    challenged[j, m] += mass*contest[x, m]
                else:
                    later += mass
        carry = later
    return flux, challenged, signals


@njit
def row_multiplier(base, gain, legal):
    def score(lam):
        result = 0.
        for a in range(legal):
            result += gain[a]*max(0., base[a]+lam*gain[a])
        return result

    if score(1.) >= 0.:
        return 1.
    lo, hi = 1., 2.
    for _ in range(80):
        if score(hi) >= 0.:
            break
        hi *= 2.
    for _ in range(54):
        mid = (lo+hi)/2
        if score(mid) >= 0.:
            hi = mid
        else:
            lo = mid
    return hi


@njit
def predict(old, regret, gain, legal, d, lam, monotone):
    # The contiguous trailing action axis supports both participants.
    shape = regret.shape
    out = np.zeros_like(regret.reshape((-1, shape[-1])))
    r = regret.reshape(out.shape)
    g = gain.reshape(out.shape)
    p = old.reshape(out.shape)
    for i in range(len(r)):
        k = legal[i]
        alpha = row_multiplier(d*r[i], g[i], k) if monotone else lam
        total = 0.
        for a in range(k):
            out[i, a] = max(0., d*r[i, a]+alpha*g[i, a])
            total += out[i, a]
        for a in range(k):
            if total > 0.:
                out[i, a] /= total
            else:
                out[i, a] = p[i, a] if monotone else 1./k
    return out.reshape(shape)


@njit
def centered(q, policy, legal):
    shape = q.shape
    values = q.reshape((-1, shape[-1]))
    p = policy.reshape(values.shape)
    out = np.zeros_like(values)
    for i in range(len(p)):
        baseline = 0.
        origin = values[i, 0]
        for a in range(legal[i]):
            baseline += p[i, a]*(values[i, a]-origin)
        for a in range(legal[i]):
            out[i, a] = values[i, a]-origin-baseline
    return out.reshape(shape)


@njit
def advance(state, contest, continuation, q, begin, end, mode, account, accepted, precision):
    x, y, rx, ry, ax, ay = state
    n, k = continuation.shape
    legal_x = np.full(n*21, k+1)
    legal_x[-21:] = k
    legal_y = np.full(n*k, 2)
    legal_y[k-1:n*k:k] = 1
    gamma = 1 if mode == 0 else (4 if mode == 1 else 5)
    alpha = 1.5 if mode == 1 else 2.3
    for t in range(begin+1, end+1):
        previous = (t-1)**alpha
        factor = 1. if mode == 0 else previous/(1+previous)
        now = t**alpha
        discounted = now/(1+now) if mode >= 2 else 1.
        fade = ((t-1)/t)**gamma
        baseline_flow, _, _ = sender_flow(x, contest, q)
        ax[:] = fade*ax+baseline_flow
        ay[:] = fade*ay+y
        old_x = x.copy()
        qx = sender_q(x, y, contest, continuation, q)
        gx = centered(qx, x, legal_x)
        rx[:] = np.maximum(0., factor*rx+gx)
        preferred_half = mode == 3 or mode == 5
        guarded = mode >= 4
        for trial in range(3 if guarded else 1):
            fallback = trial == 2
            half = preferred_half if trial == 0 else not preferred_half
            multiplier = 0. if mode < 2 else (discounted/2 if half else 1.)
            proposal = predict(old_x, rx, gx, legal_x, discounted, multiplier, fallback)
            flux, contested, mass = sender_flow(proposal, contest, q)
            if guarded:
                product = flux*gx
                after = fade*account+product.sum()
                if after < 0. and not fallback:
                    continue
                if after < 0.:
                    tol = 64*np.finfo(np.float64).eps*(np.abs(product).sum()+np.abs(qx).sum())
                    if after < -tol:
                        raise RuntimeError('negative monotone account')
                    precision[0] += 1.
                    precision[1] = max(precision[1], -after)
                account = max(0., after)
                accepted[2 if fallback else int(half)] += 1
            x[:] = proposal
            break
        qy = np.empty_like(y)
        qy[:, :, 0] = -contested
        qy[:, :, 1] = -mass*continuation
        gy = centered(qy, y, legal_y)
        ry[:] = np.maximum(0., factor*ry+gy)
        lam = 0. if mode < 2 else (discounted/2 if preferred_half else 1.)
        y[:] = predict(y, ry, gy, legal_y, discounted, lam, False)
    return account


def initial(throws, claims):
    x = np.full((throws, 21, claims+1), 1./(claims+1))
    x[-1, :, -1] = 0.
    x[-1, :, :-1] = 1./claims
    y = np.full((throws, claims, 2), .5)
    y[:, -1] = [1., 0.]
    return x, y, np.zeros_like(x), np.zeros_like(y), np.zeros_like(x), np.zeros_like(y)


def readout(state, average):
    x, y, _, _, ax, ay = state
    if not average:
        return x, y[:, :, 0]
    sx, sy = ax.sum(axis=-1, keepdims=True), ay.sum(axis=-1, keepdims=True)
    px = np.divide(ax, sx, out=x.copy(), where=sx > 0)
    py = np.divide(ay, sy, out=y.copy(), where=sy > 0)
    return px, py[:, :, 0]
