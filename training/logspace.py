# SPDX-License-Identifier: BSL-1.0
"""Log-space Bayesian propagation for the exhaustive public-state games.

Realization reaches are carried as log-probabilities throughout the inference path:

    log reach_i(h, k) = sum over player i's actions on the public path of log sigma_i(a | I(k)),

    log mass(h, j, k) = log C_h(j, k) + log reach_0(h, j) + log reach_1(h, k),
    log Z(h)          = logsumexp_{j,k} log mass(h, j, k),
    joint(h, j, k)    = exp(log mass - log Z),        log range_i(h, k) = log reach_i - logsumexp_k log reach_i.

Conventions:
* -inf means a genuinely impossible event: an exact zero action probability, an illegal action, or a deal that
  chance makes incompatible with the public state. It is never produced by rounding of finite quantities.
* Finite log-probabilities are never clamped and no probability floor is introduced here.
* A public state with log Z = -inf is impossible under the strategy: its joint is all zeros and it is flagged,
  never renormalized (the probability-space convention of `negamix_nnue`).
* Values are untouched: conditional and counterfactual value semantics stay those of `Benchmark.targets`.

In float64 probability space a reach only underflows below about 1e-308; in Leduc the smallest teacher reach
is about 1e-21, so wherever probability-space propagation is numerically reliable the two agree to rounding
(`test_logspace`). The difference matters for long histories and repeated rare actions.
"""

import numpy as np
from scipy.special import logsumexp

NEG_INF = -np.inf


def safe_log(p):
    """log p with log 0 = -inf exactly (no warnings, no clamping)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, NEG_INF)
    np.log(p, out=out, where=p > 0)
    return out


def log_dense(game, logp):
    """Row log-policies [rows, A] -> dense [N, T, A]; unused entries -inf."""
    out = np.full((len(game.seat), game.channels, logp.shape[1]), NEG_INF)
    out[game.row_obs, game.row_rank] = logp
    return out


def log_inputs(game, logp):
    """Log realization reach of every private type of both players at every public state: [N, 2, T].
    Reaches are accumulated additively along the public path (root reach = 1, log 0)."""
    reach = np.zeros((len(game.seat), 2, game.channels))
    dense = log_dense(game, logp)
    prefix = getattr(game, 'type_prefix', None)      # games whose private types grow at chance events (LD6)
    for group in game.levels:
        for obs in group:
            previous, action = game.parent[obs]
            if previous < 0:
                continue
            actor = game.seat[previous]
            if prefix is None:
                reach[obs] = reach[previous]
                reach[obs, actor] += dense[previous, :, action]
            else:
                for s in (0, 1):
                    reach[obs, s] = reach[previous, s, prefix[obs, s]]
                reach[obs, actor] += dense[previous, prefix[obs, actor], action]
    return reach


def log_compatibility(game):
    return safe_log(game.chance)


def log_posterior(game, log_reach):
    """Joint public belief from log reaches: returns (joint [N, T, T], log Z [N], log joint [N, T, T]).
    The log joint keeps posterior ratios that probability space cannot represent; impossible states
    (log Z = -inf) get an all-zero joint and an all -inf log joint."""
    log_mass = log_compatibility(game) + log_reach[:, 0, :, None] + log_reach[:, 1, None, :]
    log_z = logsumexp(log_mass, axis=(1, 2))
    possible = np.isfinite(log_z)
    joint = np.zeros_like(log_mass)
    log_joint = np.full_like(log_mass, NEG_INF)
    log_joint[possible] = log_mass[possible] - log_z[possible, None, None]
    joint[possible] = np.exp(log_joint[possible])
    return joint, log_z, log_joint


def type_mask(game):
    return np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)


def log_ranges(game, log_reach):
    """Normalized log ranges per player (types incompatible with the public state are -inf);
    returns (log ranges [N, 2, T], defined [N, 2]). Undefined ranges (all own reach -inf) stay -inf."""
    masked = np.where(type_mask(game), log_reach, NEG_INF)
    total = logsumexp(masked, axis=-1, keepdims=True)
    defined = np.isfinite(total[..., 0])
    out = np.full_like(masked, NEG_INF)
    np.subtract(masked, total, out=out, where=defined[..., None] & np.isfinite(masked))
    return out, defined


def ranges_from_log(log_ranges_):
    return np.exp(log_ranges_)


def log_mix(log_p, log_q, eps):
    """log((1 - eps) p + eps q), computed with log-add-exp; eps in [0, 1)."""
    if eps == 0:
        return np.array(log_p, dtype=float, copy=True)
    return np.logaddexp(np.log1p(-eps) + log_p, np.log(eps) + log_q)


def log_softmax_masked(x, legal):
    """Row-wise log-softmax over legal entries; illegal entries -inf."""
    z = np.where(legal, x, NEG_INF)
    return z - logsumexp(z, axis=-1, keepdims=True)


def posterior_ratio_bound(delta):
    """Posterior ratio bound for strictly positive reaches.

    If the log realization reach of every history (both players' reaches combined; chance is exact) is
    approximated with error at most delta, every joint posterior entry satisfies

        exp(-2 delta) <= predicted / exact <= exp(2 delta):

    the numerator log mass moves by at most delta and log Z, a log-sum-exp of terms each moved by at most
    delta, moves by at most delta. The bound is tight (one entry +delta, all others -delta, in the limit of a
    vanishing exact mass on that entry). Consequences used in the diagnostics:
    * one player's normalized range, with that player's per-type log-reach errors <= delta: exp(+-2 delta);
    * the joint with each player's per-type log-reach errors <= delta: the history error is <= 2 delta, so
      exp(+-4 delta)."""
    return np.exp(-2*delta), np.exp(2*delta)
