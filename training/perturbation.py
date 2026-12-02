# SPDX-License-Identifier: BSL-1.0
"""Controlled perturbations of a strategy, computed in log space.

    sigma~(a | I) = (1 - eps) sigma(a | I) + eps q(a | I),

* uniform:  q = uniform over the legal actions (the PR #64 trembling hand);
* quantal:  q = q_tau(a | I) = softmax_a(Q(I, a) / tau), Q the conditional action values of player i's type at the
            public state (in units of the game's maximum payoff, `Benchmark.scale`).

This is a quantal *perturbation* of a CFR strategy: the strategic target sigma stays the CFR strategy and the
logit response only shapes where the eps-mass goes. It is not a quantal response equilibrium, in which the
strategy itself would be a fixed point of the logit response; nothing here solves for one.

Action values: `action_values(game, sigma)` gives the exact conditional action values of sigma by exhaustive
evaluation (`Benchmark.targets`). Who supplies sigma decides the information condition:
* oracle-assisted: the frozen teacher's strategy (hidden teacher information; labelled `oracleQ`);
* self-evaluated:  the network's own untrembled learned-belief policy, evaluated exactly on the game tree (no
  teacher information; the same exhaustive machinery the own-strategy belief context already uses).
Rows whose counterfactual mass is zero have no defined conditional action value; their q is uniform (labelled
in `action_values`' `defined`).
"""

import numpy as np

from logspace import log_mix, log_softmax_masked, safe_log


def legal_rows(game, width):
    return game.legal[game.row_obs][:, :width]


def action_values(game, sigma):
    """Exact conditional action values Q(I, a) of strategy sigma for every row (acting player's type at its
    public state): ([rows, A] in units of the maximum payoff, defined [rows])."""
    t = game.targets(sigma)
    rows = (game.row_obs, game.seat[game.row_obs], game.row_rank)
    q = t.conditional[rows][:, 1:1 + sigma.shape[1]]
    defined = t.opponent_mass[rows] > 0
    return q, defined


class Perturbation:
    def __init__(self, kind='uniform', eps=0., tau=0.):
        if kind not in ('uniform', 'quantal'):
            raise ValueError(kind)
        if kind == 'quantal' and not tau > 0:
            raise ValueError('quantal perturbation needs tau > 0')
        self.kind, self.eps, self.tau = kind, eps, tau

    def log_component(self, game, width, values=None):
        """log q rows: uniform, or log-softmax(Q / tau) where Q is defined (uniform elsewhere)."""
        legal = legal_rows(game, width)
        uniform = log_softmax_masked(np.zeros(legal.shape), legal)
        if self.kind == 'uniform':
            return uniform
        q, defined = values
        quantal = log_softmax_masked(q/self.tau, legal)
        return np.where(defined[:, None], quantal, uniform)

    def log_apply(self, game, log_p, values=None):
        """log((1 - eps) p + eps q) row-wise; illegal actions stay -inf."""
        if self.eps == 0:
            return np.array(log_p, dtype=float, copy=True)
        return log_mix(log_p, self.log_component(game, log_p.shape[1], values), self.eps)

    def apply(self, game, p, values=None):
        """Probability-space result of `log_apply` (computed in log space)."""
        return np.exp(self.log_apply(game, safe_log(p), values))
