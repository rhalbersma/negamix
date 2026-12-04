# SPDX-License-Identifier: BSL-1.0
"""KP3 first principles: minimal self-play learners on exact three-card Kuhn poker, measured for efficiency.

Design: a learner = (counterfactual-value ESTIMATOR) x (STRATEGIC UPDATE RULE) x (POLICY REPRESENTATION).
The three factors are separated so one can be changed at a time.

Estimators (sampling ladder; contracts in docs/kp3-first-principles.md section 5):
  S0  exact         full-width exact counterfactual values (30 terminal histories)    DIAGNOSTIC, not (0,0)
  S1  chance        sampled deals, full enumeration of both players' actions          not (0,0)
  S2  external      sampled deal and opponent actions, traverser enumerates its own   not (0,0)
  S3  outcome       one sampled trajectory per game, importance-weighted              (0,0)
  S4  outcome+cv    S3 with recursive action control variates (VR-MCCFR form), baselines a running
                    trajectory-fitted infoset-action table                            (0,0)
Every estimator returns an unbiased estimate of the counterfactual action values v_sigma(I, a)
(owner perspective, chance and opponent reach included, own reach excluded) in the [obs, card, action] layout of
`autonomous_kp3`, together with honest work counters (sampled games, terminal histories evaluated).

Update rules (tabular, on logits theta or regrets):
  hedge     theta += eta * g                     (= tabular NeuRD / softmax policy gradient bypass)
  ohedge    theta += eta * (2 g_t - g_{t-1})     (optimistic Hedge; the K-series rule)
  mmd       theta += eta * (g - alpha * (theta - m)),  magnet m (uniform or moving, m += gamma (theta - m))
            (explicit magnetic mirror descent = NeuRD with logit regularization toward a magnet)
  rd        x_a *= 1 + eta (g_a - x.g)           (discrete replicator dynamics)
  cfr+      regret matching+ with linear averaging (simultaneous updates)
  pdcfr+    predictive discounted CFR+ (alpha=2.3, gamma=5 averaging)
g is always centred per infoset (mean over the two actions) before a logit update.

Exploitability is half-NashConv in native chips (`autonomous_kp3.half_nashconv`); the LP-equilibrium variance
reference threshold is 0.2473e-3.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from autonomous_kp3 import DEALS, OWNER, cfv_exact, half_nashconv, own_reach, probabilities, realization_average
from autonomous_kp3_vr import simulate_deals, os_contributions, vr_contributions

THRESHOLDS = (1e-1, 1e-2, 1e-3, .2473e-3)
SHOW = np.where(DEALS[:, 0] > DEALS[:, 1], 1., -1.)


# ---------------------------------------------------------------- exact per-deal contributions (S0 / S1)
def cfv_by_deal(sigma):
    """C[d, obs, card, a]: counterfactual action values of deal d with chance factor 1 (so cfv_exact = mean_d)."""
    C = np.zeros((6, 4, 3, 2))
    for d, (c0, c1) in enumerate(DEALS):
        s = SHOW[d]
        v3 = np.array([-1., 2 * s])
        v1 = np.array([s, sigma[3, c0] @ v3])
        v2 = np.array([1., 2 * s])
        C[d, 0, c0] = [sigma[1, c1] @ v1, sigma[2, c1] @ v2]
        C[d, 1, c1] = -sigma[0, c0, 0] * v1
        C[d, 2, c1] = -sigma[0, c0, 1] * v2
        C[d, 3, c0] = sigma[1, c1, 1] * v3
    return C


# ---------------------------------------------------------------- estimators
class Estimator:
    """Callable est(sigma, rng) -> (g[4,3,2], work dict). Work: games (sampled deals), terminals (terminal
    histories whose payoff was evaluated)."""

    def __init__(self, kind, batch=1, eps=.1, cv_rate=.25, growth=1., bmax=1 << 20):
        self.kind, self.B, self.eps, self.rate = kind, batch, eps, cv_rate
        self.B0, self.growth, self.bmax, self.calls = batch, growth, bmax, 0
        self.table = np.zeros((4, 3, 2))           # S4 infoset-action control-variate table (owner persp.)

    def __call__(self, sigma, rng):
        k = self.kind
        self.B = B = int(min(self.bmax, round(self.B0 * self.growth ** self.calls)))   # geometric batch schedule
        self.calls += 1
        if k == 'S0':
            return cfv_exact(sigma), dict(games=0, terminals=30)
        di = rng.integers(6, size=B)
        if k == 'S1':
            C = cfv_by_deal(sigma)
            n = np.bincount(di, minlength=6)
            return np.tensordot(n, C, 1) / B, dict(games=B, terminals=5 * B)
        if k == 'S2':
            return external_sampling(sigma, di, rng)
        played = (1 - self.eps) * sigma + self.eps / 2
        deal, obs, act, pay = simulate_deals(played, rng, di)
        if k == 'S3':
            C = os_contributions(deal, obs, act, pay, sigma, played, np.zeros((4, 3)))
            return C.mean(0), dict(games=B, terminals=B)
        if k == 'S4':
            seat = OWNER[np.maximum(obs, 0)]
            bk = self.table[np.maximum(obs, 0), deal[np.arange(B)[:, None], seat]]   # fixed before this batch
            C, target = vr_contributions(deal, obs, act, pay, sigma, played, bk)
            # fit AFTER use: batch mean of the corrected sampled-child value per visited (I, a*)
            tot, n = np.zeros((4, 3, 2)), np.zeros((4, 3, 2))
            for j in range(3):
                v = obs[:, j] >= 0
                idx = (obs[v, j], deal[v][np.arange(v.sum()), seat[v, j]], act[v, j])
                np.add.at(tot, idx, target[v, j]); np.add.at(n, idx, 1.)
            m = n > 0
            self.table[m] += self.rate * (tot[m] / n[m] - self.table[m])
            return C.mean(0), dict(games=B, terminals=B)
        raise ValueError(k)


def external_sampling(sigma, di, rng):
    """S2: per game one deal and one on-policy action per infoset the opponent may act at; each player then
    enumerates its own actions (P0 traverses obs 0 and 3, P1 the reached obs 1 or 2). Unbiased for v_sigma."""
    B = len(di)
    d = DEALS[di]
    c0, c1, s = d[:, 0], d[:, 1], SHOW[di]
    u = rng.random((B, 4))
    b1 = u[:, 0] >= sigma[1, c1, 0]          # P1 bets after check
    k2 = u[:, 1] >= sigma[2, c1, 0]          # P1 calls a bet
    b0 = u[:, 2] >= sigma[0, c0, 0]          # P0 bets
    k3 = u[:, 3] >= sigma[3, c0, 0]          # P0 calls after check-bet
    g = np.zeros((4, 3, 2))
    # P0 traversal
    v3 = np.stack((-np.ones(B), 2 * s), 1)
    n3 = (sigma[3, c0] * v3).sum(1)
    chk = np.where(b1, n3, s)
    bet = np.where(k2, 2 * s, 1.)
    np.add.at(g, (0, c0), np.stack((chk, bet), 1))
    np.add.at(g, (3, c0), v3 * b1[:, None])
    # P1 traversal
    p0_after = np.where(k3, -2 * s, 1.)      # P1 value after check-bet
    np.add.at(g, (1, c1[~b0]), np.stack((-s, p0_after), 1)[~b0])
    np.add.at(g, (2, c1[b0]), np.stack((-np.ones(B), -2 * s), 1)[b0])
    terminals = int(B + (b1.sum() + B) + 2 * B)    # P0: bet 1, check 1 or 2; P1: 2
    return g / B, dict(games=B, terminals=terminals)


# ---------------------------------------------------------------- tabular update rules
def centred(g):
    return g - g.mean(-1, keepdims=True)


class Tabular:
    """R0 tabular learner with one of the update rules above; realization-weighted average with weights w_t."""

    def __init__(self, rule, eta=1., alpha=0., gamma=0., avg='linear', seed=0, init_scale=0., tau=None, power=1.):
        self.rule, self.eta0, self.alpha, self.gamma0, self.avg = rule, eta, alpha, gamma, avg
        self.eta, self.gamma, self.tau, self.power = eta, gamma, tau, power
        rng = np.random.default_rng(seed)
        self.theta = rng.normal(0, init_scale, size=(4, 3, 2)) if init_scale else np.zeros((4, 3, 2))
        self.m = np.zeros((4, 3, 2))
        self.R = np.zeros((4, 3, 2))
        self.Rpred = np.zeros((4, 3, 2))
        self.x = np.full((4, 3, 2), .5)
        self.g_prev = np.zeros((4, 3, 2))
        self.acc = np.zeros((4, 3, 2))
        self.t = 0
        self.updates = 0

    def sigma(self):
        if self.rule in ('cfr+', 'pdcfr+'):
            R = self.R if self.rule == 'cfr+' else self.Rpred
            tot = R.sum(-1, keepdims=True)
            return np.where(tot > 0, R / np.where(tot > 0, tot, 1.), .5)
        if self.rule == 'rd':
            return self.x
        return probabilities(self.theta)

    def update(self, g):
        self.t += 1
        t = self.t
        sig = self.sigma()
        w = {'linear': float(t), 'uniform': 1., 'pdcfr': float(t) ** 5}[self.avg]   # pdcfr: gamma = 5
        self.acc += w * own_reach(sig)[..., None] * sig
        if self.tau:                            # diminishing strategic step; magnet speed scaled alike
            f = (1. + t / self.tau) ** -self.power
            self.eta, self.gamma = self.eta0 * f, self.gamma0 * f
        r = self.rule
        if r == 'hedge':
            self.theta += self.eta * centred(g)
        elif r == 'ohedge':
            c = centred(g)
            self.theta += self.eta * (2 * c - self.g_prev)
            self.g_prev = c
        elif r == 'mmd':
            self.theta += self.eta * (centred(g) - self.alpha * (self.theta - self.m))
            self.theta -= self.theta.mean(-1, keepdims=True)
            self.m += self.gamma * (self.theta - self.m)
        elif r == 'rd':
            x = self.x * (1 + self.eta * (g - (self.x * g).sum(-1, keepdims=True)))
            x = np.clip(x, 1e-12, None)
            self.x = x / x.sum(-1, keepdims=True)
        elif r == 'cfr+':
            self.R = np.maximum(self.R + g - (sig * g).sum(-1, keepdims=True), 0.)
        elif r == 'pdcfr+':
            inst = g - (sig * g).sum(-1, keepdims=True)
            d = (t - 1.) ** 2.3 / ((t - 1.) ** 2.3 + 1.) if t > 1 else 0.
            self.R = np.maximum(d * self.R + inst, 0.)
            dn = t ** 2.3 / (t ** 2.3 + 1.)
            self.Rpred = np.maximum(dn * self.R + inst, 0.)
        else:
            raise ValueError(r)
        self.updates += 1

    def average(self):
        return realization_average(self.acc)

    def counts(self):
        return dict(forward=0, backward=0, optimizer_updates=self.updates)


# ---------------------------------------------------------------- runner and metrics
def crossings(vals, x, thresholds=THRESHOLDS, window=32):
    """First crossing and first sustained (window consecutive checkpoints below) of each threshold, in the
    units of x (games, terminals, iterations, seconds...). None = not reached."""
    out = {}
    vals = np.asarray(vals)
    for th in thresholds:
        below = vals < th
        first = int(np.argmax(below)) if below.any() else None
        sus = None
        run = 0
        for i, b in enumerate(below):
            run = run + 1 if b else 0
            if run >= window:
                sus = i - window + 1
                break
        out[f'{th:g}'] = dict(first=None if first is None else x[first], sustained=None if sus is None else x[sus])
    return out


def run(learner, estimator, iterations, seed=0, checkpoints=2048, budget_games=None, warm=None, log=None):
    """Self-play loop. Checkpoints: every iteration if iterations <= checkpoints, else every
    iterations // checkpoints. Returns a trace dict of numpy arrays."""
    rng = np.random.default_rng(seed + 7_919)
    every = max(1, iterations // checkpoints)
    rec = {k: [] for k in ('iter', 'games', 'terminals', 'seconds', 'current', 'average', 'forward', 'backward',
                           'optimizer_updates')}
    games = terms = 0
    sec = 0.
    for t in range(1, iterations + 1):
        t0 = time.perf_counter()
        sig = learner.sigma()
        g, w = estimator(sig, rng)
        learner.update(g)
        sec += time.perf_counter() - t0
        games += w['games']; terms += w['terminals']
        if t % every == 0 or t == iterations:
            c = learner.counts()
            rec['iter'].append(t); rec['games'].append(games); rec['terminals'].append(terms)
            rec['seconds'].append(sec)
            rec['current'].append(half_nashconv(learner.sigma()))
            rec['average'].append(half_nashconv(learner.average()))
            if hasattr(learner, 'deploy'):
                rec.setdefault('deploy', []).append(half_nashconv(learner.deploy()))
            for k in ('forward', 'backward', 'optimizer_updates'):
                rec[k].append(c[k])
        if budget_games and games >= budget_games:
            break
    return {k: np.array(v) for k, v in rec.items()}


def summarise(tr, which=('current', 'average')):
    which = tuple(which) + (('deploy',) if 'deploy' in tr and 'deploy' not in which else ())
    out = dict(final={w: float(tr[w][-1]) for w in which}, iterations=int(tr['iter'][-1]),
               games=int(tr['games'][-1]), terminals=int(tr['terminals'][-1]), seconds=float(tr['seconds'][-1]))
    for w in which:
        out[w] = {u: crossings(tr[w], tr[u].tolist()) for u in ('iter', 'games', 'terminals', 'seconds')}
        out[f'{w}_tail32_max'] = float(tr[w][-32:].max())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rule', required=True)
    p.add_argument('--est', default='S0')
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument('--alpha', type=float, default=0.)
    p.add_argument('--gamma', type=float, default=0.)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--eps', type=float, default=.1)
    p.add_argument('--iters', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    L = Tabular(a.rule, a.eta, a.alpha, a.gamma, avg='pdcfr' if a.rule == 'pdcfr+' else 'linear')
    tr = run(L, Estimator(a.est, a.batch, a.eps), a.iters, a.seed)
    print(json.dumps(summarise(tr), default=float, indent=1))


if __name__ == '__main__':
    main()
