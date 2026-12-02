# SPDX-License-Identifier: BSL-1.0
"""Magnetic mirror descent (MMD) on the native C++ backend: state, runs, baselines and perturbations.

Methods (see docs/mmd-offpath.md and cpp/include/negamix/mmd.hpp):
* feedback 'dilated'    - sequence-form MMD with a dilated mirror map (entropy or Euclidean), closed-form
                          bottom-up prox; the extensive-form method.
* feedback 'local-cf'   - per-information-set matrix-game MMD on raw counterfactual action values (a different
                          method, for comparison).
* feedback 'local-cond' - the same local step on conditional action values (counterfactual / counterfactual
                          mass), the behavioural form of the MMD paper's EFG experiments (a different method).

Exploitability is exact half-NashConv in native units (Leduc: 1 unit = 1 big blind of 2 chips; 1e-3 = 1 mBB).
Perturbed games: sigma = (1 - eps) pi + eps q with a fixed q; MMD optimizes pi in the perturbed game.
"""

from dataclasses import dataclass, field, asdict
import time

import numpy as np

from cpp_backend import load, contiguous

FEEDBACKS = ('dilated', 'local-cf', 'local-cond')
MIRRORS = ('entropy', 'euclidean')


def legal_mask(counts, width):
    return np.arange(width)[None, :] < np.asarray(counts)[:, None]


def uniform_policy(counts, width):
    legal = legal_mask(counts, width).astype(float)
    return legal/legal.sum(1, keepdims=True)


def normalize(weights, counts):
    """Row-normalize nonnegative weights over legal actions (uniform where the mass is zero)."""
    legal = legal_mask(counts, weights.shape[1])
    w = np.where(legal, np.maximum(weights, 0.), 0.)
    total = w.sum(1, keepdims=True)
    return np.where(total > 0, w/np.where(total > 0, total, 1.), legal/legal.sum(1, keepdims=True))


def safe_log(p, legal):
    out = np.zeros_like(p)
    np.log(p, out=out, where=legal & (p > 0))
    out[legal & (p <= 0)] = -np.inf
    return out


def random_policy(counts, width, seed):
    """Seeded random interior behavioural strategy (Dirichlet(1) per row)."""
    rng = np.random.default_rng(seed)
    legal = legal_mask(counts, width)
    p = np.where(legal, rng.gamma(1., size=legal.shape), 0.)
    return p/p.sum(1, keepdims=True)


@dataclass
class Config:
    mirror: str = 'entropy'
    feedback: str = 'dilated'
    eta: float = 0.1
    alpha: float = 0.
    eta_power: float = 0.
    alpha_power: float = 0.
    alternating: bool = False
    magnet: str = 'fixed'
    magnet_every: int = 1
    magnet_rate: float = 0.
    eps: float = 0.

    def native(self):
        return {k: v for k, v in asdict(self).items()}

    def alpha_at(self, t):
        return self.alpha if self.alpha_power == 0 else self.alpha/t**self.alpha_power


class Game:
    """A native game plus row metadata."""

    def __init__(self, name, topology='materialized'):
        module = load()
        self.name = name
        self.native = module.Game(name, topology)
        info = self.native.info()
        self.info = info
        self.counts = info['counts']
        self.seats = info['seats']
        self.parents = info['parents']
        self.groups = info['groups']
        self.width = info['width']
        self.rows = len(self.counts)
        self.legal = legal_mask(self.counts, self.width)
        self.histories = info['histories']

    def exploit(self, p):
        return self.native.exploit(contiguous(p))

    def best_responses(self, p):
        return self.native.best_responses(contiguous(p))

    def perturbed_exploit(self, sigma, eps, q):
        if eps == 0:
            return self.exploit(sigma)
        v = self.native.perturbed_best_responses(contiguous(sigma), eps, contiguous(q))
        return max(0., float(v.sum())/2.)

    def play(self, pi, eps, q):
        return pi if eps == 0 else np.where(self.legal, (1. - eps)*pi + eps*q, 0.)


class Mmd:
    """MMD state (policy, log policy, magnet, log magnet, realization-average numerator) on a native game."""

    def __init__(self, game, config, init=None, magnet=None, tremble=None, weights=None):
        self.game, self.cfg = game, config
        g = game
        p = uniform_policy(g.counts, g.width) if init is None else normalize(init, g.counts)
        self.policy = contiguous(p.copy())
        self.log_policy = contiguous(np.where(g.legal, safe_log(p, g.legal), 0.))
        if not np.isfinite(self.log_policy).all():
            if config.mirror == 'entropy':
                raise ValueError('entropy MMD needs an interior initial strategy')
            self.log_policy[~np.isfinite(self.log_policy)] = 0.     # unused by the Euclidean map
        m = uniform_policy(g.counts, g.width) if magnet is None else normalize(magnet, g.counts)
        self.magnet = contiguous(m.copy())
        self.log_magnet = contiguous(np.where(g.legal, safe_log(m, g.legal), 0.))
        if not np.isfinite(self.log_magnet).all():
            if config.mirror == 'entropy':
                raise ValueError('entropy MMD needs an interior magnet')
            self.log_magnet[~np.isfinite(self.log_magnet)] = 0.
        self.average = contiguous(np.zeros_like(p))
        self.tremble = None if tremble is None else contiguous(tremble)
        self.weights = None if weights is None else contiguous(weights)
        self.t = 0
        self.traversals = 0
        self.seconds = 0.

    def advance(self, iterations):
        start = time.perf_counter()
        self.traversals += self.game.native.mmd_advance(
            self.policy, self.log_policy, self.magnet, self.log_magnet, self.average, self.t, self.t + iterations,
            self.cfg.native(), self.tremble, self.weights)
        self.seconds += time.perf_counter() - start
        self.t += iterations

    def played(self):
        return self.game.play(self.policy, self.cfg.eps, self.tremble)

    def average_policy(self):
        return normalize(self.average, self.game.counts) if self.t else self.played()

    def regularized(self, alpha=None):
        a = self.cfg.alpha_at(max(self.t, 1)) if alpha is None else alpha
        if not a > 0:
            return None
        return self.game.native.mmd_regularized(self.policy, self.log_policy, self.magnet, self.log_magnet, a,
                                                self.cfg.native(), self.tremble, self.weights)

    def local_residual(self):
        """Local variants: max row TV between pi and its local fixed-point map softmax(log rho + q/alpha)
        (entropy) for the feedback actually used (counterfactual or conditional values of the played sigma)."""
        a = self.cfg.alpha_at(max(self.t, 1))
        if self.cfg.feedback == 'dilated' or not a > 0 or self.cfg.mirror != 'entropy':
            return None
        sigma = self.played()
        worst = 0.
        for seat in (0, 1):
            _, q = self.game.native.counterfactual_values(contiguous(sigma), seat)
            if self.cfg.feedback == 'local-cond':
                mass = self.game.native.counterfactual_mass(contiguous(sigma), seat)
                q = np.where(mass[:, None] > 0, q/np.where(mass > 0, mass, 1.)[:, None], 0.)
            rows = self.game.seats == seat
            z = np.where(self.game.legal, self.log_magnet + (1 - self.cfg.eps)*q/a, -np.inf)[rows]
            z -= z.max(1, keepdims=True)
            target = np.exp(z)/np.exp(z).sum(1, keepdims=True)
            worst = max(worst, float(.5*np.abs(target - self.policy[rows]).sum(1).max()))
        return worst

    def record(self, extra_q=None):
        g = self.game
        sigma = self.played()
        avg = self.average_policy()
        row = dict(t=self.t, traversals=int(self.traversals), history_visits=int(self.traversals*g.histories),
                   seconds=self.seconds, exploit_current=g.exploit(sigma), exploit_average=g.exploit(avg),
                   min_log_policy=float(np.min(np.where(g.legal, self.log_policy, np.inf))),
                   finite=bool(np.isfinite(self.policy).all() and np.isfinite(self.log_policy).all()))
        if self.cfg.eps > 0:
            row['perturbed_exploit_current'] = g.perturbed_exploit(sigma, self.cfg.eps, self.tremble)
            row['perturbed_exploit_average'] = g.perturbed_exploit(avg, self.cfg.eps, self.tremble) \
                if self.t else row['perturbed_exploit_current']
        r = self.regularized()
        if r is not None and self.cfg.feedback == 'dilated':
            row['regularized_gap'] = r['gap']
            row['alpha_t'] = self.cfg.alpha_at(max(self.t, 1))
        res = self.local_residual()
        if res is not None:
            row['local_fixed_point_residual'] = res
        return row


def checkpoints(total, per_decade=8):
    """Log-spaced record iterations 1..total (plus total)."""
    pts = set(np.unique(np.round(np.logspace(0, np.log10(total), per_decade*int(np.ceil(np.log10(total))) + 1))
                        .astype(int)).tolist())
    pts.add(total)
    return sorted(p for p in pts if 1 <= p <= total)


def run(game, config, iterations, init=None, tremble=None, weights=None, per_decade=8, keep=()):
    """Run MMD, recording at log-spaced iterations. `keep` lists iterations whose state is returned."""
    solver = Mmd(game, config, init=init, tremble=tremble, weights=weights)
    trace, states = [solver.record()], {}
    for point in checkpoints(iterations, per_decade):
        solver.advance(point - solver.t)
        trace.append(solver.record())
        if point in keep:
            states[point] = snapshot(solver)
    return solver, trace, states


def snapshot(solver):
    return dict(t=solver.t, policy=solver.policy.copy(), log_policy=solver.log_policy.copy(),
                magnet=solver.magnet.copy(), average=solver.average.copy(), played=solver.played().copy())


# ---------------------------------------------------------------------------------------------------------------
# CFR-family baselines (native), original or perturbed game.

def cfr_run(game, schedule, iterations, eps=0., tremble=None, per_decade=8):
    g = game
    p = contiguous(uniform_policy(g.counts, g.width))
    state = [p, contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p))]
    trace, t, seconds = [], 0, 0.
    for point in checkpoints(iterations, per_decade):
        start = time.perf_counter()
        if eps == 0:
            g.native.advance(*state, t, point, schedule)
        else:
            g.native.perturbed_advance(*state, contiguous(tremble), eps, t, point, schedule)
        seconds += time.perf_counter() - start
        t = point
        current = g.play(state[0], eps, tremble)
        avg = normalize(state[2], g.counts)
        row = dict(t=t, traversals=2*t, history_visits=2*t*int(g.histories), seconds=seconds,
                   exploit_current=g.exploit(current), exploit_average=g.exploit(avg))
        if eps > 0:
            row['perturbed_exploit_current'] = g.perturbed_exploit(current, eps, tremble)
            row['perturbed_exploit_average'] = g.perturbed_exploit(avg, eps, tremble)
        trace.append(row)
    return state, trace


# ---------------------------------------------------------------------------------------------------------------
# Perturbation references (#66 configurations), built from the frozen teacher exactly as nnue_loop does.

LEDUC_TEACHER = 'results/four-quadrant-convergence/q1/leduc/first-micro.pt.gz'
LEDUC_PERTURBATIONS = {'uniform': dict(kind='uniform', eps=1e-4), 'quantal': dict(kind='quantal', eps=2.324e-4, tau=0.1)}


def teacher_policy(path=LEDUC_TEACHER):
    import gzip
    import torch
    from generic_neural_tree import policy
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    from belief_bootstrap_game import Benchmark
    bench = Benchmark(data['cfg']['game'])
    return policy(data['state'][2], bench.game.counts), bench


def tremble_reference(kind, tau=None, teacher=None, bench=None):
    """Fixed q of the perturbation: uniform over legal actions, or softmax(Q_ref / tau) with Q_ref the frozen
    teacher's exact conditional action values (perturbation.Perturbation.log_component, unchanged)."""
    from perturbation import Perturbation, action_values
    if kind == 'uniform':
        width = bench.width if teacher is None else teacher.shape[1]
        return np.exp(Perturbation("uniform").log_component(bench, width))
    values = action_values(bench, teacher)
    return np.exp(Perturbation("quantal", eps=1., tau=tau).log_component(bench, teacher.shape[1], values))
