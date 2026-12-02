# SPDX-License-Identifier: BSL-1.0
"""Validation of native magnetic mirror descent (cpp/include/negamix/mmd.hpp). BSL-1.0.

Run from training/ with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m unittest test_mmd` after building the
module (`cmake --preset gcc-release && cmake --build --preset gcc-release` in cpp/).

The references here are independent of the C++ formulas: the dilated mirror map psi, its Bregman divergence and
the MMD step objective are written from their definitions in sequence form, gradients by finite differences, and
minimizers by SLSQP over behavioural strategies.
"""

from functools import lru_cache
import unittest

import numpy as np
from scipy.optimize import minimize

from belief_bootstrap_game import Benchmark
from generic_neural_tree import evaluate, forward
from mmd import Config, Game, Mmd, normalize, random_policy, run, uniform_policy

TOPOLOGIES = ('materialized', 'procedural')


@lru_cache(maxsize=None)
def game(name, topology='materialized'):
    return Game(name, topology)


def seat_rows(g, seat):
    return [i for i in range(g.rows) if g.seats[i] == seat]


# ----------------------------------------------------------------------------------------------- sequence form
def own_reach(g, sigma):
    out = np.ones(g.rows)
    for i in range(g.rows):
        pi, pa = g.parents[i]
        out[i] = 1. if pi < 0 else out[pi]*sigma[pi, pa]
    return out


def sequences(g, sigma):
    return own_reach(g, sigma)[:, None]*sigma


def parent_mass(g, x, i):
    pi, pa = g.parents[i]
    return 1. if pi < 0 else x[pi, pa]


def psi_x(g, x, seat, mirror, eps=0., q=None, w=None):
    """Dilated psi(x) = sum_I w_I x_p d((x_I / x_p - eps q_I) / (1 - eps)) from the definition."""
    total = 0.
    for i in seat_rows(g, seat):
        n = g.counts[i]
        xp = parent_mass(g, x, i)
        sigma = x[i, :n]/xp
        pi = sigma if eps == 0 else (sigma - eps*q[i, :n])/(1 - eps)
        if mirror == 'entropy':
            d = float(np.sum(np.where(pi > 0, pi*np.log(np.where(pi > 0, pi, 1.)), 0.)))
        else:
            d = .5*float(pi @ pi)
        total += (1. if w is None else w[i])*xp*d
    return total


def psi_grad_fd(g, x, seat, mirror, eps=0., q=None, w=None, h=1e-6):
    grad = np.zeros_like(x)
    for i in seat_rows(g, seat):
        for a in range(g.counts[i]):
            up, down = x.copy(), x.copy()
            step = h*max(1e-3, x[i, a])
            up[i, a] += step
            down[i, a] -= step
            grad[i, a] = (psi_x(g, up, seat, mirror, eps, q, w) - psi_x(g, down, seat, mirror, eps, q, w))/(2*step)
    return grad


def bregman(g, x, y, gy, seat, mirror, eps, q, w):
    rows = seat_rows(g, seat)
    return psi_x(g, x, seat, mirror, eps, q, w) - psi_x(g, y, seat, mirror, eps, q, w) - float(np.sum((gy*(x - y))[rows]))


def solve_behavioural(g, seat, objective, entropy, start):
    """Minimize objective(x(pi)) over behavioural pi of `seat` (other rows fixed) with SLSQP."""
    rows = seat_rows(g, seat)
    slots = [(i, a) for i in rows for a in range(g.counts[i])]

    def unpack(z):
        pi = start.copy()
        for k, (i, a) in enumerate(slots):
            pi[i, a] = z[k]
        return pi

    cons = [dict(type='eq', fun=(lambda z, i=i: sum(z[k] for k, (r, _) in enumerate(slots) if r == i) - 1.))
            for i in rows]
    lo = 1e-12 if entropy else 0.
    z0 = np.array([start[i, a] for i, a in slots])
    res = minimize(lambda z: objective(unpack(z)), z0, method='SLSQP', bounds=[(lo, 1.)]*len(slots),
                   constraints=cons, options=dict(ftol=1e-15, maxiter=2000))
    return unpack(res.x), res.fun


def interior(g, seed):
    return random_policy(g.counts, g.width, seed)


def logs(p, g):
    return np.where(g.legal, np.log(np.where(g.legal, p, 1.)), 0.)


# ------------------------------------------------------------------------------------------------------- tests
class Conventions(unittest.TestCase):
    def test_sequence_gradient_identities(self):
        for name in ('kuhn', 'leduc', 'rps'):
            g = game(name)
            p = interior(g, 3)
            grad, roots = g.native.sequence_values(p)
            x = sequences(g, p)
            for seat in (0, 1):
                root, q = g.native.counterfactual_values(p, seat)
                rows = seat_rows(g, seat)
                u = roots[seat] + float(np.sum((grad*x)[rows]))
                self.assertAlmostEqual(u, (1 - 2*seat)*root, places=12)
                # q_cf(I, a) = g(I, a) + sum_{J in C(I, a)} sum_b pi(b | J) q_cf(J, b)
                rebuilt = grad.copy()
                for j in rows:
                    pi_, pa = g.parents[j]
                    if pi_ >= 0:
                        rebuilt[pi_, pa] += float(p[j] @ q[j])
                np.testing.assert_allclose(rebuilt[rows], q[rows], rtol=0, atol=1e-13)

    def test_counterfactual_and_conditional_match_python(self):
        for name in ('kuhn', 'leduc'):
            g = game(name)
            bench = Benchmark(name)
            p = interior(g, 5)
            t = bench.targets(p)
            tree = bench.tree
            reach = forward(p, tree)
            for seat in (0, 1):
                _, q = g.native.counterfactual_values(p, seat)
                q_py, _ = evaluate(p, reach, tree, seat)
                rows = seat_rows(g, seat)
                np.testing.assert_allclose(np.asarray(q_py)[rows], q[rows], rtol=0, atol=1e-14)
                mass = g.native.counterfactual_mass(p, seat)
                for i in rows:
                    obs, rank = g.groups[i]
                    self.assertAlmostEqual(mass[i], t.opponent_mass[obs, seat, rank], places=14)
                    cond = q[i, :g.counts[i]]/mass[i]
                    np.testing.assert_allclose(cond, bench.scale*t.conditional[obs, seat, rank, 1:1 + g.counts[i]],
                                               rtol=1e-12, atol=1e-14)


class Updates(unittest.TestCase):
    def test_single_simplex_closed_form(self):
        for name in ('rps', 'pennies', 'perturbed'):
            g = game(name)
            p0, m = interior(g, 1), interior(g, 2)
            eta, alpha = .7, .3
            results = {}
            for fb in ('dilated', 'local-cf'):
                s = Mmd(g, Config(feedback=fb, eta=eta, alpha=alpha), init=p0, magnet=m)
                s.advance(1)
                results[fb] = s.policy.copy()
            beta = 1 + alpha*eta
            ref = np.zeros_like(p0)
            for seat in (0, 1):
                _, q = g.native.counterfactual_values(p0, seat)
                for i in seat_rows(g, seat):
                    n = g.counts[i]
                    z = (np.log(p0[i, :n]) + alpha*eta*np.log(m[i, :n]) + eta*q[i, :n])/beta
                    ref[i, :n] = np.exp(z - z.max())/np.exp(z - z.max()).sum()
            np.testing.assert_allclose(results['dilated'], ref, atol=1e-14)
            np.testing.assert_allclose(results['local-cf'], ref, atol=1e-14)

    def test_literature_dilated_entropy_update(self):
        """s(I, a) = (eta g + log pi_t + alpha eta log rho) / beta + sum_J W_J, pi = softmax(s), W_I = lse(s)."""
        for name in ('kuhn', 'leduc'):
            g = game(name)
            p0, m = interior(g, 7), interior(g, 8)
            eta, alpha = 2., .05
            beta = 1 + alpha*eta
            grad, _ = g.native.sequence_values(p0)
            ref = np.zeros_like(p0)
            child = np.zeros_like(p0)
            for i in reversed(range(g.rows)):
                n = g.counts[i]
                s = (eta*grad[i, :n] + np.log(p0[i, :n]) + alpha*eta*np.log(m[i, :n]))/beta + child[i, :n]
                top = s.max()
                lse = top + np.log(np.exp(s - top).sum())
                ref[i, :n] = np.exp(s - lse)
                pi_, pa = g.parents[i]
                if pi_ >= 0:
                    child[pi_, pa] += lse
            solver = Mmd(g, Config(eta=eta, alpha=alpha), init=p0, magnet=m)
            solver.advance(1)
            np.testing.assert_allclose(solver.policy, ref, rtol=1e-11, atol=1e-14)

    def test_psi_and_gradient_against_definition(self):
        g = game('kuhn')
        rng = np.random.default_rng(0)
        q = interior(g, 11)
        for mirror in ('entropy', 'euclidean'):
            for eps in (0., .1):
                for w in (None, rng.uniform(.5, 2., g.rows)):
                    p = interior(g, 12)
                    sigma = p if eps == 0 else (1 - eps)*p + eps*q
                    x = sequences(g, sigma)
                    for seat in (0, 1):
                        value, grad = g.native.mmd_psi(p, logs(p, g), seat, mirror, eps, q, w)
                        self.assertAlmostEqual(value, psi_x(g, x, seat, mirror, eps, q, w), places=12)
                        fd = psi_grad_fd(g, x, seat, mirror, eps, q, w)
                        rows = seat_rows(g, seat)
                        np.testing.assert_allclose(grad[rows], fd[rows], rtol=1e-6, atol=1e-7)

    def test_prox_against_numerical_minimization(self):
        g = game('kuhn')
        rng = np.random.default_rng(1)
        q = interior(g, 21)
        for mirror in ('entropy', 'euclidean'):
            for eps in (0., .05):
                for w in (None, rng.uniform(.5, 2., g.rows)):
                    for seat in (0, 1):
                        ell = rng.normal(size=(g.rows, g.width))*g.legal
                        beta = 1.3
                        pi, _, root = g.native.mmd_prox(ell, beta, seat, mirror, eps, q, w)
                        rows = seat_rows(g, seat)

                        def objective_x(x):
                            return float(np.sum((ell*x)[rows])) + beta*psi_x(g, x, seat, mirror, eps, q, w)

                        def objective(p):
                            return objective_x(sequences(g, p if eps == 0 else (1 - eps)*p + eps*q))

                        start = uniform_policy(g.counts, g.width)
                        _, best = solve_behavioural(g, seat, objective, mirror == 'entropy', start)
                        mine_p = np.where(np.isin(np.arange(g.rows), rows)[:, None], pi, start)
                        mine = objective(mine_p)
                        self.assertAlmostEqual(mine, root, places=11)
                        self.assertLessEqual(mine, best + 1e-9)
                        # convex problem in x: no feasible sequence-space direction improves the solution
                        xs = sequences(g, mine_p if eps == 0 else (1 - eps)*mine_p + eps*q)
                        for k in range(50):
                            r = interior(g, 1000 + k)
                            xr = sequences(g, r if eps == 0 else (1 - eps)*r + eps*q)
                            for t in (1e-3, 1e-1):
                                self.assertGreaterEqual(objective_x((1 - t)*xs + t*xr), mine - 1e-12)

    def test_mmd_step_against_numerical_minimization(self):
        """x_{t+1} = argmin eta <-g, x> + alpha eta B(x; rho) + B(x; x_t), all from definitions."""
        g = game('kuhn')
        q = interior(g, 31)
        for mirror in ('entropy', 'euclidean'):
            for eps in (0., .05):
                p0, m = interior(g, 32), interior(g, 33)
                eta, alpha = .8, .4
                cfg = Config(mirror=mirror, eta=eta, alpha=alpha, eps=eps)
                solver = Mmd(g, cfg, init=p0, magnet=m, tremble=q if eps else None)
                solver.advance(1)
                play = (lambda p: p) if eps == 0 else (lambda p: (1 - eps)*p + eps*q)
                grad, _ = g.native.sequence_values(play(p0))
                for seat in (0, 1):
                    rows = seat_rows(g, seat)
                    xt, xr = sequences(g, play(p0)), sequences(g, play(m))
                    gt = psi_grad_fd(g, xt, seat, mirror, eps, q)
                    gr = psi_grad_fd(g, xr, seat, mirror, eps, q)

                    def objective(p):
                        x = sequences(g, play(p))
                        return (-eta*float(np.sum((grad*x)[rows])) + alpha*eta*bregman(g, x, xr, gr, seat, mirror, eps, q, None)
                                + bregman(g, x, xt, gt, seat, mirror, eps, q, None))

                    ref, best = solve_behavioural(g, seat, objective, mirror == 'entropy', p0)
                    mine = objective(np.where(np.isin(np.arange(g.rows), rows)[:, None], solver.policy, p0))
                    self.assertLessEqual(mine, best + 1e-8)
                    np.testing.assert_allclose(solver.policy[rows], ref[rows], atol=2e-4)

    def test_feasibility(self):
        g = game('leduc')
        q = interior(g, 41)
        for mirror in ('entropy', 'euclidean'):
            for fb in ('dilated', 'local-cf', 'local-cond'):
                cfg = Config(mirror=mirror, feedback=fb, eta=3., alpha=.01, eps=.01, magnet='copy', magnet_every=7)
                s = Mmd(g, cfg, init=interior(g, 42), tremble=q)
                s.advance(50)
                sigma = s.played()
                self.assertTrue(np.all(s.policy >= 0) and np.all(np.isfinite(s.policy)))
                np.testing.assert_allclose(s.policy.sum(1), 1., atol=1e-12)
                self.assertTrue(np.all(sigma[g.legal] >= .01*q[g.legal]*(1 - 1e-12)))
                x = sequences(g, sigma)
                for i in range(g.rows):          # sequence-form flow constraints
                    self.assertAlmostEqual(x[i].sum(), parent_mass(g, x, i), places=13)


class Regularized(unittest.TestCase):
    def test_gap_dual_and_nonnegative(self):
        for name in ('kuhn', 'leduc'):
            g = game(name)
            q = interior(g, 50)
            for mirror in ('entropy', 'euclidean'):
                for eps in (0., .02):
                    s = Mmd(g, Config(mirror=mirror, alpha=.1, eps=eps), init=interior(g, 51), magnet=interior(g, 52),
                            tremble=q if eps else None)
                    r = s.regularized()
                    np.testing.assert_allclose(r['best'], r['best_dual'], atol=1e-12)
                    self.assertGreaterEqual(r['gap'], -1e-12)

    def test_fixed_point_and_exploitability_bound(self):
        g = game('kuhn')
        for mirror in ('entropy', 'euclidean'):
            for alternating in (False, True):
                alpha = .05
                s = Mmd(g, Config(mirror=mirror, eta=.5, alpha=alpha, alternating=alternating))
                s.advance(20000)
                r = s.regularized()
                self.assertLess(abs(r['gap']), 1e-12)
                # exploitability <= (gap + alpha (Dmax_0 + Dmax_1)) / 2, Dmax = max_x B(x; rho) over pure x
                dmax = 0.
                for seat in (0, 1):
                    v = np.zeros_like(s.policy)
                    total = 0.
                    for i in reversed(seat_rows(g, seat)):
                        n = g.counts[i]
                        u = uniform_policy(g.counts, g.width)[i, :n]
                        if mirror == 'entropy':
                            local = np.log(n) + v[i, :n]
                        else:
                            local = np.array([.5*np.sum((np.eye(n)[a] - u)**2) for a in range(n)]) + v[i, :n]
                        best = local.max()
                        pi_, pa = g.parents[i]
                        if pi_ >= 0:
                            v[pi_, pa] += best
                        else:
                            total += best
                    dmax += total
                self.assertLessEqual(g.exploit(s.policy), (r['gap'] + alpha*dmax)/2 + 1e-12)

    def test_simultaneous_and_alternating_share_fixed_point(self):
        g = game('kuhn')
        out = []
        for alternating in (False, True):
            s = Mmd(g, Config(eta=.5, alpha=.05, alternating=alternating))
            s.advance(20000)
            out.append(s.policy.copy())
        np.testing.assert_allclose(out[0], out[1], atol=1e-9)

    def test_moving_magnet_and_annealing_approach_nash(self):
        for name in ('rps', 'perturbed', 'kuhn'):
            g = game(name)
            fixed = Mmd(g, Config(eta=.5, alpha=.05))
            fixed.advance(5000)
            # copy magnet = inexact proximal point: each magnet epoch must (nearly) solve its regularized game;
            # with alpha eta = 0.025 per step, 200 steps contract by ~e^-5 (copying every 1 or 10 steps cycles)
            moving = Mmd(g, Config(eta=.5, alpha=.05, magnet='copy', magnet_every=200))
            moving.advance(5000)
            self.assertLess(moving.regularized()['gap'], 1e-6)
            self.assertLess(g.exploit(moving.policy), 1e-7)
            if name != 'rps':     # uniform is RPS's equilibrium: no bias there
                self.assertGreater(g.exploit(fixed.policy), 100*g.exploit(moving.policy))


class Numerics(unittest.TestCase):
    def test_logspace_stability(self):
        g = game('leduc')
        p = interior(g, 60)
        p[:, 0] = 1e-300
        p = normalize(p, g.counts)
        for mirror in ('entropy', 'euclidean'):
            for fb in ('dilated', 'local-cf', 'local-cond'):
                s = Mmd(g, Config(mirror=mirror, feedback=fb, eta=1e4, alpha=1e-6), init=p)
                s.advance(200)
                self.assertTrue(np.isfinite(s.policy).all())
                self.assertTrue(np.isfinite(s.log_policy).all())
                np.testing.assert_allclose(s.policy.sum(1), 1., atol=1e-12)
                if mirror == 'entropy':
                    np.testing.assert_array_equal(np.where(g.legal, np.exp(s.log_policy), 0.), s.policy)

    def test_topologies_bitwise(self):
        for name in ('kuhn', 'leduc'):
            q = interior(game(name), 70)
            for mirror in ('entropy', 'euclidean'):
                for fb in ('dilated', 'local-cf', 'local-cond'):
                    for alternating in (False, True):
                        states = []
                        for topo in TOPOLOGIES:
                            g = game(name, topo)
                            s = Mmd(g, Config(mirror=mirror, feedback=fb, eta=.9, alpha=.02, alternating=alternating,
                                              magnet='mix', magnet_rate=.1, eps=.01), init=interior(g, 71), tremble=q)
                            s.advance(30)
                            states.append((s.policy.copy(), s.log_policy.copy(), s.magnet.copy(), s.average.copy()))
                        for a, b in zip(*states):
                            self.assertEqual(a.tobytes(), b.tobytes())

    def test_perturbed_best_responses(self):
        for name in ('kuhn', 'leduc'):
            for topo in TOPOLOGIES:
                g = game(name, topo)
                p = interior(g, 80)
                self.assertEqual(g.native.perturbed_best_responses(p, 0.).tobytes(), g.best_responses(p).tobytes())
            g = game(name)
            q, sigma, eps = interior(g, 81), interior(g, 82), .03
            v = g.native.perturbed_best_responses(sigma, eps, q)
            grad, roots = g.native.sequence_values(sigma)
            for seat in (0, 1):            # the realizing pure pi, played through the perturbation, attains v
                c = grad.copy()
                best = np.zeros_like(sigma)
                for i in reversed(seat_rows(g, seat)):
                    n = g.counts[i]
                    a = int(np.argmax(c[i, :n]))
                    best[i, a] = 1.
                    pi_, pa = g.parents[i]
                    if pi_ >= 0:
                        c[pi_, pa] += (1 - eps)*c[i, a] + eps*float(c[i, :n] @ q[i, :n])
                profile = sigma.copy()
                rows = seat_rows(g, seat)
                profile[rows] = ((1 - eps)*best + eps*q)[rows]
                root, _ = g.native.counterfactual_values(profile, seat)
                self.assertAlmostEqual((1 - 2*seat)*root, v[seat], places=12)

    def test_perturbed_regret_minimization(self):
        g = game('kuhn')
        q = interior(g, 90)
        from mmd import cfr_run
        state, trace = cfr_run(g, 'pdcfr+', 3000, eps=.05, tremble=q)
        self.assertLess(trace[-1]['perturbed_exploit_average'], 1e-6)
        self.assertGreater(trace[-1]['exploit_average'], 1e-4)    # the perturbed equilibrium pays the perturbation


class TabularDiagnostics(unittest.TestCase):
    def test_decompositions_and_substitution(self):
        from tabular_offpath import Analysis
        for name in ('kuhn', 'leduc'):
            an = Analysis(name)
            cand, ref = interior(an.g, 100), interior(an.g, 101)
            br = an.g.best_responses(cand)
            for form in ('sigma-reach', 'br-reach'):
                dev = an.deviation_decomposition(cand, form)
                for seat in (0, 1):
                    root, _ = an.g.native.counterfactual_values(cand, seat)
                    self.assertAlmostEqual(dev[an.g.seats == seat].sum(), br[seat] - (1 - 2*seat)*root, places=12)
            self.assertGreaterEqual(an.deviation_decomposition(cand, 'sigma-reach').min(), -1e-15)
            everything = an.patch(cand, ref, an.rows(range(an.nobs)))
            self.assertEqual(an.exploit(everything), an.exploit(ref))
            # a restricted best response over all of a seat's rows is the full best response
            prof, _, _ = an.best_response(cand, 0)
            np.testing.assert_allclose(an.g.best_responses(cand)[0],
                                       (an.g.native.counterfactual_values(prof, 0)[0]), atol=1e-12)


class SelectiveNormalization(unittest.TestCase):
    def test_weighted_step_against_numerical_minimization(self):
        """Weighted dilated MMD step = argmin eta<-g,x> + alpha eta B_w(x; rho) + B_w(x; x_t) from definitions."""
        g = game('kuhn')
        w = np.random.default_rng(5).uniform(1e-3, 2., g.rows)
        for mirror in ('entropy', 'euclidean'):
            p0, m = interior(g, 132), interior(g, 133)
            eta, alpha = .8, .4
            solver = Mmd(g, Config(mirror=mirror, eta=eta, alpha=alpha), init=p0, magnet=m, weights=w)
            solver.advance(1)
            grad, _ = g.native.sequence_values(p0)
            for seat in (0, 1):
                rows = seat_rows(g, seat)
                xt, xr = sequences(g, p0), sequences(g, m)
                gt = psi_grad_fd(g, xt, seat, mirror, 0., None, w)
                gr = psi_grad_fd(g, xr, seat, mirror, 0., None, w)

                def objective(p):
                    x = sequences(g, p)
                    return (-eta*float(np.sum((grad*x)[rows])) + alpha*eta*bregman(g, x, xr, gr, seat, mirror, 0., None, w)
                            + bregman(g, x, xt, gt, seat, mirror, 0., None, w))

                ref, best = solve_behavioural(g, seat, objective, mirror == 'entropy', p0)
                mine = objective(np.where(np.isin(np.arange(g.rows), rows)[:, None], solver.policy, p0))
                self.assertLessEqual(mine, best + 1e-8)
                np.testing.assert_allclose(solver.policy[rows], ref[rows], atol=5e-4)

    def test_weights_change_metric_not_objective(self):
        """An equilibrium with the magnet at it is a fixed point for any weights; weighted steps stay feasible."""
        from mmd import cfr_run
        for name, mirror in (('kuhn', 'euclidean'), ('perturbed', 'entropy'), ('perturbed', 'euclidean')):
            g = game(name)
            state, _ = cfr_run(g, 'pdcfr+', 3000)
            eq = state[0].copy()
            self.assertLess(g.exploit(eq), 1e-12)
            for seed in (1, 2):
                w = np.random.default_rng(seed).uniform(1e-6, 1., g.rows)
                s = Mmd(g, Config(mirror=mirror, eta=.5, alpha=.1), init=eq, magnet=eq, weights=w)
                s.advance(5)
                self.assertLess(g.exploit(s.policy), 1e-10)
                np.testing.assert_allclose(s.policy, eq, atol=1e-9)
        g = game('leduc')
        w = np.random.default_rng(3).uniform(1e-9, 1., g.rows)
        s = Mmd(g, Config(eta=3., alpha=.01, magnet='copy', magnet_every=7), init=interior(g, 4), weights=w)
        s.advance(40)
        self.assertTrue(np.isfinite(s.policy).all())
        np.testing.assert_allclose(s.policy.sum(1), 1., atol=1e-12)
        x = sequences(g, s.policy)
        for i in range(g.rows):
            self.assertAlmostEqual(x[i].sum(), parent_mass(g, x, i), places=13)
        r = s.regularized()
        np.testing.assert_allclose(r['best'], r['best_dual'], atol=1e-11)
        self.assertGreaterEqual(r['gap'], -1e-12)

    def test_indicators_hand_checked(self):
        """Kuhn (cards J, Q, K = 0, 1, 2): seat 0 bets only with K, seat 1 folds to a bet and bets after a check,
        seat 0 folds to that bet. Seat 1's rows facing a bet: mass 1/6, 1/6, 0. Seat 0's best response bets with J
        (+1 against -1) and Q (+1 against 0) and check-calls with K (+2 against +1), so m^BR = 1/6, 1/6, 1/3;
        potential reach 1/3 everywhere."""
        from mmd_selective import indicators, select
        from tabular_offpath import Analysis
        an = Analysis('kuhn')
        g = an.g
        p = np.zeros((g.rows, g.width))
        for i, (obs, card) in enumerate(g.groups):
            if obs == 0:
                p[i, 1 if card == 2 else 0] = 1.
            elif obs == 1:
                p[i, 1] = 1.          # seat 1 bets after a check
            elif obs == 2:
                p[i, 0] = 1.          # seat 1 folds to a bet
            else:
                p[i, 0] = 1.          # seat 0 folds to a bet after checking
        ind = indicators(an, p)
        facing = {int(card): i for i, (obs, card) in enumerate(g.groups) if obs == 2}
        np.testing.assert_allclose([ind['mass'][facing[c]] for c in range(3)], [1/6, 1/6, 0.], atol=1e-15)
        np.testing.assert_allclose([ind['br_mass'][facing[c]] for c in range(3)], [1/6, 1/6, 1/3], atol=1e-15)
        np.testing.assert_allclose(ind['potential'], 1/3, atol=1e-15)
        starved = select('starved', ind)
        self.assertEqual([bool(starved[facing[c]]) for c in range(3)], [False, False, True])
        self.assertTrue(select('low-reach', ind)[facing[2]])
        self.assertFalse(select('low-reach', ind)[facing[0]])


if __name__ == '__main__':
    unittest.main()
