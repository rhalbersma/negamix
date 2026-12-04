# SPDX-License-Identifier: BSL-1.0
"""Estimator verification for KP3 variance reduction, before any training (tests only use exact enumeration).

Unbiasedness is checked exactly: by enumerating all episodes (single-game law), and by enumerating every joint
sampling outcome of whole small batches under the duplicate and stratified chance designs. The exact covariance
formulas used by the observer are checked against brute-force enumeration of those batch outcomes."""
import itertools
import json
import os
import unittest

import numpy as np

from autonomous_kp3 import DEALS, cfv_exact, os_estimate, probabilities, reference_equilibrium, simulate
from autonomous_kp3_vr import (CENTER, EPISODES, SWAP, exact_moments, episode_probs, history_bk, infoset_bk,
                               os_contributions, sample_deals, simulate_deals, vr_contributions,
                               cfv_exact_conditional, BaselineHead, TabularBaseline, fit_targets)


def fixtures():
    """Frozen profiles: uniform, nonuniform, near-equilibrium, exploitable, rare infosets, skewed actions."""
    rng = np.random.default_rng(11)
    out = {}
    out['uniform'] = np.full((4, 3, 2), .5)
    out['nonuniform'] = probabilities(rng.normal(0, 1.5, size=(4, 3, 2)))
    ne = reference_equilibrium()
    out['near_equilibrium'] = .97 * ne + .03 * probabilities(rng.normal(size=(4, 3, 2)))
    ex = np.full((4, 3, 2), .5); ex[0, :, 1] = .95; ex[0, :, 0] = .05; ex[2, :, 0] = .9; ex[2, :, 1] = .1
    out['exploitable'] = ex
    rare = probabilities(rng.normal(size=(4, 3, 2))); rare[0, :, 0] = .002; rare[0, :, 1] = .998   # obs 1/3 rare
    out['rare_infosets'] = rare
    sk = probabilities(rng.normal(0, 4., size=(4, 3, 2)))
    sk = np.clip(sk, 1e-4, 1); sk /= sk.sum(-1, keepdims=True)
    out['skewed_actions'] = sk
    return out


def played_of(s, eps=.02):
    return (1 - eps) * s + eps / 2


def baselines():
    rng = np.random.default_rng(5)
    return {'zero': np.zeros((4, 3, 2)), 'wrong_large': rng.normal(0, 5., size=(4, 3, 2)),
            'wrong_sign': -3. * np.ones((4, 3, 2))}


def vr_fn(s, q, table):
    return lambda di, d, o, a, u: vr_contributions(d, o, a, u, s, q, infoset_bk(table, d, o))[0]


def os_fn(s, q, b):
    return lambda di, d, o, a, u: os_contributions(d, o, a, u, s, q, b)


class SingleGameExact(unittest.TestCase):
    def test_episode_law(self):
        for s in fixtures().values():
            pe = episode_probs(played_of(s))
            for d in range(6):
                self.assertAlmostEqual(pe[EPISODES[0] == d].sum(), 1., places=13)

    def test_os_contributions_match_baseline_estimator(self):
        s = fixtures()['nonuniform']; q = played_of(s)
        b = np.random.default_rng(1).normal(size=(4, 3))
        d, o, a, u = simulate(q, np.random.default_rng(2), 2000)
        C = os_contributions(d, o, a, u, s, q, b)
        np.testing.assert_allclose(C.mean(0), os_estimate(d, o, a, u, s, q, b)[0], atol=1e-13)

    def test_vr_zero_baseline_equals_os_zero_baseline(self):
        s = fixtures()['skewed_actions']; q = played_of(s)
        d, o, a, u = simulate(q, np.random.default_rng(3), 3000)
        C = vr_contributions(d, o, a, u, s, q, np.zeros((3000, 3, 2)))[0]
        np.testing.assert_allclose(C, os_contributions(d, o, a, u, s, q, np.zeros((4, 3))), atol=1e-12)

    def test_vr_unbiased_any_baseline(self):
        """E[g] = v_sigma(I, a) exactly, per infoset and action, for every fixture and every baseline (including
        deliberately wrong ones), infoset-level and history-level."""
        rng = np.random.default_rng(7)
        for name, s in fixtures().items():
            q = played_of(s)
            for bn, b in baselines().items():
                m, _ = exact_moments(vr_fn(s, q, b), q, 1, 'iid')
                np.testing.assert_allclose(m.reshape(4, 3, 2), cfv_exact(s), atol=1e-12, err_msg=f'{name}/{bn}')
            hb = rng.normal(0, 3, size=(6, 4, 2))
            f = lambda di, d, o, a, u: vr_contributions(d, o, a, u, s, q, history_bk(hb, di, o))[0]
            m, _ = exact_moments(f, q, 1, 'iid')
            np.testing.assert_allclose(m.reshape(4, 3, 2), cfv_exact(s), atol=1e-12, err_msg=f'{name}/history')

    def test_oracle_history_baseline_removes_action_noise(self):
        """With b(h, a) = the exact sigma-value of (h, a), the action-value estimate at a reached history has no
        action-sampling variance; at the root infoset (always reached, weight one) every per-game estimate equals
        its conditional mean given the deal. Deeper infosets keep reach/visit variance (oracle; test only)."""
        s = fixtures()['nonuniform']; q = played_of(s)
        hb = np.zeros((6, 4, 2))
        for i, (c0, c1) in enumerate(DEALS):
            sh = 1. if c0 > c1 else -1.
            v3 = np.array([-1., 2 * sh]); n3 = s[3, c0] @ v3
            v1 = np.array([sh, n3]); v2 = np.array([1., 2 * sh])
            hb[i, 3] = v3; hb[i, 1] = -v1; hb[i, 2] = -v2
            hb[i, 0] = [s[1, c1] @ v1, s[2, c1] @ v2]
        di, d, o, a, u = EPISODES
        C = vr_contributions(d, o, a, u, s, q, history_bk(hb, di, o))[0].reshape(len(di), -1)
        pe = episode_probs(q)
        for k in range(6):
            e = di == k
            m = pe[e] @ C[e]
            np.testing.assert_allclose(C[e][:, :6], np.broadcast_to(m[:6], (e.sum(), 6)), atol=1e-12)

    def test_baseline_used_on_its_own_batch_is_biased(self):
        """Negative control: a baseline fitted on the same episode (b = realized corrected child value) breaks
        unbiasedness, which is why the learner only uses baselines fitted on earlier batches."""
        s = fixtures()['nonuniform']; q = played_of(s)

        def leak(di, d, o, a, u):
            _, tg = vr_contributions(d, o, a, u, s, q, np.zeros((len(u), 3, 2)))
            bk = np.zeros((len(u), 3, 2)); bk[np.arange(len(u)), :, :] = tg[..., None]
            return vr_contributions(d, o, a, u, s, q, bk)[0]
        m, _ = exact_moments(leak, q, 1, 'iid')
        self.assertGreater(np.abs(m.reshape(4, 3, 2) - cfv_exact(s)).max(), 1e-3)


class BatchDesignsExact(unittest.TestCase):
    """Enumerate every joint sampling outcome of a whole batch (deals and actions)."""

    def brute(self, contrib, q, B, chance, rng_cases):
        di, d, o, a, u = EPISODES
        pe = episode_probs(q)
        C = contrib(di, d, o, a, u).reshape(len(di), -1)
        by = [np.flatnonzero(di == k) for k in range(6)]
        mean = np.zeros(C.shape[1]); sec = np.zeros((C.shape[1],) * 2)
        for deals, pd in rng_cases:
            for combo in itertools.product(*[by[k] for k in deals]):
                p = pd * np.prod(pe[list(combo)])
                x = C[list(combo)].mean(0)
                mean += p * x; sec += p * np.outer(x, x)
        return mean, sec - np.outer(mean, mean)

    def check(self, name, s, table):
        q = played_of(s)
        for kind, f in (('os', os_fn(s, q, np.random.default_rng(3).normal(size=(4, 3)))),
                        ('vr', vr_fn(s, q, table))):
            # dup, B = 2: pair (d, swap d), d uniform
            cases = [((k, SWAP[k]), 1 / 6) for k in range(6)]
            m, c = self.brute(f, q, 2, 'dup', cases)
            em, ec = exact_moments(f, q, 2, 'dup')
            np.testing.assert_allclose(m, em, atol=1e-11, err_msg=f'{name}/{kind}/dup')
            np.testing.assert_allclose(c, ec, atol=1e-10, err_msg=f'{name}/{kind}/dup cov')
            # strat, B = 6: one game per deal; B = 8: 6 + 2 extra deals without replacement
            m, c = self.brute(f, q, 6, 'strat', [(tuple(range(6)), 1.)])
            em, ec = exact_moments(f, q, 6, 'strat')
            np.testing.assert_allclose(c, ec, atol=1e-10, err_msg=f'{name}/{kind}/strat cov')
            np.testing.assert_allclose(m, em, atol=1e-11)
            # iid, B = 2
            cases = [((i, j), 1 / 36) for i in range(6) for j in range(6)]
            m, c = self.brute(f, q, 2, 'iid', cases)
            em, ec = exact_moments(f, q, 2, 'iid')
            np.testing.assert_allclose(c, ec, atol=1e-10, err_msg=f'{name}/{kind}/iid cov')
            # unbiasedness for the vr estimator holds under every design
            if kind == 'vr':
                np.testing.assert_allclose(m.reshape(4, 3, 2), cfv_exact(s), atol=1e-11)

    def test_designs(self):
        fx = fixtures()
        bs = baselines()
        for name in ('nonuniform', 'rare_infosets', 'near_equilibrium'):
            self.check(name, fx[name], bs['wrong_large'])

    def test_strat_remainder(self):
        s = fixtures()['exploitable']; q = played_of(s); f = vr_fn(s, q, np.zeros((4, 3, 2)))
        cases = [(tuple(range(6)) + extra, 1 / 15) for extra in itertools.combinations(range(6), 2)]
        di, d, o, a, u = EPISODES
        # 8 games -> too many joint outcomes with 5 action paths per deal for full brute force on all 24 coords;
        # use 2 extra deals with exact conditional moments per game instead (independent actions given deals).
        pe = episode_probs(q)
        C = f(di, d, o, a, u).reshape(len(di), -1)
        mk = np.array([pe[di == k] @ C[di == k] for k in range(6)])
        Vk = np.array([(C[di == k] * pe[di == k, None]).T @ C[di == k] - np.outer(mk[k], mk[k]) for k in range(6)])
        mean = np.zeros(24); sec = np.zeros((24, 24))
        for deals, p in cases:
            mu = mk[list(deals)].sum(0) / 8
            cv = Vk[list(deals)].sum(0) / 64
            mean += p * mu; sec += p * (cv + np.outer(mu, mu))
        em, ec = exact_moments(f, q, 8, 'strat')
        np.testing.assert_allclose(mean, em, atol=1e-12)
        np.testing.assert_allclose(sec - np.outer(mean, mean), ec, atol=1e-12)

    def test_samplers_marginals_and_bit_identity(self):
        rng = np.random.default_rng(0)
        for ch in ('iid', 'dup', 'strat'):
            di = np.concatenate([sample_deals(rng, 4096, ch) for _ in range(50)])
            cnt = np.bincount(di, minlength=6) / len(di)
            np.testing.assert_allclose(cnt, 1 / 6, atol=4e-3)
        s = fixtures()['nonuniform']; q = played_of(s)
        r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
        a = simulate(q, r1, 4096)
        b = simulate_deals(q, r2, sample_deals(r2, 4096, 'iid'))
        for x, y in zip(a, b):
            self.assertTrue(np.array_equal(x, y))
        di = sample_deals(np.random.default_rng(1), 10, 'dup')
        self.assertTrue(np.array_equal(DEALS[di[1::2]], DEALS[di[::2]][:, ::-1]))


class BaselineFitting(unittest.TestCase):
    def test_learned_head_tracks_targets(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(4, 64))
        h = BaselineHead(64, 1.)
        tgt = rng.normal(size=(4, 3, 2)); mask = np.ones((4, 3, 2), bool)
        h.fit(z, tgt, mask)
        np.testing.assert_allclose(h.predict(z), tgt, atol=1e-10)
        t = TabularBaseline(.5); t.fit(None, tgt, mask)
        np.testing.assert_allclose(t.predict(), .5 * tgt)


def variance_report(path):
    """Exact per-infoset/action variance of every estimator design at every fixture (B = 4096), written as JSON."""
    out = {}
    for name, s in fixtures().items():
        q = played_of(s)
        exact = cfv_exact_conditional(s)
        cv = {'os_zero': None, 'os_wrong': None, 'vr_zero': np.zeros((4, 3, 2)),
              'vr_wrong_large': baselines()['wrong_large'], 'vr_oracle_infoset': exact}
        for ch in ('iid', 'dup', 'strat'):
            for k, b in cv.items():
                if k.startswith('os'):
                    bb = np.zeros((4, 3)) if k == 'os_zero' else np.random.default_rng(3).normal(size=(4, 3))
                    f = os_fn(s, q, bb)
                else:
                    f = vr_fn(s, q, b)
                m, c = exact_moments(f, q, 4096, ch)
                cc = CENTER @ c @ CENTER
                mc = CENTER @ m
                out[f'{name}|{ch}|{k}'] = dict(
                    centered_var=np.diag(cc).reshape(4, 3, 2)[..., 0].tolist(),
                    raw_var=np.diag(c).reshape(4, 3, 2).tolist(),
                    action_cov=[float(c[2 * i, 2 * i + 1]) for i in range(12)],
                    grad_var=float(np.trace(cc)), snr=float(mc @ mc / np.trace(cc)))
    with open(path, 'w') as f:
        json.dump(out, f, indent=0)
    return out


if __name__ == '__main__':
    if os.environ.get('KP3VR_REPORT'):
        variance_report(os.environ['KP3VR_REPORT'])
    unittest.main()
