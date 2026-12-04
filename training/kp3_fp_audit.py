# SPDX-License-Identifier: BSL-1.0
"""Independent audit of the K-series learner (`autonomous_kp3`) against analytic / numerical references.

A1  counterfactual values: cfv_exact vs a finite-difference derivative of the exact expected payoff with respect
    to unnormalised behaviour probabilities, divided by own reach (independent enumeration of the 30 episodes).
A2  outcome-sampling estimator (eq. E2, eps=.02): exact mean (bias of the centred signal) and exact per-round
    covariance at B=4096, at uniform, at a random interior profile and at the LP equilibrium.
A3  exploitability units: half_nashconv vs an independent generic-tree best response; game value -1/18.
A4  step size: deterministic signal |eta * centred g| vs per-round noise std of eta*(2g_t - g_{t-1}).
A5  warm start: tabular optimistic Hedge started at the equilibrium, exact vs sampled signal, eta in {1, .1}:
    systematic drift (exact) vs constant-step fluctuation (sampled); floor scaling with eta.
A6  realisation-weighted averaging: payoff of the average equals the weighted mean payoff of the iterates.
"""
import json
from pathlib import Path

import numpy as np

from autonomous_kp3 import (DEALS, OWNER, audit_half_nashconv, cfv_exact, half_nashconv, os_estimate, own_reach,
                            probabilities, realization_average, reference_equilibrium, simulate)
from autonomous_kp3_vr import CENTER, EPISODES, exact_moments, os_contributions

OUT = Path(__file__).resolve().parents[1] / 'results/calibration/kp3-first-principles/audit'


def expected_payoff(beh):
    """P0's expected payoff with unnormalised behaviour weights beh[obs, card, a] (multilinear)."""
    di, deal, obs, act, pay = EPISODES
    tot = 0.
    for e in range(len(di)):
        p = 1. / 6
        for k in range(3):
            if obs[e, k] >= 0:
                p *= beh[obs[e, k], deal[e, OWNER[obs[e, k]]], act[e, k]]
        tot += p * pay[e]
    return tot


def numeric_cfv(sigma, h=1e-6):
    v = np.zeros((4, 3, 2))
    r = own_reach(sigma)
    for o in range(4):
        for c in range(3):
            for a in range(2):
                bp, bm = sigma.copy(), sigma.copy()
                bp[o, c, a] += h; bm[o, c, a] -= h
                d = (expected_payoff(bp) - expected_payoff(bm)) / (2 * h)
                sign = 1. if OWNER[o] == 0 else -1.
                v[o, c, a] = sign * d / r[o, c]
    return v


def profiles():
    rng = np.random.default_rng(3)
    return dict(uniform=np.full((4, 3, 2), .5), random=probabilities(rng.normal(0, 1, (4, 3, 2))),
                equilibrium=reference_equilibrium())


def a1():
    out = {}
    for k, s in profiles().items():
        s = np.clip(s, 1e-3, 1); s = s / s.sum(-1, keepdims=True)
        out[k] = float(np.abs(numeric_cfv(s) - cfv_exact(s)).max())
    return out


def a2_a4(B=4096, eps=.02, eta=1.):
    out = {}
    for k, s in profiles().items():
        played = (1 - eps) * s + eps / 2
        f = lambda di, deal, obs, act, pay: os_contributions(deal, obs, act, pay, s, played, np.zeros((4, 3)))
        mean, cov = exact_moments(f, played, B, 'iid')
        cm = CENTER @ mean
        ccov = CENTER @ cov @ CENTER
        ref = (CENTER @ cfv_exact(s).reshape(24))
        sd = np.sqrt(np.diag(ccov)).reshape(4, 3, 2)[..., 0]
        sig = np.abs(ref.reshape(4, 3, 2)[..., 0])
        # optimistic signal 2g_t - g_{t-1}: independent rounds -> variance 5x
        out[k] = dict(centred_bias_max=float(np.abs(cm - ref).max()),
                      per_round_noise_sd=sd.tolist(), optimistic_step_noise_sd_max=float(eta * np.sqrt(5) * sd.max()),
                      signal_abs=sig.tolist(),
                      snr_median=float(np.median(sig / sd)), snr_min=float((sig / sd).min()))
    return out


def a3():
    out = {}
    for k, s in profiles().items():
        out[k] = dict(half_nashconv=half_nashconv(s), independent=audit_half_nashconv(s))
    s = reference_equilibrium()
    out['game_value_p0'] = float((cfv_exact(s)[0] * s[0]).sum())
    return out


def warm_logits(clip=12.):
    s = np.clip(reference_equilibrium(), np.exp(-clip), 1)
    th = np.log(s / s.sum(-1, keepdims=True))
    return th - th.mean(-1, keepdims=True)


def a5(rounds=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024), seeds=8, B=4096, eps=.02):
    out = {}
    for eta in (1., .1):
        for sampled in (False, True):
            curves = []
            for sd in range(seeds if sampled else 1):
                rng = np.random.default_rng(100 + sd)
                th = warm_logits(); gp = np.zeros((4, 3, 2)); base_tot = np.zeros((4, 3)); base_n = np.zeros((4, 3))
                cur = []
                for t in range(1, rounds[-1] + 1):
                    s = probabilities(th)
                    if sampled:
                        played = (1 - eps) * s + eps / 2
                        deal, obs, act, pay = simulate(played, rng, B)
                        bl = np.divide(base_tot, base_n, out=np.zeros((4, 3)), where=base_n > 0)
                        g, _ = os_estimate(deal, obs, act, pay, s, played, bl)
                    else:
                        g = cfv_exact(s)
                    g = g - g.mean(-1, keepdims=True)
                    th = th + eta * (2 * g - gp); gp = g
                    if t in rounds:
                        cur.append(half_nashconv(probabilities(th)))
                curves.append(cur)
            c = np.array(curves)
            out[f'eta{eta:g}-{"sampled" if sampled else "exact"}'] = dict(
                rounds=list(rounds), mean=c.mean(0).tolist(), min=c.min(0).tolist(), max=c.max(0).tolist())
    return out


def a6(T=200):
    """Kuhn's theorem check: payoff of the realisation-weighted behavioural average against a fixed opponent equals
    the weighted mean of the iterates' payoffs (for each seat)."""
    rng = np.random.default_rng(5)
    opp = probabilities(rng.normal(0, 1, (4, 3, 2)))
    acc = np.zeros((4, 3, 2)); W = 0.; pay = np.zeros(2); err = []
    for t in range(1, T + 1):
        s = probabilities(rng.normal(0, 1, (4, 3, 2)))
        acc += t * own_reach(s)[..., None] * s
        for seat in (0, 1):
            m = OWNER == seat
            mix = np.where(m[:, None, None], s, opp)
            pay[seat] += t * expected_payoff(mix)
        W += t
    avg = realization_average(acc)
    for seat in (0, 1):
        m = OWNER == seat
        err.append(abs(expected_payoff(np.where(m[:, None, None], avg, opp)) - pay[seat] / W))
    return dict(max_abs=float(max(err)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(A1_cfv_vs_numeric=a1(), A2_A4_os_moments=a2_a4(), A3_units=a3(), A6_average=a6())
    print(json.dumps(res, indent=1)[:3000], flush=True)
    res['A5_warm_start'] = a5()
    (OUT / 'audit.json').write_text(json.dumps(res, indent=1))
    for k, v in res['A5_warm_start'].items():
        print(k, ['%.1e' % x for x in v['mean']])


if __name__ == '__main__':
    main()
