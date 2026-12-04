# SPDX-License-Identifier: BSL-1.0
"""Variance reduction for autonomous zero-search KP3 self-play (extends `autonomous_kp3`, which is unchanged).

Factors (one at a time; derivation in docs/autonomous-kp3-variance-reduction.md):
  chance     iid | dup | strat     i.i.d. deals; duplicate pairs (a deal and its seat swap, both games counted);
                                   stratified over the 6 ordered deals (B//6 each, remainder without replacement)
  estimator  os | vr | fullwidth   os = the baseline outcome-sampling estimator (eq. E2, per-infoset baseline);
                                   vr = recursive baseline-corrected estimator (eq. V3), action-conditioned control
                                   variates; fullwidth = exact counterfactual values of the current self-play
                                   profile (LABELLED DIAGNOSTIC CONTROL, outside the (0,0) contract)
  baseline   batchmean | zero | tabular | learned
                                   batchmean = baseline arm (previous batch's mean realized return at I, os only);
                                   tabular = running infoset-action table; learned = a linear action-baseline
                                   output layer on the (detached) NNUE strategic latent
  optimism   optimistic | plain    2 g_t - g_{t-1} (baseline arm) or g_t

With chance=iid, estimator=os, baseline=batchmean, optimism=optimistic the runner reproduces
`autonomous_kp3.run` bit for bit (checked by test and by rerun). Exact enumeration appears only in the observer
(evaluation, exact estimator moments) and in the labelled full-width control.
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from autonomous_kp3 import (ARMS, DEALS, OWNER, NNUEActor, Observer, TabularOH, belief_counts, cfv_exact, gate,
                            make_learner, own_reach, public_ranges, reach_weights, returns_by_infoset,
                            sampled_weights, summarize, os_estimate, probabilities)

SWAP = np.array([[j for j, e in enumerate(DEALS) if tuple(e) == (d[1], d[0])][0] for d in DEALS])


# ---------------------------------------------------------------- chance sampling
def sample_deals(rng, B, chance):
    """Deal indices [B] whose per-game marginal is uniform on the 6 deals in every mode."""
    if chance == 'iid':
        return rng.integers(6, size=B)
    if chance == 'dup':
        if B % 2:
            raise ValueError('dup needs an even batch')
        i = rng.integers(6, size=B // 2)
        return np.stack((i, SWAP[i]), 1).reshape(-1)
    if chance == 'strat':
        n, k = divmod(B, 6)
        extra = rng.choice(6, size=k, replace=False)
        return np.concatenate((np.repeat(np.arange(6), n), extra))
    raise ValueError(chance)


def simulate_deals(played, rng, di):
    """`autonomous_kp3.simulate` with the deals given (identical rule code; independent action uniforms)."""
    B = len(di)
    deal = DEALS[di]
    u = rng.random((B, 3))
    obs = np.full((B, 3), -1)
    act = np.full((B, 3), -1)
    obs[:, 0] = 0
    act[:, 0] = (u[:, 0] >= played[0, deal[:, 0], 0]).astype(int)
    bet = act[:, 0] == 1
    obs[:, 1] = np.where(bet, 2, 1)
    act[:, 1] = (u[:, 1] >= played[obs[:, 1], deal[:, 1], 0]).astype(int)
    second = (~bet) & (act[:, 1] == 1)
    obs[second, 2] = 3
    act[second, 2] = (u[second, 2] >= played[3, deal[second, 0], 0]).astype(int)
    show = np.where(deal[:, 0] > deal[:, 1], 1., -1.)
    pay = np.where(bet, np.where(act[:, 1] == 0, 1., 2. * show),
                   np.where(act[:, 1] == 0, show, np.where(act[:, 2] == 0, -1., 2. * show)))
    return deal, obs, act, pay


# ---------------------------------------------------------------- per-game estimators
def _decisions(deal, obs, act, sigma, played):
    B = len(deal)
    valid = obs >= 0
    seat = np.where(valid, OWNER[np.maximum(obs, 0)], 0)
    o, a = np.maximum(obs, 0), np.maximum(act, 0)
    c = deal[np.arange(B)[:, None], seat]
    s = np.where(valid, sigma[o, c, a], 1.)
    q = np.where(valid, played[o, c, a], 1.)
    w = np.zeros((B, 3))                                  # rho_-i(<k) / pi^q_i(<k)  (chance ratio = 1)
    for k in range(3):
        own_q, opp = np.ones(B), np.ones(B)
        for j in range(k):
            mine = valid[:, j] & (seat[:, j] == seat[:, k])
            own_q *= np.where(mine, q[:, j], 1.)
            opp *= np.where(mine, 1., s[:, j] / q[:, j])
        w[:, k] = opp / own_q
    return valid, seat, o, c, a, s, q, w


def os_contributions(deal, obs, act, pay, sigma, played, baseline):
    """Per-game outcome-sampling contributions C[B,4,3,2] (os_estimate = C.mean(0)); baseline[4,3] per infoset."""
    B = len(pay)
    valid, seat, o, c, a, s, q, w = _decisions(deal, obs, act, sigma, played)
    C = np.zeros((B, 4, 3, 2))
    g = np.arange(B)
    for k in range(3):
        cont = np.prod(s[:, k + 1:] / q[:, k + 1:], axis=1)
        ui = np.where(seat[:, k] == 0, pay, -pay)
        val = w[:, k] * cont / q[:, k] * (ui - baseline[o[:, k], c[:, k]])
        v = valid[:, k]
        C[g[v], o[v, k], c[v, k], a[v, k]] += val[v]
    return C


def vr_contributions(deal, obs, act, pay, sigma, played, bk):
    """Recursive baseline-corrected estimator (docs eq. V1-V3). bk[B,3,2]: action baselines of each decision in
    the owner's perspective (must not depend on this batch). Returns per-game C[B,4,3,2] and the baseline-fit
    targets: for each decision, the corrected value of the sampled child in the owner's perspective."""
    B = len(pay)
    valid, seat, o, c, a, s, q, w = _decisions(deal, obs, act, sigma, played)
    sign = np.where(seat == 0, 1., -1.)
    u_next = pay.astype(float).copy()                     # P0 perspective
    U = np.zeros((B, 3, 2))
    target = np.zeros((B, 3))
    g = np.arange(B)
    for k in (2, 1, 0):
        v = valid[:, k]
        b0 = sign[:, k, None] * bk[:, k]
        uh = b0.copy()
        uh[g, a[:, k]] += (u_next - b0[g, a[:, k]]) / q[:, k]
        sk = sigma[o[:, k], c[:, k]]
        target[:, k] = sign[:, k] * u_next
        U[:, k] = uh
        u_next = np.where(v, (sk * uh).sum(1), u_next)
    C = np.zeros((B, 4, 3, 2))
    for k in range(3):
        v = valid[:, k]
        C[g[v], o[v, k], c[v, k]] += (w[:, k] * sign[:, k])[v, None] * U[v, k]
    return C, target


def infoset_bk(table, deal, obs):
    """Per-decision baselines [B,3,2] from an infoset-action table[4,3,2] (owner perspective)."""
    B = len(deal)
    seat = OWNER[np.maximum(obs, 0)]
    return table[np.maximum(obs, 0), deal[np.arange(B)[:, None], seat]]


def history_bk(table, di, obs):
    """Per-decision baselines from a history-action table[6 deals,4,2] (owner perspective); test/diagnostic."""
    return table[di[:, None], np.maximum(obs, 0)]


def os_weights(deal, obs, act, sigma, played):
    """Importance weights of eq. E2 per decision (for IW / ESS diagnostics): (o, c, a, w) of valid decisions."""
    valid, seat, o, c, a, s, q, w = _decisions(deal, obs, act, sigma, played)
    out = []
    for k in range(3):
        cont = np.prod(s[:, k + 1:] / q[:, k + 1:], axis=1)
        v = valid[:, k]
        out.append((o[v, k], c[v, k], a[v, k], (w[:, k] * cont / q[:, k])[v]))
    return [np.concatenate(x) for x in zip(*out)]


def ess_table(deal, obs, act, sigma, played):
    o, c, a, w = os_weights(deal, obs, act, sigma, played)
    ess = np.full((4, 3, 2), np.nan)
    for i in range(4):
        for j in range(3):
            for k in range(2):
                m = (o == i) & (c == j) & (a == k)
                if m.any():
                    ess[i, j, k] = w[m].sum() ** 2 / (m.sum() * (w[m] ** 2).sum())
    q = np.quantile(w, [.5, .9, .99, .999]) if len(w) else np.zeros(4)
    return ess, dict(iw_p50=float(q[0]), iw_p90=float(q[1]), iw_p99=float(q[2]), iw_p999=float(q[3]),
                     iw_max=float(w.max()))


# ---------------------------------------------------------------- exact enumeration (observer / tests only)
def all_episodes():
    """All 30 KP3 episodes as arrays (deal index, deal, obs, act, pay)."""
    di, ob, ac, pa = [], [], [], []
    for i, d in enumerate(DEALS):
        show = 1. if d[0] > d[1] else -1.
        for a0 in (0, 1):
            for a1 in (0, 1):
                if a0 == 0 and a1 == 1:
                    for a2 in (0, 1):
                        di.append(i); ob.append((0, 1, 3)); ac.append((a0, a1, a2))
                        pa.append(-1. if a2 == 0 else 2 * show)
                elif a0 == 0:
                    di.append(i); ob.append((0, 1, -1)); ac.append((a0, a1, -1)); pa.append(show)
                else:
                    di.append(i); ob.append((0, 2, -1)); ac.append((a0, a1, -1)); pa.append(1. if a1 == 0 else 2 * show)
    di = np.array(di)
    return di, DEALS[di], np.array(ob), np.array(ac), np.array(pa)


EPISODES = all_episodes()


def episode_probs(played):
    """Conditional probability of each episode given its deal under the played profile."""
    di, deal, obs, act, _ = EPISODES
    p = np.ones(len(di))
    for k in range(3):
        v = obs[:, k] >= 0
        seat = OWNER[np.maximum(obs[:, k], 0)]
        cc = deal[np.arange(len(di)), seat]
        p *= np.where(v, played[np.maximum(obs[:, k], 0), cc, np.maximum(act[:, k], 0)], 1.)
    return p


CENTER = np.kron(np.eye(12), np.array([[.5, -.5], [-.5, .5]]))   # centering per infoset on the 24-vector


def exact_moments(contrib, played, B, chance):
    """Exact mean and covariance (24x24) of the batch estimator (1/B) sum_g C_g for a per-game contribution
    function `contrib(di, deal, obs, act, pay) -> C[n,4,3,2]` under the given chance design."""
    di, deal, obs, act, pay = EPISODES
    pe = episode_probs(played)
    C = contrib(di, deal, obs, act, pay).reshape(len(di), 24)
    m = np.zeros((6, 24)); V = np.zeros((6, 24, 24))
    for d in range(6):
        e = di == d
        m[d] = pe[e] @ C[e]
        V[d] = (C[e] * pe[e, None]).T @ C[e] - np.outer(m[d], m[d])
    mean = m.mean(0)
    pop = lambda x: (x - x.mean(0)).T @ (x - x.mean(0)) / len(x)
    if chance == 'iid':
        cov = (V.mean(0) + pop(m)) / B
    elif chance == 'strat':
        n, k = divmod(B, 6)
        cov = ((B / 6) * V.sum(0) + k * (6 - k) / 5 * pop(m)) / B ** 2
    elif chance == 'dup':
        pair = m + m[SWAP]
        cov = (B / 2) * ((V + V[SWAP]).mean(0) + pop(pair)) / B ** 2
    else:
        raise ValueError(chance)
    return mean, cov


def expected_aux(sigma, played):
    """Exact expectations of the sampled auxiliary statistics (visit weights, average weights): used only by the
    labelled full-width diagnostic control."""
    di, deal, obs, act, pay = EPISODES
    pe = episode_probs(played) / 6
    vis, om = np.zeros((4, 3)), np.zeros((4, 3))
    for e in range(len(di)):
        v, w = sampled_weights(deal[e:e + 1], obs[e:e + 1], act[e:e + 1], sigma, played)
        vis += pe[e] * v; om += pe[e] * w
    return vis, om


# ---------------------------------------------------------------- learned action baseline (NNUE extension)
class BaselineHead:
    """Smallest NNUE output extension: a linear layer z -> 2*T*A on the strategic latent z (the policy head's input),
    predicting the action-conditioned baseline b(I, a) of every legal action of the acting infoset directly from
    the infostate representation (no successor traversal). The latent is detached: the baseline never trains the
    trunk. Fitting: after each batch, a min-norm exact weighted least-squares step per (seat, card, action) that
    moves the prediction at the visited rows a fraction `rate` toward the batch-mean corrected child value; the
    batch it was fitted on is never baselined by it (it is used from the next batch on)."""

    def __init__(self, width, rate):
        self.W = np.zeros((2, 3, 2, width)); self.b = np.zeros((2, 3, 2)); self.rate = rate

    def predict(self, z):                                  # z [4, D] -> [4, 3, 2] (owner perspective)
        out = np.einsum('scad,od->osca', self.W, z) + self.b[None]
        return out[np.arange(4), OWNER]

    def fit(self, z, target, mask):
        pred = self.predict(z)
        zz = np.concatenate([z, np.ones((4, 1))], 1)
        for o_s in (0, 1):
            rows_all = np.flatnonzero(OWNER == o_s)
            for c in range(3):
                for a in range(2):
                    rows = rows_all[mask[rows_all, c, a]]
                    if not len(rows):
                        continue
                    d = self.rate * (target[rows, c, a] - pred[rows, c, a])
                    x = np.linalg.lstsq(zz[rows], d, rcond=None)[0]
                    self.W[o_s, c, a] += x[:-1]; self.b[o_s, c, a] += x[-1]

    def state(self):
        return dict(W=self.W.copy(), b=self.b.copy())

    def load(self, st):
        self.W, self.b = st['W'].copy(), st['b'].copy()


class TabularBaseline:
    def __init__(self, rate):
        self.t = np.zeros((4, 3, 2)); self.rate = rate

    def predict(self, z=None):
        return self.t.copy()

    def fit(self, z, target, mask):
        self.t = np.where(mask, self.t + self.rate * (target - self.t), self.t)

    def state(self):
        return dict(t=self.t.copy())

    def load(self, st):
        self.t = st['t'].copy()


def fit_targets(target, deal, obs, act):
    tot, n = np.zeros((4, 3, 2)), np.zeros((4, 3, 2))
    B = len(deal)
    for k in range(3):
        v = obs[:, k] >= 0
        o = obs[v, k]
        c = deal[v][np.arange(v.sum()), OWNER[o]]
        np.add.at(tot, (o, c, act[v, k]), target[v, k])
        np.add.at(n, (o, c, act[v, k]), 1.)
    return np.divide(tot, n, out=np.zeros_like(tot), where=n > 0), n > 0


# ---------------------------------------------------------------- runner
def latent_now(L):
    if isinstance(L, TabularOH):
        return np.zeros((4, 1))
    return L.latent(L.net, L.ranges_cache)


def estimator_diagnostics(cfg, sigma, played, base_os, bl_table, B):
    """Exact (observer) moments of every estimator design at the current frozen profile: per-(I,a) variance of
    the raw and centered batch estimates, total gradient variance, SNR. Never read by the learner."""
    out = {}
    designs = [('os', base_os), ('vr0', None)] + ([('vr', bl_table)] if bl_table is not None else [])
    for est, base in designs:
        for ch in ('iid', 'dup', 'strat'):
            if est == 'os':
                f = lambda di, d, o, a, u: os_contributions(d, o, a, u, sigma, played, base)
            else:
                t = np.zeros((4, 3, 2)) if base is None else base
                f = lambda di, d, o, a, u: vr_contributions(d, o, a, u, sigma, played, infoset_bk(t, d, o))[0]
            mean, cov = exact_moments(f, played, B, ch)
            cc = CENTER @ cov @ CENTER
            mc = CENTER @ mean
            tv = float(np.trace(cc))
            out[f'{est}_{ch}'] = dict(raw_var=np.diag(cov).reshape(4, 3, 2).tolist(),
                                      centered_var=np.diag(cc).reshape(4, 3, 2)[..., 0].tolist(),
                                      action_cov=[float(cov[2 * i, 2 * i + 1]) for i in range(12)],
                                      grad_var=tv, signal=float(mc @ mc), snr=float(mc @ mc / max(tv, 1e-300)))
    return out


def run_vr(cfg, root, resume=True):
    """One run. cfg = autonomous_kp3 arm cfg plus chance, estimator, baseline, optimism, bl_rate."""
    import torch
    torch.set_num_threads(1)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    label = cfg['label']
    state_path = root / f'{label}.state.pt.gz'
    L = make_learner(cfg)
    if cfg.get('optimizer') == 'sgd' and not isinstance(L, TabularOH):
        L.opt = torch.optim.SGD(L.net.parameters(), lr=cfg['lr'])
    obs_ = Observer(L, cfg)
    rng = np.random.default_rng(cfg['seed'] + 1_000_003)
    chance, est, bkind = cfg.get('chance', 'iid'), cfg.get('estimator', 'os'), cfg.get('baseline', 'batchmean')
    optimistic = cfg.get('optimism', 'optimistic') == 'optimistic'
    if est == 'os' and bkind not in ('batchmean', 'zero'):
        raise ValueError('os uses the per-infoset batchmean or zero baseline')
    BL = None
    if bkind == 'tabular':
        BL = TabularBaseline(cfg.get('bl_rate', .25))
    elif bkind == 'learned':
        BL = BaselineHead(latent_now_width(L), cfg.get('bl_rate', .25))
    g_prev = np.zeros((4, 3, 2))
    base_tot, base_n = np.zeros((4, 3)), np.zeros((4, 3))
    t0, train_seconds, diag = 0, 0., []
    R = cfg['rounds']
    ghist = np.zeros((R, 4, 3, 2), np.float32); mhist = np.zeros((R, 4, 3, 2), np.float32)
    bhist = np.zeros((R, 4, 3, 2), np.float32)
    # observer logs: acting sigma, intended centered logit step, realised centered logit change (next acting policy)
    shist = np.zeros((R, 4, 3, 2), np.float32); ihist = np.zeros((R, 4, 3, 2), np.float32)
    rhist = np.zeros((R, 4, 3, 2), np.float32)
    G = np.zeros((4, 3, 1)); magnet = np.zeros((4, 3, 2))
    if resume and state_path.exists():
        with gzip.open(state_path, 'rb') as f:
            st = torch.load(f, weights_only=False)
        L.load(st['learner']); rng.bit_generator.state = st['rng']
        g_prev, base_tot, base_n = st['g_prev'], st['base_tot'], st['base_n']
        obs_.ref_acc, obs_.records, obs_.seconds = st['ref_acc'], st['records'], st['observer_seconds']
        t0, train_seconds, diag = st['round'], st['train_seconds'], st['diag']
        ghist, mhist, bhist = st['ghist'], st['mhist'], st['bhist']
        if 'shist' in st:
            shist, ihist, rhist, G, magnet = st['shist'], st['ihist'], st['rhist'], st['G'], st['magnet']
        if BL is not None:
            BL.load(st['baseline'])
    eps, eta, B = cfg['exploration'], cfg['eta'], cfg['batch']
    ckpt_dir = root / f'{label}.checkpoints'; ckpt_dir.mkdir(exist_ok=True)
    for t in range(t0 + 1, R + 1):
        start = time.perf_counter()
        sigma = L.sigma()
        played = (1 - eps) * sigma + eps / 2
        bl_table = None
        os_base = np.divide(base_tot, base_n, out=np.zeros((4, 3)), where=base_n > 0) \
            if bkind == 'batchmean' else np.zeros((4, 3))
        if est == 'fullwidth':
            # LABELLED DIAGNOSTIC CONTROL (outside the (0,0) contract): exact counterfactual values of the
            # current self-play profile; no external teacher, no sampling.
            g = cfv_exact(sigma)
            vis, om = expected_aux(sigma, played)
            st = dict(weight_mean=1., weight_max=1., ess_fraction=1.)
            rt, rn = np.zeros((4, 3)), np.ones((4, 3))
            deal = obs = None
        else:
            di = sample_deals(rng, B, chance)
            deal, obs, act, pay = simulate_deals(played, rng, di)
            if est == 'os':
                g, st = os_estimate(deal, obs, act, pay, sigma, played, os_base)
            else:
                z = latent_now(L)
                bl_table = BL.predict(z) if BL is not None else np.zeros((4, 3, 2))
                C, tg = vr_contributions(deal, obs, act, pay, sigma, played, infoset_bk(bl_table, deal, obs))
                g = C.mean(0)
                _, st = os_estimate(deal, obs, act, pay, sigma, played, np.zeros((4, 3)))   # IW stats only
                if BL is not None:
                    tmean, tmask = fit_targets(tg, deal, obs, act)
                    BL.fit(z, tmean, tmask)               # used from the next batch on
            vis, om = sampled_weights(deal, obs, act, sigma, played)
            rt, rn = returns_by_infoset(deal, obs, pay)
        g -= g.mean(-1, keepdims=True)
        # step size: const (baseline) | sqrt: eta / sqrt(1 + t / tau) | adaptive: per infoset AdaGrad-style
        # eta / sqrt(1 + sum_s ||g_s(I)||^2 / kappa) on the sampled signal (no exact information)
        sched = cfg.get('eta_schedule', 'const')
        if sched == 'const':
            eta_t = eta
        elif sched == 'sqrt':
            eta_t = eta / np.sqrt(1. + t / cfg.get('tau', 64.))
        elif sched == 'adaptive':
            G += (g ** 2).sum(-1, keepdims=True)
            eta_t = eta / np.sqrt(1. + G / cfg.get('kappa', .01))
        else:
            raise ValueError(sched)
        alpha = cfg.get('mmd_alpha', 0.)
        if alpha > 0:
            # magnetic mirror descent (entropy, magnet rho): logits <- (logits + eta g + eta alpha log rho)/(1+eta alpha);
            # R-NaD-style magnet refresh to the current policy every `magnet_every` rounds (0 = fixed uniform)
            lp = np.log(np.clip(sigma, 1e-300, None)); lp -= lp.mean(-1, keepdims=True)
            step = 2 * g - g_prev if optimistic else g
            delta = (eta_t * step + eta_t * alpha * (magnet - lp)) / (1. + eta_t * alpha)
            delta -= delta.mean(-1, keepdims=True)
            me = cfg.get('magnet_every', 0)
            if me and t % me == 0:
                magnet = lp.copy()
            tr = cfg.get('magnet_trail', 0.)
            if tr > 0:                                  # moving magnet trailing the iterate (MMD paper, H.5)
                nxt = lp + delta
                magnet = (1 - tr) * magnet + tr * (nxt - nxt.mean(-1, keepdims=True))
        else:
            delta = eta_t * (2 * g - g_prev) if optimistic else eta_t * g
        if isinstance(L, TabularOH):
            cur_logits = L.theta - L.theta.mean(-1, keepdims=True)
        else:
            with __import__('torch').no_grad():
                f0 = L.fwd
                cur_logits = L.table(L.forward(L.net, L.ranges_cache)); L.fwd = f0
            cur_logits = cur_logits - cur_logits.mean(-1, keepdims=True)
        rd = dict(visit_weight=vis, avg_weight=om, realization_weight=reach_weights(sigma) / 3.,
                  value_target=(np.divide(rt, rn, out=np.zeros_like(rt), where=rn > 0), (rn > 0).astype(float)),
                  belief_target=belief_counts(deal, obs) if deal is not None else np.zeros((4, 3, 3)))
        pr = L.apply(delta, rd)
        if isinstance(L, TabularOH):
            new_logits = L.theta - L.theta.mean(-1, keepdims=True)
        else:
            f0 = L.fwd
            with __import__('torch').no_grad():
                new_logits = L.table(L.forward(L.net, public_ranges(L.policy_with(L.net))))
            L.fwd = f0
            new_logits = new_logits - new_logits.mean(-1, keepdims=True)
        shist[t - 1] = sigma; ihist[t - 1] = delta - delta.mean(-1, keepdims=True); rhist[t - 1] = new_logits - cur_logits
        lam = float(t) if cfg.get('lam', 'linear') == 'linear' else 1.
        if isinstance(L, TabularOH):
            L.accumulate(sigma, lam); ar = {}
        else:
            ar = L.accumulate(sigma, lam, rd)
        obs_.see(t, sigma, lam)
        g_prev = g
        base_tot, base_n = rt, rn
        train_seconds += time.perf_counter() - start
        # observer-side logs (never read by the learner)
        v = cfv_exact(sigma)
        ghist[t - 1] = g; mhist[t - 1] = v - v.mean(-1, keepdims=True)
        if bl_table is not None:
            bhist[t - 1] = bl_table
        if t == 1 or t % cfg['report'] == 0 or t == R:
            extra = {}
            if deal is not None:
                ess, iw = ess_table(deal, obs, act, sigma, played)
                extra.update(iw, ess_min=float(np.nanmin(ess)))
                # exact moments at this round's frozen sigma and this round's baselines
                d = estimator_diagnostics(cfg, sigma, played, os_base, bl_table, B)
                d.update(round=t, ess=ess.tolist())
                if bl_table is not None:
                    # baseline prediction error vs exact infoset-action values of sigma (observer)
                    d['baseline_rmse'] = float(np.sqrt(((bl_table - cfv_exact_conditional(sigma)) ** 2).mean()))
                diag.append(d)
                mine = d[f'os_{chance}' if est == 'os' else (f'vr_{chance}' if BL is not None else f'vr0_{chance}')]
                extra.update(grad_var=mine['grad_var'], snr=mine['snr'])
            row = obs_.record(t, t * B, dict(**st, **pr, **ar, **extra, train_seconds=train_seconds,
                                             visit_min=float(vis.min() * B), **L.counts()))
            if t % cfg['report'] == 0:
                save_deploy_vr(L, ckpt_dir / f'{t:06d}', t // cfg['report'])
            print(label, {k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ('round', 'current', 'deployed_average', 'reference_average', 'grad_var',
                                   'projection_max', 'ess_fraction')}, flush=True)
            if t % (8 * cfg['report']) == 0 or t == R:
                st_ = dict(learner=L.state(), rng=rng.bit_generator.state, g_prev=g_prev, base_tot=base_tot,
                           base_n=base_n, ref_acc=obs_.ref_acc, records=obs_.records,
                           observer_seconds=obs_.seconds, round=t, train_seconds=train_seconds, diag=diag,
                           ghist=ghist, mhist=mhist, bhist=bhist, cfg=cfg, shist=shist, ihist=ihist,
                           rhist=rhist, G=G, magnet=magnet,
                           baseline=BL.state() if BL is not None else None)
                tmp = state_path.with_suffix('.tmp')
                with gzip.open(tmp, 'wb', compresslevel=6) as f:
                    torch.save(st_, f)
                tmp.replace(state_path)
    np.savez_compressed(root / f'{label}.signals.npz', g=ghist, mean=mhist, baseline=bhist, sigma=shist,
                        intended=ihist, realised=rhist)
    with gzip.open(root / f'{label}.estimators.json.gz', 'wt') as f:
        json.dump(diag, f)
    return summarize(cfg, obs_, root, train_seconds)


def latent_now_width(L):
    return 1 if isinstance(L, TabularOH) else L.net.policy.in_features


def cfv_exact_conditional(sigma):
    """Exact counterfactual values normalized by counterfactual reach (the quantity an infoset baseline estimates),
    observer only. Normalizer x(I) = pi_c pi_-i^sigma(I)."""
    v = cfv_exact(sigma)
    x = np.ones((4, 3)) / 3
    for k in range(3):
        oth = [c for c in range(3) if c != k]
        x[1, k] = sigma[0, oth, 0].sum() / 6
        x[2, k] = sigma[0, oth, 1].sum() / 6
        x[3, k] = sigma[1, oth, 1].sum() / 6
    return v / np.maximum(x, 1e-300)[..., None]


def save_deploy_vr(L, path, idx):
    """Compressed deployment checkpoint. The average network's trunk is frozen at its deterministic initial weights
    (cold seed or Phase E), so only its policy head is stored, with a hash of the frozen trunk; the current network
    is stored as its policy head (and, every 8th checkpoint, in full)."""
    import torch
    if isinstance(L, TabularOH):
        np.savez_compressed(path.with_suffix('.npz'), current=L.sigma(), average=L.average())
        return
    d = dict(avg_head={k: v.clone() for k, v in L.avg.policy.state_dict().items()},
             avg_trunk_sha=trunk_hash(L.avg),
             cur_head={k: v.clone() for k, v in L.net.policy.state_dict().items()},
             cur_trunk_sha=trunk_hash(L.net),
             current_table=L.current(), average_table=L.average())
    if idx % 8 == 0 or L.mode == 'head':
        if L.mode != 'head':
            d['current_full'] = L.net.state_dict()
    with gzip.open(str(path) + '.pt.gz', 'wb', compresslevel=6) as f:
        torch.save(d, f)


def trunk_hash(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        if not k.startswith('policy.'):
            h.update(k.encode()); h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--arm', required=True, choices=tuple(ARMS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rounds', type=int, default=8192)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--exploration', type=float, default=.02)
    p.add_argument('--report', type=int, default=128)
    p.add_argument('--chance', default='iid', choices=('iid', 'dup', 'strat'))
    p.add_argument('--estimator', default='os', choices=('os', 'vr', 'fullwidth'))
    p.add_argument('--baseline', default='batchmean', choices=('batchmean', 'zero', 'tabular', 'learned'))
    p.add_argument('--optimism', default='optimistic', choices=('optimistic', 'plain'))
    p.add_argument('--bl-rate', type=float, default=.25)
    p.add_argument('--tag', default='')
    p.add_argument('--eta', type=float, default=None)
    p.add_argument('--eta-schedule', default='const', choices=('const', 'sqrt', 'adaptive'))
    p.add_argument('--mmd-alpha', type=float, default=0.)
    p.add_argument('--magnet-every', type=int, default=0)
    p.add_argument('--magnet-trail', type=float, default=0.)
    p.add_argument('--optimizer', default='adam', choices=('adam', 'sgd'))
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--steps', type=int, default=None)
    a = p.parse_args()
    from pathlib import Path as P
    from autonomous_kp3 import ARMS as A
    cfg = dict(A[a.arm], seed=a.seed, rounds=a.rounds, batch=a.batch, exploration=a.exploration, report=a.report,
               lam='linear', arm=a.arm, chance=a.chance, estimator=a.estimator, baseline=a.baseline,
               optimism=a.optimism, bl_rate=a.bl_rate, eta_schedule=a.eta_schedule, mmd_alpha=a.mmd_alpha,
               magnet_every=a.magnet_every, magnet_trail=a.magnet_trail, optimizer=a.optimizer)
    for k in ('eta', 'lr', 'steps'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg['label'] = (f'{a.arm}-fullwidth-{a.optimism}{a.tag}-{a.seed}' if a.estimator == 'fullwidth' else
                    f'{a.arm}-{a.chance}-{a.estimator}-{a.baseline}-{a.optimism}{a.tag}-{a.seed}')
    if cfg.get('warm'):
        cfg['warm'] = str(P(__file__).resolve().parents[1] / cfg['warm'].format(seed=a.seed))
    out = run_vr(cfg, a.output)
    print(json.dumps({k: v for k, v in out['gates'].items()}, default=float))


if __name__ == '__main__':
    main()
