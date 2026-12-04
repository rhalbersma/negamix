# SPDX-License-Identifier: BSL-1.0
"""Autonomous zero-search self-play in three-card Kuhn poker (KP3).

Contract (0,0): zero-ply playing and training search, no teacher, no hypothetical successor evaluation, no exact
action values, no enumeration of alternative actions or private deals during learning. Every learning signal is a
function of sampled self-play trajectories (the deal, the realized actions with their sampling odds, the payoff).
The simulator only runs the rules and samples chance. Exact best responses are observers whose results are never
read by a learner (see `Observer`).

Derivation: docs/autonomous-kp3-selfplay.md.  Learners:
  K1  TabularOH      tabular local optimistic Hedge on outcome-sampled counterfactual values
  K2  HeadOH         frozen NNUE trunk, policy head moved by a weighted least-squares projection of the K1 step
  K3  NetOH          the whole NNUE moved by Adam on the same projection loss (optionally value / belief heads)
"""
import argparse
import copy
import gzip
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- rules (public states 0..3 = the kuhn() charts)
# obs 0: P0 opens (check, bet); obs 1: P1 after check (check, bet); obs 2: P1 after bet (fold, call);
# obs 3: P0 after check-bet (fold, call).
OWNER = np.array([0, 1, 1, 0])
LEVEL = np.array([0, 1, 1, 2])
DEALS = np.array([(a, b) for a in range(3) for b in range(3) if a != b])      # 6 equiprobable deals
GAME_VALUE = -1. / 18.                                                        # P0's value


def probabilities(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def simulate(played, rng, batch):
    """Self-play episodes under the behaviour table `played[obs, card, action]`.

    Returns cards [B, 2], decision records obs/act [B, 3] (-1 = no decision) and P0's payoff [B]."""
    deal = DEALS[rng.integers(6, size=batch)]
    u = rng.random((batch, 3))
    obs = np.full((batch, 3), -1)
    act = np.full((batch, 3), -1)
    obs[:, 0] = 0
    act[:, 0] = (u[:, 0] >= played[0, deal[:, 0], 0]).astype(int)
    bet = act[:, 0] == 1
    obs[:, 1] = np.where(bet, 2, 1)
    act[:, 1] = (u[:, 1] >= played[obs[:, 1], deal[:, 1], 0]).astype(int)
    second = (~bet) & (act[:, 1] == 1)                                         # check-bet: P0 decides again
    obs[second, 2] = 3
    act[second, 2] = (u[second, 2] >= played[3, deal[second, 0], 0]).astype(int)
    show = np.where(deal[:, 0] > deal[:, 1], 1., -1.)
    pay = np.where(bet, np.where(act[:, 1] == 0, 1., 2. * show),
                   np.where(act[:, 1] == 0, show, np.where(act[:, 2] == 0, -1., 2. * show)))
    return deal, obs, act, pay


# ---------------------------------------------------------------- outcome-sampling counterfactual estimator

def os_estimate(deal, obs, act, pay, sigma, played, baseline):
    """Unbiased outcome-sampling estimate of counterfactual action values under the target profile `sigma`
    from episodes sampled under `played` (both players and chance on-policy).

    For decision k of player i at infoset I = (obs_k, own card), sampled action a_k:
        g[I, a_k] += rho_opp(<k) * rho_cont(>k) * (u_i - b[I]) / (q_own(<k) * q(a_k | I))  / B
    rho = sigma / played over the opponent's earlier and everyone's later decisions; q_own = own played reach.
    Chance is sampled on-policy, so its likelihood ratio is one. E[g[I, a]] = v_sigma(I, a) - b[I] x(I) with
    x(I) = pi_c(I) pi_-i^sigma(I) action-independent (docs, eq. E3). Returns g[4, 3, 2] and statistics.

    Inputs are only the sampled episode records and the learner's own sigma/played tables."""
    B = len(pay)
    seat = np.where(obs >= 0, OWNER[np.maximum(obs, 0)], -1)
    card = np.where(seat >= 0, deal[np.arange(B)[:, None], np.maximum(seat, 0)], -1)
    valid = obs >= 0
    o, c, a = np.maximum(obs, 0), np.maximum(card, 0), np.maximum(act, 0)
    s = np.where(valid, sigma[o, c, a], 1.)
    q = np.where(valid, played[o, c, a], 1.)
    ratio = s / q
    g = np.zeros((4, 3, 2))
    weights = []
    for k in range(3):
        v = valid[:, k]
        i = seat[:, k]
        own_q = np.ones(B)
        opp = np.ones(B)
        for j in range(k):
            mine = seat[:, j] == i
            own_q *= np.where(mine, q[:, j], 1.)
            opp *= np.where(mine, 1., ratio[:, j])
        cont = np.ones(B)
        for j in range(k + 1, 3):
            cont *= ratio[:, j]
        w = opp * cont / (own_q * q[:, k])
        ui = np.where(i == 0, pay, -pay)
        val = w * (ui - baseline[o[:, k], c[:, k]])
        np.add.at(g, (o[v, k], c[v, k], a[v, k]), val[v] / B)
        weights.append(w[v])
    w = np.concatenate(weights)
    stats = dict(weight_mean=float(w.mean()), weight_max=float(w.max()),
                 ess_fraction=float(w.sum() ** 2 / (len(w) * (w ** 2).sum())))
    return g, stats


def visit_stats(deal, obs):
    """Visit counts n[obs, own card] and realized-return sums (sampled labels for baselines / value heads)."""
    n = np.zeros((4, 3))
    for k in range(3):
        v = obs[:, k] >= 0
        o = obs[v, k]
        np.add.at(n, (o, deal[v][np.arange(v.sum()), OWNER[o]]), 1.)
    return n


def returns_by_infoset(deal, obs, pay):
    tot, n = np.zeros((4, 3)), np.zeros((4, 3))
    for k in range(3):
        v = obs[:, k] >= 0
        o = obs[v, k]
        cards = deal[v][np.arange(v.sum()), OWNER[o]]
        ui = np.where(OWNER[o] == 0, pay[v], -pay[v])
        np.add.at(tot, (o, cards), ui)
        np.add.at(n, (o, cards), 1.)
    return tot, n


# ---------------------------------------------------------------- learner-side own sequence form

def own_reach(sigma):
    """Own reach pi_i(I) of each infoset under the learner's own table (no environment information)."""
    r = np.ones((4, 3))
    r[3] = sigma[0, :, 0]                       # P0 reaches obs 3 after checking with the same card
    return r


def public_ranges(sigma):
    """Own-reach range factors [obs, seat, card] of the public states (PBS ranges of the self-model)."""
    r = np.ones((4, 2, 3))
    r[1, 0] = sigma[0, :, 0]
    r[2, 0] = sigma[0, :, 1]
    r[3, 0] = sigma[0, :, 0]
    r[3, 1] = sigma[1, :, 1]
    return r


# ---------------------------------------------------------------- observers (never read by a learner)

def cfv_exact(sigma):
    """Exact counterfactual values v[obs, card, a] (owner's perspective). Observer/test use only."""
    v = np.zeros((4, 3, 2))
    for c0, c1 in DEALS:
        show = 1. if c0 > c1 else -1.
        p = sigma
        # values from P0 perspective of each node given deal
        v3 = np.array([-1., 2 * show])                              # obs 3 actions (P0)
        n3 = p[3, c0] @ v3
        v1 = np.array([show, n3])                                   # obs 1 actions (P1), P0 view
        n1 = p[1, c1] @ v1
        v2 = np.array([1., 2 * show])
        n2 = p[2, c1] @ v2
        v0 = np.array([n1, n2])
        pc = 1. / 6
        v[0, c0] += pc * v0
        v[1, c1] += pc * p[0, c0, 0] * (-v1)
        v[2, c1] += pc * p[0, c0, 1] * (-v2)
        v[3, c0] += pc * p[1, c1, 1] * v3
    return v


def best_response_values(sigma):
    """(BR value of P0 vs sigma_1, BR value of P1 vs sigma_0), each in its own perspective."""
    br0 = 0.
    for c0 in range(3):
        opp = [c for c in range(3) if c != c0]
        tot3 = np.zeros(2); tot1 = np.zeros(2); tot2 = np.zeros(2)
        for c1 in opp:
            show = 1. if c0 > c1 else -1.
            w = 1. / 6
            tot3 += w * sigma[1, c1, 1] * np.array([-1., 2 * show])
            tot1 += w * np.array([show * sigma[1, c1, 0], 0.])
            tot2 += w * (sigma[2, c1] @ np.array([1., 2 * show]))
        check = tot1[0] + tot3.max()
        bet = tot2[0]
        br0 += max(check, bet)
    br1 = 0.
    for c1 in range(3):
        opp = [c for c in range(3) if c != c1]
        a1 = np.zeros(2); a2 = np.zeros(2)
        for c0 in opp:
            show = 1. if c0 > c1 else -1.
            w = 1. / 6
            a1 += w * sigma[0, c0, 0] * np.array([-show, -(sigma[3, c0] @ np.array([-1., 2 * show]))])
            a2 += w * sigma[0, c0, 1] * np.array([-1., -2 * show])
        br1 += a1.max() + a2.max()
    return br0, br1


def half_nashconv(sigma):
    b0, b1 = best_response_values(sigma)
    return .5 * (b0 + b1)


def audit_half_nashconv(sigma):
    """Independent implementation (generic compiled tree, `generic_neural_tree.best_responses`)."""
    from generic_leduc_games import kuhn
    from generic_neural_tree import best_responses
    tree = kuhn()
    rows = np.array([sigma[o, r] for o, r in tree.groups])
    br = best_responses(rows, tree.data)
    return float(.5 * (br[0] + br[1]))


def reference_equilibrium(alpha=1. / 6):
    """A member of KP3's equilibrium family (closed form; used for teacher-conditioned ranges, diagnostic)."""
    s = np.zeros((4, 3, 2))
    s[0, :, 1] = [alpha, 0., 3 * alpha]
    s[1, :, 1] = [1. / 3, 0., 1.]
    s[2, :, 1] = [0., 1. / 3, 1.]
    s[3, :, 1] = [0., alpha + 1. / 3, 1.]
    s[..., 0] = 1 - s[..., 1]
    return s


def realization_average(acc):
    tot = acc.sum(-1, keepdims=True)
    return np.where(tot > 0, acc / np.where(tot > 0, tot, 1.), .5)


# ---------------------------------------------------------------- learners

class TabularOH:
    """K1: local optimistic Hedge per infoset; tabular realization-weighted average."""
    kind = 'tabular'

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.theta = rng.normal(0., .9, size=(4, 3, 2))
        self.acc = np.zeros((4, 3, 2))

    def sigma(self):
        return probabilities(self.theta)

    def apply(self, delta, round_data):
        self.theta += delta
        return dict(projection_rmse=0., projection_max=0., realization_kl=0.)

    def accumulate(self, sigma, weight):
        self.acc += weight * own_reach(sigma)[..., None] * sigma

    def average(self):
        return realization_average(self.acc)

    def state(self):
        return dict(theta=self.theta.copy(), acc=self.acc.copy())

    def load(self, st):
        self.theta, self.acc = st['theta'].copy(), st['acc'].copy()

    def counts(self):
        return dict(parameters=int(self.theta.size), forward=0, backward=0, optimizer_updates=0)


class NNUEActor:
    """The NegamixNNUE playing network as a self-play actor (K2/K3/K4/K5).

    The acting policy is read in the 'own' context: level by level, with the own-reach range factors of the
    network's own policy as inputs (a self-model; no environment information). Learning moves the network so
    that its centered logits at the acting rows approach the intended mirror step (logits + delta); K2 solves
    this exactly in the policy-head coordinates (frozen trunk), K3 takes Adam steps on all parameters.
    An optional separate average-policy network is trained only from sampled data (see `accumulate`)."""

    def __init__(self, seed, warm=None, heads=('policy',), lr=1e-3, steps=8, mode='full', average='net',
                 closure=None):
        import torch
        from belief_bootstrap_game import Benchmark
        from negamix_nnue import NegamixNNUE
        self.torch = torch
        g = self.g = Benchmark('kuhn')
        if g.chance.shape != (4, 3, 3) or list(g.seat) != list(OWNER):
            raise ValueError('unexpected KP3 public chart')
        self.net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=True).double()
        self.net.initialize(30_000 + seed)
        if warm is not None:
            self.net.load_state_dict(warm)
        self.compat = torch.from_numpy(g.chance)
        self.type_mask = torch.from_numpy(np.stack((g.chance.sum(2) > 0, g.chance.sum(1) > 0), axis=1))
        self.legal = torch.from_numpy(g.legal)
        self.idx = (torch.arange(4), torch.from_numpy(OWNER))
        self.heads, self.mode, self.steps, self.lr = heads, mode, steps, lr
        self.fixed_point_passes = 3
        self.closure = closure == 'head'
        self.fwd = self.bwd = self.updates = 0
        if mode == 'head':
            self.net.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr) if mode != 'head' else None
        self.avg = None
        if average == 'net':
            # separate average-policy network: same architecture, trunk frozen at the initial (cold or warm)
            # weights, policy head fitted by exact weighted least squares to sampled running-average targets
            self.avg = copy.deepcopy(self.net).requires_grad_(False)
            self.avg_opt = None
            self.avg_mass = np.zeros((4, 3))        # cumulative sampled realization weight per infoset (normalizer)
        self.ranges_cache = None

    # -------- inference
    def forward(self, net, ranges):
        self.fwd += 4
        r = None if ranges is None else self.torch.from_numpy(np.ascontiguousarray(ranges))
        return net(self.g.features, self.compat, self.type_mask, self.legal, r)

    @staticmethod
    def table(out):
        return out['policy_logits'].detach().numpy()[np.arange(4), OWNER]       # [obs, card, A]

    def policy_with(self, net, context='own', ranges=None):
        with self.torch.no_grad():
            if context == 'learned':
                return probabilities(self.table(self.forward(net, None)))
            if context == 'given':
                return probabilities(self.table(self.forward(net, ranges)))
            r = np.ones((4, 2, 3))
            for _ in range(3):                                                   # three public levels
                p = probabilities(self.table(self.forward(net, r)))
                r = public_ranges(p)
            return p

    def sigma(self):
        self.ranges_cache = public_ranges(self.policy_with(self.net))
        with self.torch.no_grad():
            return probabilities(self.table(self.forward(self.net, self.ranges_cache)))

    def values(self):
        with self.torch.no_grad():
            v = self.forward(self.net, self.ranges_cache)['values'].numpy()
        return v[np.arange(4), OWNER]

    def latent(self, net, ranges):
        out = {}
        h = net.policy.register_forward_hook(lambda m, i, o: out.__setitem__('z', i[0]))
        with self.torch.no_grad():
            self.forward(net, ranges)
        h.remove()
        return out['z'].numpy()

    # -------- projection of an intended logit step
    def project(self, net, opt, ranges, target, w, extra=None):
        torch = self.torch
        tgt = target - target.mean(-1, keepdims=True)
        if opt is None:                                   # exact weighted least squares, policy-head coordinates
            z = np.concatenate([self.latent(net, ranges), np.ones((4, 1))], 1)
            with torch.no_grad():
                cur = self.table(self.forward(net, ranges))
            d = tgt - (cur - cur.mean(-1, keepdims=True))
            W = net.policy.weight.detach().numpy().reshape(2, 3, 2, -1).copy()
            b = net.policy.bias.detach().numpy().reshape(2, 3, 2).copy()
            for s in (0, 1):
                rows = np.flatnonzero(OWNER == s)
                for c in range(3):
                    sw = np.sqrt(w[rows, c])
                    if sw.sum() <= 0:
                        continue
                    x = np.linalg.lstsq(z[rows] * sw[:, None], d[rows, c] * sw[:, None], rcond=None)[0]
                    W[s, c] += .5 * x[:-1].T                  # split the centered change evenly over 2 logits
                    b[s, c] += .5 * x[-1]
                    W[s, c] -= .5 * x[:-1].T[::-1]
                    b[s, c] -= .5 * x[-1][::-1]
            with torch.no_grad():
                net.policy.weight.copy_(torch.from_numpy(W.reshape(12, -1)))
                net.policy.bias.copy_(torch.from_numpy(b.reshape(12)))
            self.updates += 1
            return
        r = torch.from_numpy(np.ascontiguousarray(ranges))
        T = torch.from_numpy(tgt)
        wt = torch.from_numpy(w)
        for _ in range(self.steps):
            out = net(self.g.features, self.compat, self.type_mask, self.legal, r)
            lg = out['policy_logits'][self.idx]
            loss = (wt[..., None] * (lg - lg.mean(-1, keepdim=True) - T) ** 2).sum() / max(wt.sum(), 1e-300)
            if extra is not None:
                loss = loss + extra(net, out)
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.fwd += 4; self.bwd += 4; self.updates += 1

    def apply(self, delta, rd):
        torch = self.torch
        with torch.no_grad():
            cur = self.table(self.forward(self.net, self.ranges_cache))
        target = cur + delta
        w = rd['visit_weight']

        def extra(net, out):
            loss = 0.
            if 'value' in self.heads:
                vt, vn = rd['value_target']
                m = torch.from_numpy(vn)
                loss = loss + (m * (out['values'][self.idx] - torch.from_numpy(vt)) ** 2).sum() / m.sum()
            if 'belief' in self.heads:
                J = torch.from_numpy(rd['belief_target'])          # sampled deal counts per public state
                lb = net(self.g.features, self.compat, self.type_mask, self.legal, None)['joint'].reshape(4, 3, 3)
                self.fwd += 4
                loss = loss - (J * torch.log(lb.clamp_min(1e-300))).sum() / J.sum()
            return loss
        self.project(self.net, self.opt, self.ranges_cache, target, w,
                     extra if self.heads != ('policy',) and self.opt is not None else None)
        if self.opt is None or self.closure:
            # the acting policy reads its own ranges: re-solve at the post-update own ranges (fixed point).
            # K3 with closure='head': after the Adam steps on all parameters, the remaining residual at the
            # acting rows is removed exactly in the policy-head coordinates (same solve as K2).
            for _ in range(self.fixed_point_passes):
                self.project(self.net, None, public_ranges(self.policy_with(self.net)), target, w)
        with torch.no_grad():
            # the policy that will actually act next round (own context, post-update ranges)
            new = self.table(self.forward(self.net, public_ranges(self.policy_with(self.net))))
        err = (new - new.mean(-1, keepdims=True)) - (target - target.mean(-1, keepdims=True))
        p_int, p_new = probabilities(target), probabilities(new)
        kl = (p_int * (np.log(p_int) - np.log(p_new))).sum(-1)
        rw = rd['realization_weight']
        return dict(projection_rmse=float(np.sqrt((w[..., None] * err ** 2).sum() / (2 * w.sum()))),
                    projection_max=float(np.abs(err).max()),
                    realization_kl=float((rw * kl).sum() / rw.sum()))

    def accumulate(self, sigma, weight, rd):
        """Average-policy network, sampled data only: for each visited infoset I with sampled own-reach weight
        omega_t(I) (docs eq. A2), the running realization average x <- x + (lambda_t omega_t / M_t)(sigma_t - x),
        M_t = sum_s lambda_s omega_s(I), is taken as this round's regression target for the average network's
        acting row (its own 'own'-context policy)."""
        if self.avg is None:
            return dict()
        om = weight * rd['avg_weight']
        self.avg_mass += om
        frac = np.divide(om, self.avg_mass, out=np.zeros_like(om), where=self.avg_mass > 0)
        ranges = public_ranges(self.policy_with(self.avg))
        with self.torch.no_grad():
            lg = self.table(self.forward(self.avg, ranges))
        cur = probabilities(lg)
        tp = np.clip(cur + frac[..., None] * (sigma - cur), 1e-300, None)
        target = np.log(tp)
        w = (om > 0).astype(float)
        self.project(self.avg, self.avg_opt, ranges, target, w)
        for _ in range(self.fixed_point_passes):                       # own-context fixed point (see apply)
            self.project(self.avg, None, public_ranges(self.policy_with(self.avg)), target, w)
        with self.torch.no_grad():
            new = self.table(self.forward(self.avg, public_ranges(self.policy_with(self.avg))))
        err = (new - new.mean(-1, keepdims=True)) - (target - target.mean(-1, keepdims=True))
        return dict(avg_projection_max=float(np.abs(err[w > 0]).max()) if w.any() else 0.)

    def average(self, context='own', ranges=None):
        return self.policy_with(self.avg if self.avg is not None else self.net, context, ranges)

    def current(self, context='own', ranges=None):
        return self.policy_with(self.net, context, ranges)

    def state(self):
        st = dict(net=self.net.state_dict(), opt=self.opt.state_dict() if self.opt else None,
                  counters=(self.fwd, self.bwd, self.updates))
        if self.avg is not None:
            st.update(avg=self.avg.state_dict(), avg_opt=self.avg_opt.state_dict() if self.avg_opt else None,
                      avg_mass=self.avg_mass.copy())
        return st

    def load(self, st):
        self.net.load_state_dict(st['net'])
        if self.opt is not None:
            self.opt.load_state_dict(st['opt'])
        if self.avg is not None:
            self.avg.load_state_dict(st['avg'])
            if self.avg_opt is not None:
                self.avg_opt.load_state_dict(st['avg_opt'])
            self.avg_mass = st['avg_mass'].copy()
        self.fwd, self.bwd, self.updates = st['counters']

    def counts(self):
        total = int(sum(p.numel() for p in self.net.parameters()))
        trainable = total if self.mode != 'head' else self.net.policy.weight.numel() + self.net.policy.bias.numel()
        return dict(parameters=total, trainable=int(trainable), networks=1 + int(self.avg is not None),
                    forward=self.fwd, backward=self.bwd, optimizer_updates=self.updates)


# ---------------------------------------------------------------- sampled auxiliary statistics

def sampled_weights(deal, obs, act, sigma, played):
    """Per infoset, from the sampled episodes only:
      visit_weight[I] = visits / B
      avg_weight[I]   = (1/B) sum_visits pi_i^sigma(I) / (pi_i^q(I) pi_-i^q(h))  ->  E = pi_i^sigma(I) / 3
    (own reach of sigma along the realized own path; the opponent's played reach along the realized history)."""
    B = len(deal)
    vis, om = np.zeros((4, 3)), np.zeros((4, 3))
    seat = np.where(obs >= 0, OWNER[np.maximum(obs, 0)], -1)
    card = np.where(seat >= 0, deal[np.arange(B)[:, None], np.maximum(seat, 0)], 0)
    o, a = np.maximum(obs, 0), np.maximum(act, 0)
    s = np.where(obs >= 0, sigma[o, card, a], 1.)
    q = np.where(obs >= 0, played[o, card, a], 1.)
    for k in range(3):
        v = obs[:, k] >= 0
        num, den = np.ones(B), np.ones(B)
        for j in range(k):
            mine = seat[:, j] == seat[:, k]
            num *= np.where(mine, s[:, j], 1.)
            den *= q[:, j]
        np.add.at(vis, (o[v, k], card[v, k]), 1. / B)
        np.add.at(om, (o[v, k], card[v, k]), (num / den)[v] / B)
    return vis, om


def belief_counts(deal, obs):
    J = np.zeros((4, 3, 3))
    for k in range(3):
        v = obs[:, k] >= 0
        np.add.at(J, (obs[v, k], deal[v, 0], deal[v, 1]), 1.)
    return J


# ---------------------------------------------------------------- runner

def reach_weights(sigma):
    """Own-reach weights of the learner's own table (for reporting the realization-weighted KL)."""
    return own_reach(sigma)


def make_learner(cfg):
    if cfg['learner'] == 'tabular':
        return TabularOH(cfg['seed'])
    warm = None
    if cfg.get('warm'):
        warm = load_phase_e(cfg['warm'], cfg['seed'])
    return NNUEActor(cfg['seed'], warm=warm, heads=tuple(cfg.get('heads', ('policy',))), lr=cfg.get('lr', 1e-3),
                     steps=cfg.get('steps', 8), mode='head' if cfg['learner'] == 'head' else 'full',
                     average=cfg.get('average', 'net'), closure=cfg.get('closure'))


def load_phase_e(path, seed):
    """Playing-network weights of the certified KP3 Phase E checkpoint (nnue-capacity, 256-64). Only the network
    weights are read; the teacher state, optimizers and schedule in that file are discarded."""
    import zipfile
    import torch
    from pack_capacity_checkpoints import read
    for name, data in read(path):
        if name.endswith('/E/000064.pt.gz') and f'/{seed}/' in name:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as w:
                for k, v in data.items():
                    w.writestr(k, v)
            buf.seek(0)
            d = torch.load(buf, weights_only=False)
            if d['setup']['phase'] != 'E' or d['cfg']['game'] != 'kuhn':
                raise ValueError('not a KP3 Phase E checkpoint')
            return d['playing']
    raise FileNotFoundError(path)


class Observer:
    """Exact evaluation on a fixed clock; returns nothing to the learner."""

    def __init__(self, learner, cfg):
        self.learner, self.cfg = learner, cfg
        self.ref_acc = np.zeros((4, 3, 2))           # reference realization average of the acting sigma_t
        self.records = []
        self.seconds = 0.
        self.teacher_ranges = public_ranges(reference_equilibrium())

    def see(self, t, sigma, lam):
        self.ref_acc += lam * own_reach(sigma)[..., None] * sigma

    def record(self, t, games, extra):
        start = time.perf_counter()
        L = self.learner
        fwd0 = getattr(L, 'fwd', 0)
        ref = realization_average(self.ref_acc)
        row = dict(round=t, games=games, reference_average=half_nashconv(ref))
        if isinstance(L, TabularOH):
            row.update(current=half_nashconv(L.sigma()), deployed_average=half_nashconv(L.average()))
        else:
            for ctx in ('own', 'learned', 'teacher'):
                kw = dict(context='given', ranges=self.teacher_ranges) if ctx == 'teacher' else dict(context=ctx)
                row[f'current_{ctx}'] = half_nashconv(L.current(**kw))
                row[f'deployed_average_{ctx}'] = half_nashconv(L.average(**kw))
            row['current'] = row['current_own']
            row['deployed_average'] = row['deployed_average_own']
            row['average_vs_reference_tv'] = float(.5 * np.abs(L.average() - ref).sum(-1).max())
            L.fwd = fwd0                               # observer passes are not training work
        row.update(extra)
        self.records.append(row)
        self.seconds += time.perf_counter() - start
        return row


def run(cfg, root, resume=True):
    """One run. cfg keys: learner (tabular|head|full), seed, rounds, batch, eta, exploration, report, lam
    (uniform|linear), warm, heads, lr, steps, label."""
    import torch
    torch.set_num_threads(1)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    label = cfg['label']
    state_path = root / f'{label}.state.pt.gz'
    L = make_learner(cfg)
    obs_ = Observer(L, cfg)
    rng = np.random.default_rng(cfg['seed'] + 1_000_003)
    g_prev = np.zeros((4, 3, 2))
    base_tot, base_n = np.zeros((4, 3)), np.zeros((4, 3))
    t0, train_seconds, stats_log = 0, 0., []
    if resume and state_path.exists():
        with gzip.open(state_path, 'rb') as f:
            st = torch.load(f, weights_only=False)
        L.load(st['learner']); rng.bit_generator.state = st['rng']
        g_prev, base_tot, base_n = st['g_prev'], st['base_tot'], st['base_n']
        obs_.ref_acc, obs_.records, obs_.seconds = st['ref_acc'], st['records'], st['observer_seconds']
        t0, train_seconds, stats_log = st['round'], st['train_seconds'], st['stats']
    eps, eta, B = cfg['exploration'], cfg['eta'], cfg['batch']
    ckpt_dir = root / f'{label}.checkpoints'
    ckpt_dir.mkdir(exist_ok=True)
    for t in range(t0 + 1, cfg['rounds'] + 1):
        start = time.perf_counter()
        sigma = L.sigma()
        played = (1 - eps) * sigma + eps / 2
        deal, obs, act, pay = simulate(played, rng, B)
        if 'value' in cfg.get('heads', ()) and cfg.get('value_baseline', True):
            baseline = L.values()                     # learned from realized returns in earlier rounds
        else:
            baseline = np.divide(base_tot, base_n, out=np.zeros((4, 3)), where=base_n > 0)
        g, st = os_estimate(deal, obs, act, pay, sigma, played, baseline)
        g -= g.mean(-1, keepdims=True)
        delta = eta * (2 * g - g_prev)
        vis, om = sampled_weights(deal, obs, act, sigma, played)
        rt, rn = returns_by_infoset(deal, obs, pay)
        rd = dict(visit_weight=vis, avg_weight=om, realization_weight=reach_weights(sigma) / 3.,
                  value_target=(np.divide(rt, rn, out=np.zeros_like(rt), where=rn > 0), (rn > 0).astype(float)),
                  belief_target=belief_counts(deal, obs))
        pr = L.apply(delta, rd)
        lam = float(t) if cfg.get('lam', 'linear') == 'linear' else 1.
        if isinstance(L, TabularOH):
            L.accumulate(sigma, lam)
            ar = {}
        else:
            ar = L.accumulate(sigma, lam, rd)
        obs_.see(t, sigma, lam)
        g_prev = g
        base_tot, base_n = rt, rn
        train_seconds += time.perf_counter() - start
        if t == 1 or t % cfg['report'] == 0 or t == cfg['rounds']:
            row = obs_.record(t, t * B, dict(**st, **pr, **ar, train_seconds=train_seconds,
                                             visit_min=float(vis.min() * B), **L.counts()))
            if t % cfg['report'] == 0:
                save_deploy(L, ckpt_dir / f'{t:06d}')
            print(label, {k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ('round', 'current', 'deployed_average', 'reference_average',
                                   'deployed_average_learned', 'projection_max', 'ess_fraction')}, flush=True)
            if t % (8 * cfg['report']) == 0 or t == cfg['rounds']:
                st_ = dict(learner=L.state(), rng=rng.bit_generator.state, g_prev=g_prev, base_tot=base_tot,
                           base_n=base_n, ref_acc=obs_.ref_acc, records=obs_.records,
                           observer_seconds=obs_.seconds, round=t, train_seconds=train_seconds, stats=stats_log,
                           cfg=cfg)
                tmp = state_path.with_suffix('.tmp')
                with gzip.open(tmp, 'wb', compresslevel=3) as f:
                    torch.save(st_, f)
                tmp.replace(state_path)
    return summarize(cfg, obs_, root, train_seconds)


def save_deploy(L, path):
    """Deployment checkpoint: what is certified (the tabular tables, or the network state dicts)."""
    import torch
    if isinstance(L, TabularOH):
        np.savez_compressed(path.with_suffix('.npz'), current=L.sigma(), average=L.average())
    else:
        d = dict(current=L.net.state_dict())
        if L.avg is not None:
            d['average'] = L.avg.state_dict()
        torch.save(d, path.with_suffix('.pt'))


def gate(records, field, threshold=1e-3, window=32):
    """First scheduled checkpoint index (in games) from which `window` consecutive checkpoints are < threshold,
    and whether the final window passes."""
    vals = [r[field] for r in records if r['round'] > 1]
    games = [r['games'] for r in records if r['round'] > 1]
    first, run_ = None, 0
    for i, v in enumerate(vals):
        run_ = run_ + 1 if v < threshold else 0
        if run_ >= window and first is None:
            first = games[i - window + 1]
    tail = vals[-window:]
    return dict(final_window_max=max(tail), final_window_passed=len(tail) == window and max(tail) < threshold,
                first_sustained_games=first, endpoint=vals[-1])


def summarize(cfg, obs_, root, train_seconds):
    R = obs_.records
    fields = [f for f in R[-1] if f.startswith(('current', 'deployed_average', 'reference_average'))]
    out = dict(cfg=cfg, games=R[-1]['games'], train_seconds=train_seconds, observer_seconds=obs_.seconds,
               gates={f: gate(R, f) for f in fields}, final=R[-1], trace=R)
    (Path(root) / f"{cfg['label']}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


PHASE_E = 'results/nnue-capacity/checkpoints/kuhn-negamix-equal-256-64-{seed}-E-f000064.zip'
ARMS = {
    # K1: tabular optimistic Hedge on outcome-sampled counterfactual values
    'k1-tabular': dict(learner='tabular', eta=1.),
    # K2: frozen trunk, policy head (exact weighted least-squares projection of the intended step)
    'k2-head': dict(learner='head', eta=1.),
    # K3: whole network trained by Adam on the projection loss; network generates its own experience
    'k3-full': dict(learner='full', eta=1., lr=3e-3, steps=32),
    # K3 remedy (localized by diagnostics): Adam on all parameters, then exact policy-head closure of the residual
    'k3-closure': dict(learner='full', eta=1., lr=3e-3, steps=32, closure='head'),
    # K4: warm start from the certified Phase E network (same algorithm/budget as the cold k3 arm)
    'k4-warm': dict(learner='full', eta=1., lr=3e-3, steps=32, warm=PHASE_E),
    'k4-warm-closure': dict(learner='full', eta=1., lr=3e-3, steps=32, closure='head', warm=PHASE_E),
    # K5: heads added incrementally (cold start, k3-closure learner)
    'k5-pv': dict(learner='full', eta=1., lr=3e-3, steps=32, closure='head', heads=('policy', 'value')),
    'k5-pvb': dict(learner='full', eta=1., lr=3e-3, steps=32, closure='head', heads=('policy', 'value', 'belief')),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--arm', required=True, choices=tuple(ARMS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rounds', type=int, default=8192)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--exploration', type=float, default=.02)
    p.add_argument('--report', type=int, default=128)
    p.add_argument('--set', nargs='*', default=[], help='key=python-literal overrides')
    a = p.parse_args()
    cfg = dict(ARMS[a.arm], seed=a.seed, rounds=a.rounds, batch=a.batch, exploration=a.exploration,
               report=a.report, lam='linear', label=f'{a.arm}-{a.seed}', arm=a.arm)
    for kv in a.set:
        k, v = kv.split('=', 1)
        import ast
        cfg[k] = ast.literal_eval(v)
        cfg['label'] += f'-{k}' + ''.join(ch for ch in v if ch.isalnum() or ch == '.')
    if cfg.get('warm'):
        cfg['warm'] = str(Path(__file__).resolve().parents[1] / cfg['warm'].format(seed=a.seed))
    out = run(cfg, a.output)
    print(json.dumps({k: v for k, v in out['gates'].items()}, default=float))


if __name__ == '__main__':
    main()
