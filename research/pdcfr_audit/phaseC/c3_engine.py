# SPDX-License-Identifier: BSL-1.0
"""C3 research-harness optimizers on Negamix trees (no production code is touched).

Variants (alternating, seat 0 then seat 1, realization-weighted averaging as in cfr_optimizer):
  cfr+   : CFR+ (no discount, gamma 1, policy from regrets)          [repo schedule 'cfr+']
  dcfr+  : DCFR+ (alpha 1.5, gamma 4, policy from regrets)            [repo schedule 'dcfr+']
  pdcfr+ : PDCFR+ (alpha 2.3, gamma 5, raw prediction)                [repo schedule 'pdcfr+']
  H      : PDCFR+ schedule, half prediction [dR + d g/2]_+ at BOTH seats (algorithm, not a safeguard)
  M      : PDCFR+, monotone prediction at every seat-0 row; seat 1 raw
  B      : PDCFR+, seat-0 global budget: raw, else H, else M, keeping sum w J >= 0; seat 1 raw
  DB     : PDCFR+, seat-0 debt-financed budget  sum w J + m^x_t + m^y_{t-1} >= 0; seat 1 raw
Work accounting: one unit = one full tree pass (forward reach, or an evaluate). Baseline per
half-round: forward + evaluate + forward (realization) = 3. B/DB add one forward per candidate
tried (for r_{t+1}); DB adds the bottom-up debt minimisation (counted as 1 pass).
DB stores the debt normalised by w_t (Dn = D/w_t) to avoid catastrophic cancellation.
"""
import sys, unittest.mock as _m
for _name in ("torch", "torch.nn", "torch.nn.functional", "torch.optim"):
    sys.modules.setdefault(_name, _m.MagicMock())
import numpy as np
from generic_neural_tree import forward, evaluate, realization, best_responses, policy
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from safeguards import mono_lambda

SCHED = {'cfr+': (None, 1, False), 'dcfr+': (1.5, 4, False), 'pdcfr+': (2.3, 5, True),
         'H': (2.3, 5, True), 'M': (2.3, 5, True), 'B': (2.3, 5, True), 'DB': (2.3, 5, True)}

def disc(prev, alpha):
    if alpha is None: return 1.
    return 0. if prev <= 0 else prev**alpha / (prev**alpha + 1.)

def min_plan(Dm, counts, seats, parent, seat):
    add = np.zeros_like(Dm); tot = 0.
    for i in range(len(counts) - 1, -1, -1):
        if seats[i] != seat: continue
        v = np.min(Dm[i, :counts[i]] + add[i, :counts[i]])
        j, a = parent[i]
        if j < 0: tot += v
        else: add[j, a] += v
    return tot

class Optimizer:
    def __init__(self, game, variant):
        self.game, self.v = game, variant
        tree = game.data; self.tree = tree
        self.counts, self.seats = game.counts, game.seats
        self.reps, self.parent, self.width = tree[6], tree[7], tree[-1]
        n = len(self.counts); self.n = n
        self.mask = np.arange(self.width)[None, :] < self.counts[:, None]
        self.p = policy(np.zeros((n, self.width)), self.counts)
        self.R = np.zeros((n, self.width)); self.avg = np.zeros((n, self.width))
        self.alpha, self.gamma, self.pred = SCHED[variant]
        self.t = 0; self.work = 0
        self.acct = 0.                                   # sum w J (seat 0), normalised by W_t
        self.Dn = np.zeros((n, self.width)); self.m = np.zeros(2)   # DB: debt / w_t and minima / w_t
        self.stats = dict(raw=0, half=0, mono=0, mono_rows=0, corr_dp=0., halfrounds=0)

    def own(self, p):
        reach = forward(p, self.tree); self.work += 1
        return np.array([reach[self.reps[i], self.seats[i]] for i in range(self.n)])

    def rows_policy(self, rule, Rn, g, d, rows):
        pc = self.p.copy(); nm = 0; dp = 0.
        for i in np.where(rows)[0]:
            k = self.counts[i]; b = d * Rn[i, :k]; gi = g[i, :k]
            if rule == 'raw': z = np.maximum(0., b + gi)
            elif rule == 'half': z = np.maximum(0., b + 0.5 * d * gi)
            elif rule == 'mono':
                lam = mono_lambda(b, gi); z = np.maximum(0., b + lam * gi)
                if lam > 1.:
                    nm += 1; zr = np.maximum(0., b + gi)
                    dp = max(dp, np.abs(z / max(z.sum(), 1e-300) - zr / max(zr.sum(), 1e-300)).sum())
            elif rule == 'regret': z = Rn[i, :k]
            s = z.sum()
            pc[i, :k] = z / s if s > 0 else (self.p[i, :k] if rule == 'mono' else 1. / k)
        return pc, nm, dp

    def step(self):
        self.t += 1; t = self.t; a = self.alpha; G = self.gamma
        fade = ((t - 1.) / t) ** G
        dprev, dcur = disc(t - 1, a), disc(t, a)
        w_ratio = ((t - 1.) / t) ** G          # w_{t-1}/w_t
        for seat in (0, 1):
            reach = forward(self.p, self.tree)
            q, _ = evaluate(self.p, reach, self.tree, seat)
            wtd = realization(self.p, reach, self.tree); self.work += 3
            rows = self.seats == seat
            self.avg[rows] = fade * self.avg[rows] + wtd[rows]
            g = np.where(self.mask, q - (self.p * q).sum(1, keepdims=True), 0.)
            b = dprev * self.R
            Rn = np.maximum(0., b + g) * self.mask
            if self.v == 'DB':
                k = np.maximum(0., -b - g) * self.mask
                # Dn_t = D_t / w_t = w_ratio*Dn_{t-1} + k_t + (d_{t-1} - w_ratio) R_{t-1}
                self.Dn[rows] = w_ratio * self.Dn[rows] + k[rows] + (dprev - w_ratio) * self.R[rows]
                m_old = self.m[seat]
                self.m[seat] = min_plan(self.Dn, self.counts, self.seats, self.parent, seat); self.work += 1
            if not self.pred: rules = ['regret']
            elif self.v in ('pdcfr+',) or (seat == 1 and self.v != 'H'): rules = ['raw']
            elif self.v == 'H': rules = ['half']
            elif self.v == 'M': rules = ['mono']
            else: rules = ['raw', 'half', 'mono']
            for rule in rules:
                pc, nm, dp = self.rows_policy(rule, Rn, g, dcur, rows)
                if self.v in ('B', 'DB') and seat == 0:
                    rn = self.own(pc)
                    J = float((rn[rows] * (pc * g).sum(1)[rows]).sum())
                    # normalised accounts: acct_t = sum_{tau<=t} w_tau J_tau / w_t
                    new = w_ratio * self.acct + J
                    test = new + (self.m[0] + w_ratio * self.m[1] if self.v == 'DB' else 0.)
                    if test >= -1e-12 * (1 + abs(new)) or rule == 'mono':
                        self.acct = new; break
                else:
                    break
            if seat == 0 and self.pred:
                self.stats[rule] += 1; self.stats['mono_rows'] += nm
                self.stats['corr_dp'] = max(self.stats['corr_dp'], dp); self.stats['halfrounds'] += 1
            if self.v == 'DB' and seat == 1:
                pass
            self.p = pc; self.R[rows] = Rn[rows]
            if self.v == 'DB' and seat == 0:
                # m^y_{t-1} normalised by w_t is w_ratio * m[1]; after seat 1 updates m[1] is m^y_t / w_t
                pass

    def nashconv(self):
        return float(best_responses(policy(self.avg, self.counts), self.tree).sum())

    def memory_extra(self):
        cell = self.R.nbytes
        return {'cfr+': 0, 'dcfr+': 0, 'pdcfr+': 0, 'H': 0, 'M': 0, 'B': cell, 'DB': 2 * cell}[self.v]
