# SPDX-License-Identifier: BSL-1.0
"""Collapse instrumentation for alternating PDCFR+ (alpha 2.3, gamma 5) on Negamix game trees.

Re-implements cfr_optimizer.apply_seat (Kind 3) row by row, checks bitwise-close parity with the
repository's own `advance`, and records, per seat:
  Gamma_T = sum_{t,I} [beta_t om_t(I) - a_{t-1} om_{t-1}(I)]_+ |V_t(I)|^2,
      om_t(I) = w_t r_{t+1}(I) / s_{t+1}(I)  (0 before activation),
  attributed by cause: normalization (mass ratio alone exceeds the threshold), reach activation
  (reach ratio alone), combined (only the product).  Also:  sum_t w_t J_t (checked >= -Gamma),
  the ordinary regret certificate (R_x+R_y)/W, and NashConv of (X+, Ybar) and of the code's average.
Run from the repository's training/ directory (imports the repository's tree code).
"""
import sys, time
import numpy as np
import types, unittest.mock as _m
for _name in ("torch","torch.nn","torch.nn.functional","torch.optim"):
    sys.modules.setdefault(_name, _m.MagicMock())   # tree code only; no neural parts are used
from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import forward, evaluate, realization, best_responses, policy
from four_quadrant_cfr import materialized

ALPHA, GAMMA = 2.3, 5
def disc(prev): return 0. if prev <= 0 else prev**ALPHA / (prev**ALPHA + 1.)

def own_reach(p, tree, seats, reps):
    reach = forward(p, tree)
    return np.array([reach[reps[i], seats[i]] for i in range(len(seats))])

def seq_regret(L, counts, seats, parent, seat):
    """max over realization plans z of <z, L> (recursive over the own sequence tree)."""
    m = np.zeros(len(counts)); best = 0.
    add = np.zeros_like(L)
    for i in range(len(counts) - 1, -1, -1):
        if seats[i] != seat: continue
        v = np.max(L[i, :counts[i]] + add[i, :counts[i]])
        j, a = parent[i]
        if j < 0: best += v
        else: add[j, a] += v
    return best

def run(name, T, check_parity=True, guard=None):
    """guard=(c, kappa): predict at row I only if candidate mass >= c*Ghat_I*t**kappa, else play d_t R_t."""
    game = materialized(name); tree = game.data
    counts, seats = game.counts, game.seats
    reps, parent, width = tree[6], tree[7], tree[-1]
    n = len(counts)
    mask = np.arange(width)[None, :] < counts[:, None]
    p = policy(np.zeros((n, width)), counts)
    R = np.zeros((n, width)); Z = np.zeros((n, width))
    om_prev = np.zeros(n); a_prev = np.zeros(n)
    Lw = np.zeros((n, width))                     # sum_t w_t g_t
    avg_plus = np.zeros((n, width)); avg_code = np.zeros((n, width))
    W = 0.; sumJ = np.zeros(2)
    G = {s: dict(total=0., norm=0., reach=0., comb=0., events=0, late_events=0) for s in (0, 1)}
    ref = state_from(p.copy(), regret_mass=0.) if check_parity else None
    sched = SCHEDULES['pdcfr+']
    parity = 0.
    Ghat = np.zeros(n); fb_steps = 0; fb_weight = 0.; all_weight = 0.
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w
        dprev, dcur = disc(t - 1), disc(t)
        a_t = (1 + dcur) / 2; beta_t = dcur**2 / (2 * (1 + dcur))
        for seat in (0, 1):
            reach = forward(p, tree)
            q, _ = evaluate(p, reach, tree, seat)
            weighted = realization(p, reach, tree)
            r_old = np.array([reach[reps[i], seats[i]] for i in range(n)])
            rows = seats == seat
            avg_code[rows] += w * weighted[rows]
            g = np.where(mask, q - (p * q).sum(1, keepdims=True), 0.)
            b = dprev * R
            Rn = np.maximum(0., b + g) * mask
            Zn = np.maximum(0., dcur * Rn + g) * mask
            a_row = np.full(n, a_t); beta_row = np.full(n, beta_t)
            if guard is not None:
                Ghat = np.maximum(Ghat, np.where(rows, np.maximum(0., -g).sum(1), 0.))
                thresh = guard[0] * Ghat * t ** guard[1]
                fb = rows & (Zn.sum(1) < thresh)
                Zn[fb] = dcur * Rn[fb]
                a_row[fb] = 1e100; beta_row[fb] = dcur / 4
                fb_steps += int(fb.sum()); fb_weight += float((r_old * fb).sum()); all_weight += float((r_old * rows).sum())
            s_new = Zn.sum(1); s_old = Z.sum(1)
            V = Z - b
            e = (g * Zn).sum(1)
            pn = np.where(s_new[:, None] > 0, Zn / np.where(s_new > 0, s_new, 1)[:, None], mask / counts[:, None])
            p_next = p.copy(); p_next[rows] = pn[rows]
            r_new = own_reach(p_next, tree, seats, reps)
            j = np.where(s_new > 0, e / np.where(s_new > 0, s_new, 1), (pn * g).sum(1))
            sumJ[seat] += w * (r_new[rows] * j[rows]).sum()
            om = np.where(s_new > 0, w * r_new / np.where(s_new > 0, s_new, 1), 0.)
            cost = np.maximum(0., beta_row * om - a_prev * om_prev) * (V * V).sum(1)
            # attribution by factors: mass s_t/s_{t+1}, reach r_{t+1}/r_t, weight w_t/w_{t-1}
            thr = np.where(beta_row > 0, a_prev / np.where(beta_row > 0, beta_row, 1), np.inf)
            wf = (t / (t - 1)) ** GAMMA if t > 1 else np.inf
            with np.errstate(divide='ignore', invalid='ignore'):
                mf = np.where(s_new > 0, s_old / s_new, np.inf)
                rf = np.where(r_old > 0, r_new / r_old, np.inf)
            for i in np.where(rows & (cost > 0))[0]:
                G[seat]['total'] += cost[i]; G[seat]['events'] += 1
                if t > 10: G[seat]['late_events'] += 1
                if mf[i] * wf > thr[i]: G[seat]['norm'] += cost[i]
                elif rf[i] * wf > thr[i]: G[seat]['reach'] += cost[i]
                else: G[seat]['comb'] += cost[i]
            om_prev = np.where(rows, om, om_prev); a_prev = np.where(rows, a_row, a_prev)
            Lw[rows] += w * g[rows]
            R[rows], Z[rows] = Rn[rows], Zn[rows]
            p = p_next
            if seat == 0:
                reach_p = forward(p, tree)
                avg_plus[rows] += w * realization(p, reach_p, tree)[rows]
        avg_plus[seats == 1] = avg_code[seats == 1]
        if check_parity and guard is None:
            advance(ref, tree, sched, t - 1, t)
            parity = max(parity, np.abs(ref[0] - p).max())
    nc = lambda avg: float(best_responses(policy(avg, counts), tree).sum())
    cert = (seq_regret(Lw, counts, seats, parent, 0) + seq_regret(Lw, counts, seats, parent, 1)) / W
    return dict(game=name, T=T, rows=n, parity=parity, NC_plus=nc(avg_plus), NC_code=nc(avg_code),
                regret_cert=cert, avgJ=(sumJ / W).tolist(),
                Gamma_over_W={s: G[s]['total'] / W for s in (0, 1)},
                split={s: {k: G[s][k] / W for k in ('norm', 'reach', 'comb')} for s in (0, 1)},
                events={s: (G[s]['events'], G[s]['late_events']) for s in (0, 1)},
                bound_ok=[bool(sumJ[s] >= -G[s]['total'] - 1e-9 * W) for s in (0, 1)],
                identity=float(nc(avg_plus) - (cert - sumJ[0] / W)),
                fallback_steps=fb_steps, fallback_reach_fraction=(fb_weight / all_weight if all_weight else 0.))

if __name__ == '__main__':
    name, T = sys.argv[1], int(sys.argv[2])
    guard = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else None
    t0 = time.time(); out = run(name, T, check_parity=len(sys.argv) == 3, guard=guard)
    out['seconds'] = round(time.time() - t0, 1)
    for k, v in out.items(): print(f'{k}: {v}')
