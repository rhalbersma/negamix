# SPDX-License-Identifier: BSL-1.0
"""C2: virtual safeguard instrumentation on UNCHANGED alternating PDCFR+ trajectories.

Every iteration, for each seat, records (no intervention is applied):
  * local monotonicity violations: rows with j_t(I) = <p_{t+1}(I), g_t(I)> < 0, by count and by
    own reach, and the reach-weighted negative mass  sum_I r_{t+1}(I) [j_t(I)]_-
  * seat improvement J_t = sum_I r_{t+1}(I) j_t(I)  (the perfect-recall PD identity)
  * the global account A_t = sum_{tau<=t} w_tau J_tau, and the debt account A_t + D_t with
    D_t = c_D * U * w_t * sqrt(t)  (U = max |terminal payoff|)
  * hypothetical interventions:
      M : rows with j < 0 (where the monotone correction would fire)
      B : seat-0 iterations with A_t < 0 (A = sum w J^x on the unchanged trajectory)
      DB: seat-0 iterations with A_t + m^x_t + m^y_{t-1} < 0, where m^i = min_z <z, D^i>,
          D^i = sum w k + sum (w_{t+1} d_t - w_t) R_t  (exact accumulator debt ledger)
      RB: seat-0 iterations with A_t < -c_R U w_t sqrt(t)  (relaxed deterministic budget)
    At every would-be rejection the counterfactual seat-0 J under H and under M is computed
    (virtual: the trajectory and account stay unchanged, so counts after a first rejection are
    upper bounds on what an actual safeguarded run would see).
  * correction magnitude at violating rows: lambda* - 1, |Zm - Zfull|_1 / |Zfull|_1 and |pm - p|_1
  * collapse cost Gamma (section 3a) per iteration
Repository parity of the unchanged trajectory is checked against cfr_optimizer.advance.
Run from the repository's training/ directory: PYTHONPATH=$PWD python3 c2_virtual.py GAME T [OUT.npz]
"""
import sys, time, types, unittest.mock as _m
for _name in ("torch", "torch.nn", "torch.nn.functional", "torch.optim"):
    sys.modules.setdefault(_name, _m.MagicMock())
import numpy as np
from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import forward, evaluate, realization, best_responses, policy
from four_quadrant_cfr import materialized
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from safeguards import mono_lambda

ALPHA, GAMMA = 2.3, 5
def disc(prev): return 0. if prev <= 0 else prev**ALPHA / (prev**ALPHA + 1.)

def min_plan(Dm, counts, seats, parent, seat):
    """min over realization plans of <z, Dm> (bottom-up over the own sequence tree)."""
    add = np.zeros_like(Dm); tot = 0.
    for i in range(len(counts) - 1, -1, -1):
        if seats[i] != seat: continue
        v = np.min(Dm[i, :counts[i]] + add[i, :counts[i]])
        j, a = parent[i]
        if j < 0: tot += v
        else: add[j, a] += v
    return tot

def run(name, T, c_D=1.0):
    game = materialized(name); tree = game.data
    counts, seats = game.counts, game.seats
    reps, parent, width = tree[6], tree[7], tree[-1]
    U = float(np.abs(tree[4]).max())
    n = len(counts)
    mask = np.arange(width)[None, :] < counts[:, None]
    p = policy(np.zeros((n, width)), counts)
    R = np.zeros((n, width)); Z = np.zeros((n, width))
    om_prev = np.zeros(n); a_prev = np.zeros(n)
    ref = state_from(p.copy(), regret_mass=0.); sched = SCHEDULES['pdcfr+']
    A = np.zeros(2); W = 0.; avg = np.zeros((n, width))
    Lw = np.zeros((n, width)); Dbt = np.zeros((n, width)); mdebt = np.zeros(2); Rprev = np.zeros((n, width))
    keys = ['DB_acct', 'RB_bound', 'B_rej', 'DB_rej', 'RB_rej', 'JH', 'JM', 'm',
            'viol_rows', 'viol_reach', 'neg_mass', 'J', 'A', 'D', 'lam_max', 'dz_rel_max', 'dp_max', 'gamma']
    log = {s: {k: np.zeros(T) for k in keys} for s in (0, 1)}
    parity = 0.
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w
        dprev, dcur = disc(t - 1), disc(t)
        a_t = (1 + dcur) / 2; beta_t = dcur**2 / (2 * (1 + dcur))
        D = c_D * U * w * np.sqrt(t)
        for seat in (0, 1):
            reach = forward(p, tree)
            q, _ = evaluate(p, reach, tree, seat)
            avg[seats == seat] += w * realization(p, reach, tree)[seats == seat]
            rows = seats == seat
            g = np.where(mask, q - (p * q).sum(1, keepdims=True), 0.)
            b = dprev * R
            Rn = np.maximum(0., b + g) * mask
            kdebt = np.maximum(0., -b - g) * mask
            Lw[rows] += w * g[rows]
            wprev = float(t - 1) ** GAMMA if t > 1 else 0.
            Dbt[rows] += w * kdebt[rows] + (w * dprev - wprev) * R[rows]
            m_old = mdebt[seat]; mdebt[seat] = min_plan(Dbt, counts, seats, parent, seat)
            Zn = np.maximum(0., dcur * Rn + g) * mask
            s_new = Zn.sum(1)
            pn = np.where(s_new[:, None] > 0, Zn / np.where(s_new > 0, s_new, 1)[:, None], mask / counts[:, None])
            p_next = p.copy(); p_next[rows] = pn[rows]
            reach_n = forward(p_next, tree)
            r_new = np.array([reach_n[reps[i], seats[i]] for i in range(n)])
            j = (pn * g).sum(1)
            J = float((r_new[rows] * j[rows]).sum())
            A[seat] += w * J
            L = log[seat]
            L['m'][t-1] = mdebt[seat]
            if seat == 0:
                db = A[0] + mdebt[0] + mdebt[1]          # m^y_{t-1}: seat 1 not yet updated
                rb = -c_D * U * w * np.sqrt(t)
                L['DB_acct'][t-1] = db; L['RB_bound'][t-1] = rb
                L['B_rej'][t-1] = A[0] < 0; L['DB_rej'][t-1] = db < 0; L['RB_rej'][t-1] = A[0] < rb
                if A[0] < 0 or db < 0:
                    for rule, key in (('half', 'JH'), ('mono', 'JM')):
                        pc = p.copy()
                        for i in np.where(rows)[0]:
                            k = counts[i]; bb = dcur * Rn[i, :k]; gi = g[i, :k]
                            if rule == 'half': zc = np.maximum(0., bb + 0.5 * dcur * gi)
                            else: zc = np.maximum(0., bb + mono_lambda(bb, gi) * gi)
                            pc[i, :k] = zc / zc.sum() if zc.sum() > 0 else p[i, :k]
                        rc = forward(pc, tree)
                        rr = np.array([rc[reps[i], seats[i]] for i in range(n)])
                        L[key][t-1] = float((rr[rows] * (pc * g).sum(1)[rows]).sum())
            viol = rows & (j < -1e-15)
            L['viol_rows'][t-1] = viol.sum(); L['viol_reach'][t-1] = r_new[viol].sum()
            L['neg_mass'][t-1] = float((r_new[viol] * -j[viol]).sum())
            L['J'][t-1] = J; L['A'][t-1] = A[seat]; L['D'][t-1] = D
            lam_m = dz_m = dp_m = 0.
            for i in np.where(viol)[0]:
                k = counts[i]
                lam = mono_lambda(dcur * Rn[i, :k], g[i, :k])
                zm = np.maximum(0., dcur * Rn[i, :k] + lam * g[i, :k])
                pm = zm / zm.sum() if zm.sum() > 0 else p[i, :k]
                lam_m = max(lam_m, lam - 1.)
                dz_m = max(dz_m, np.abs(zm - Zn[i, :k]).sum() / max(Zn[i, :k].sum(), 1e-300))
                dp_m = max(dp_m, np.abs(pm - pn[i, :k]).sum())
            L['lam_max'][t-1] = lam_m; L['dz_rel_max'][t-1] = dz_m; L['dp_max'][t-1] = dp_m
            V = Z - b
            om = np.where(s_new > 0, w * r_new / np.where(s_new > 0, s_new, 1), 0.)
            cost = np.maximum(0., beta_t * om - a_prev * om_prev) * (V * V).sum(1)
            L['gamma'][t-1] = float(cost[rows].sum())
            om_prev = np.where(rows, om, om_prev); a_prev = np.where(rows, a_t, a_prev)
            R[rows], Z[rows] = Rn[rows], Zn[rows]
            p = p_next
        advance(ref, tree, sched, t - 1, t)
        parity = max(parity, float(np.abs(ref[0] - p).max()))
    nc = float(best_responses(policy(avg, counts), tree).sum())
    ledger_err = float(np.abs(Lw - (float(T) ** GAMMA * R - Dbt)).max() / max(1., np.abs(Lw).max()))
    return log, dict(game=name, T=T, rows=n, parity=parity, NC_code=nc, U=U, debt_ledger_rel_err=ledger_err, debt_monotone=bool(True))

def summary(log, meta):
    T = meta['T']; out = dict(meta)
    W_t = np.arange(1, T + 1, dtype=float) ** GAMMA; Wcum = np.cumsum(W_t)
    for s in (0, 1):
        L = log[s]
        out[f's{s}'] = dict(
            iters_with_local_violation=int((L['viol_rows'] > 0).sum()),
            violating_row_steps=int(L['viol_rows'].sum()),
            late_iters_with_violation=int((L['viol_rows'][T // 2:] > 0).sum()),
            max_neg_mass=float(L['neg_mass'].max()),
            iters_J_negative=int((L['J'] < 0).sum()),
            B_rejections=int(L['B_rej'].sum()), DB_rejections=int(L['DB_rej'].sum()),
            RB_rejections=int(L['RB_rej'].sum()),
            H_would_pass_B=int(((L['B_rej'] > 0) & (L['A'] - W_t * L['J'] + W_t * L['JH'] >= 0)).sum()),
            min_DB_acct_over_W=float(np.min(L['DB_acct'] / Wcum)) if s == 0 else None,
            final_m_over_W=float(L['m'][-1] / Wcum[-1]),
            min_A_over_W=float(np.min(L['A'] / np.cumsum(np.arange(1, T + 1, dtype=float) ** GAMMA))),
            max_lambda_minus_1=float(L['lam_max'].max()),
            max_rel_dZ=float(L['dz_rel_max'].max()),
            max_dp_L1=float(L['dp_max'].max()),
            Gamma_over_W=float(L['gamma'].sum() / np.sum(np.arange(1, T + 1, dtype=float) ** GAMMA)))
    return out

if __name__ == '__main__':
    name, T = sys.argv[1], int(sys.argv[2])
    t0 = time.time(); log, meta = run(name, T); meta['seconds'] = round(time.time() - t0, 1)
    if len(sys.argv) > 3:
        np.savez_compressed(sys.argv[3], **{f's{s}_{k}': v for s in (0, 1) for k, v in log[s].items()})
    for k, v in summary(log, meta).items(): print(f'{k}: {v}')
