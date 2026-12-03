# SPDX-License-Identifier: BSL-1.0
"""C4 audit harness: guarded alternating PDCFR+ under approximate counterfactual feedback.

Counterfactual values are perturbed:  Qhat(I,a) = Q(I,a) + delta(I,a), delta in a known box
  |delta(I,a)| <= u(I,a) = eps * rho(I) * s(I,a),
where rho(I) = sum_{h in I} chance(h) pi_opp(h) is the counterfactual reach mass of the row
(reach-weighted) and s(I,a) in [0.2, 1] is a fixed action-dependent scale. Centred approximate
feedback ghat = Qhat - <p_t, Qhat> = g + e,  e = delta - <p_t, delta>.

Error models: none | iid (uniform in the box) | biased (systematic, in [0, u]) |
              adversarial (delta = u * sign(g): amplifies the true feedback).
Seat-0 guards (seat 1 plays raw, or H for BH):
  B   : raw, half, mono, accepted on the ESTIMATED account  sum w Jhat >= 0  (unconservative)
  BH  : half, raw, mono, same test; seat 1 plays H
  CB  : conservative B: candidates raw, half, mono tested on  sum w (Jhat - beta) >= 0, with
        beta = sum_I r_{t+1}(I) max_{delta in box} <p_{t+1}(I) - p_t(I), delta(I)>;
        guaranteed fallback = row-selective freeze (rows with jhat(I) < beta(I) keep p_t)
  M   : monotone at every seat-0 row (w.r.t. ghat)
Checks (every iteration): Jhat - J = <x_{t+1} - x_t, e_t> = sum_I r_{t+1}<p_{t+1}-p_t, delta>;
J >= Jhat - beta; W NC(X+,Ybar) = Rtrue_x + Rtrue_y - sum w J (exact);
Rtrue_i <= Rhat_i + eps_reg_i; predictive-error invariant with freezes: E_{t+1} <= d (E_t + |ghat_t|).
Run from training/:  PYTHONPATH=$PWD python3 c4_verify.py GAME T GUARD MODEL EPS
"""
import sys, json, unittest.mock as _m
for _n in ("torch", "torch.nn", "torch.nn.functional", "torch.optim"):
    sys.modules.setdefault(_n, _m.MagicMock())
import numpy as np
from generic_neural_tree import forward, evaluate, realization, best_responses, policy
from four_quadrant_cfr import materialized
sys.path.insert(0, __file__.rsplit('/', 3)[0] + '/pdcfr_audit/phaseC')
from safeguards import mono_lambda

ALPHA, GAMMA = 2.3, 5
def disc(p): return 0. if p <= 0 else p**ALPHA / (p**ALPHA + 1.)

def plan_max(L, counts, seats, parent, seat):
    """max over realization plans z of <z, L> (bottom-up)."""
    add = np.zeros_like(L); tot = 0.
    for i in range(len(counts) - 1, -1, -1):
        if seats[i] != seat: continue
        v = np.max(L[i, :counts[i]] + add[i, :counts[i]])
        j, a = parent[i]
        if j < 0: tot += v
        else: add[j, a] += v
    return tot

def row_rule(rule, R, g, d, k, p_old):
    b = d * R[:k]; gi = g[:k]
    if rule == 'raw': z = np.maximum(0., b + gi)
    elif rule == 'half': z = np.maximum(0., b + 0.5 * d * gi)
    elif rule == 'mono': z = np.maximum(0., b + mono_lambda(b, gi) * gi)
    s = z.sum()
    return (z / s if s > 0 else p_old[:k]), (z if s > 0 else np.zeros(k))

def run(name, T, guard, model, eps, seed=0):
    game = materialized(name); tree = game.data
    counts, seats = game.counts, game.seats
    owners, info, chance = tree[1], tree[2], tree[3]
    reps, parent, width = tree[6], tree[7], tree[-1]
    n = len(counts); mask = np.arange(width)[None, :] < counts[:, None]
    rng = np.random.default_rng(seed)
    scale = np.where(mask, rng.uniform(.2, 1., (n, width)), 0.)
    p = policy(np.zeros((n, width)), counts)
    R = np.zeros((n, width)); Zp = np.zeros((n, width))          # proof vectors
    Lg = {0: np.zeros((n, width)), 1: np.zeros((n, width))}      # sum w g   (true)
    Lh = {0: np.zeros((n, width)), 1: np.zeros((n, width))}      # sum w ghat
    W = 0.; avg_plus = np.zeros((n, width)); avg_y = np.zeros((n, width))
    acc_hat = acc_true = acc_cons = 0.
    S = dict(id_err=0., beta_viol=0., Einv_viol=0., freeze_rows=0, freeze_steps=0, max_freeze_run=0,
             M_true_neg=0, M_tested=0, true_acct_min=0., rule={}, unif_err=0., plan_err=0., Ghat=0.)
    run_len = np.zeros(n, dtype=int)
    def rho_of(seat, reach):
        r = np.zeros(n)
        for h in range(len(owners)):
            if owners[h] == seat: r[info[h]] += chance[h] * reach[h, 1 - seat]
        return r
    for t in range(1, T + 1):
        w = float(t) ** GAMMA; W += w; dp, dc = disc(t - 1), disc(t)
        for seat in (0, 1):
            rows = seats == seat
            reach = forward(p, tree)
            q, _ = evaluate(p, reach, tree, seat)
            r_old = np.array([reach[reps[i], seats[i]] for i in range(n)])
            if seat == 1: avg_y[rows] += w * realization(p, reach, tree)[rows]
            g = np.where(mask, q - (p * q).sum(1, keepdims=True), 0.)
            u = eps * rho_of(seat, reach)[:, None] * scale
            if model == 'none': delta = np.zeros_like(q)
            elif model == 'iid': delta = u * rng.uniform(-1, 1, q.shape)
            elif model == 'biased': delta = u * rng.uniform(0, 1, q.shape)
            elif model == 'adversarial': delta = u * np.sign(g)
            elif model == 'reverse': delta = -u * np.sign(g)          # flips small true feedback
            elif model == 'targeted':
                # two-pass budget adversary: raise the estimated value of every action the raw
                # candidate would move toward, so Jhat - J = sum r <dp, delta> is maximal
                d0 = np.zeros_like(q)
                for i in np.where(rows)[0]:
                    k = counts[i]; c0, _ = row_rule('raw', np.maximum(0., dp * R[i] + g[i]), g[i], dc, k, p[i])
                    d0[i, :k] = np.sign(c0 - p[i, :k])
                delta = u * np.where(d0 == 0, -1., d0)
            delta = np.where(mask, delta, 0.)
            gh = np.where(mask, (q + delta) - (p * (q + delta)).sum(1, keepdims=True), 0.)
            e = gh - g
            S['Ghat'] = max(S['Ghat'], float(np.sqrt((gh[rows] ** 2).sum(1)).max()))
            S['unif_err'] += w * float(np.abs(e[rows]).max(1).sum())
            S['plan_err'] += w * plan_max(np.repeat(np.abs(e).max(1, keepdims=True), width, 1) * mask, counts, seats, parent, seat)
            b = dp * R
            Rn = np.maximum(0., b + gh) * mask
            Lg[seat] += w * g; Lh[seat] += w * gh
            E_old = np.sqrt(((Zp - b) ** 2).sum(1))
            if seat == 1:
                rule = 'half' if guard == 'BH' else 'raw'
                pn = p.copy(); Zn = Zp.copy()
                for i in np.where(rows)[0]:
                    k = counts[i]; pn[i, :k], Zn[i, :k] = row_rule(rule, Rn[i], gh[i], dc, k, p[i])
            else:
                order = {'B': ['raw', 'half', 'mono'], 'BH': ['half', 'raw', 'mono'],
                         'CB': ['raw', 'half', 'mono', 'freeze'], 'M': ['mono']}[guard]
                for rule in order:
                    pn = p.copy(); Zn = Zp.copy(); frozen = np.zeros(n, bool)
                    if rule != 'freeze':
                        for i in np.where(rows)[0]:
                            k = counts[i]; pn[i, :k], Zn[i, :k] = row_rule(rule, Rn[i], gh[i], dc, k, p[i])
                    else:   # row-selective freeze: keep rows whose own jhat < beta under 'raw'
                        for i in np.where(rows)[0]:
                            k = counts[i]; cand, zc = row_rule('raw', Rn[i], gh[i], dc, k, p[i])
                            dpv = cand - p[i, :k]
                            beta_i = (np.maximum(dpv, 0) * u[i, :k]).sum() + (np.maximum(-dpv, 0) * u[i, :k]).sum()
                            if cand @ gh[i, :k] >= beta_i: pn[i, :k], Zn[i, :k] = cand, zc
                            else: frozen[i] = True; Zn[i, :k] = dc * Zp[i, :k]
                    rn = forward(pn, tree)
                    r_new = np.array([rn[reps[i], seats[i]] for i in range(n)])
                    jh = (pn * gh).sum(1); jt = (pn * g).sum(1)
                    Jh = float((r_new[rows] * jh[rows]).sum()); Jt = float((r_new[rows] * jt[rows]).sum())
                    dpm = pn - p
                    beta = float((r_new[rows] * ((np.maximum(dpm, 0) + np.maximum(-dpm, 0)) * u).sum(1)[rows]).sum())
                    if rule == 'mono': S['M_tested'] += 1; S['M_true_neg'] += Jt < -1e-15
                    if guard == 'M': break
                    if guard == 'CB':
                        if acc_cons + w * (Jh - beta) >= 0 or rule == 'freeze': break
                    else:
                        if acc_hat + w * Jh >= 0 or rule == 'mono': break
                S['rule'][rule] = S['rule'].get(rule, 0) + 1
                # identity:  Jhat - J = sum_I r_{t+1} <p_{t+1} - p_t, delta>
                ident = float((r_new[rows] * (dpm * delta).sum(1)[rows]).sum())
                S['id_err'] = max(S['id_err'], abs((Jh - Jt) - ident))
                S['beta_viol'] = max(S['beta_viol'], (Jh - Jt) - beta)
                acc_hat += w * Jh; acc_true += w * Jt; acc_cons += w * (Jh - beta)
                S['true_acct_min'] = min(S['true_acct_min'], acc_true / W)
                if guard == 'CB':
                    S['freeze_rows'] += int(frozen.sum()); S['freeze_steps'] += int(frozen.any())
                    run_len = np.where(frozen, run_len + 1, 0); S['max_freeze_run'] = max(S['max_freeze_run'], int(run_len.max()))
            E_new = np.sqrt(((Zn - dc * Rn) ** 2).sum(1))
            gn = np.sqrt((gh ** 2).sum(1))
            _ex = np.where(rows, E_new - np.maximum(gn, dc * (E_old + gn)), -np.inf)
            if _ex.max() > S['Einv_viol']:
                S['Einv_viol'] = float(_ex.max()); i = int(_ex.argmax()); k = counts[i]
                S['Einv_ctx'] = dict(t=t, seat=seat, row=i, E_old=float(E_old[i]), E_new=float(E_new[i]), g=float(gn[i]),
                    center=float(Zp[i, :k] @ gh[i, :k]), Zp_sum=float(Zp[i].sum()), p=p[i, :k].tolist(), Zp=Zp[i, :k].tolist())
            R[rows], Zp[rows] = Rn[rows], Zn[rows]
            p = pn
            if seat == 0:
                rp = forward(p, tree); avg_plus[rows] += w * realization(p, rp, tree)[rows]
    avg = avg_plus.copy(); avg[seats == 1] = avg_y[seats == 1]
    NC = float(best_responses(policy(avg, counts), tree).sum())
    Rt = [plan_max(Lg[s], counts, seats, parent, s) for s in (0, 1)]
    Rh = [plan_max(Lh[s], counts, seats, parent, s) for s in (0, 1)]
    Er = [plan_max(Lg[s] - Lh[s], counts, seats, parent, s) for s in (0, 1)]   # eps_reg = max_z <z, -sum w e>
    out = dict(game=name, T=T, guard=guard, model=model, eps=eps, NC=NC,
               identity_NC=abs(W * NC - (Rt[0] + Rt[1] - acc_true)) / W,
               regret_split_ok=[bool(Rt[s] <= Rh[s] + Er[s] + 1e-9 * W) for s in (0, 1)],
               bound=(Rh[0] + Rh[1] + Er[0] + Er[1] - (acc_cons if guard == 'CB' else acc_true)) / W,
               Rhat_over_W=[x / W for x in Rh], eps_reg_over_W=[x / W for x in Er],
               plan_err_over_W=S['plan_err'] / W, unif_err_over_W=S['unif_err'] / W,
               est_acct_over_W=acc_hat / W, true_acct_over_W=acc_true / W, cons_acct_over_W=acc_cons / W, **S)
    return out

if __name__ == '__main__':
    g, T, guard, model, eps = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
    o = run(g, T, guard, model, eps)
    print(json.dumps(o, default=float))
