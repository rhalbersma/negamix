# SPDX-License-Identifier: BSL-1.0
"""Maximum-margin equilibrium selection for the deterrent seat (note section D.2).

On the equilibrium set of seat p, BR_o(x) = u(x, y*) for any opponent equilibrium y*
(exchangeability), so every steering margin M_tau(x) = u(x, y*) - F_tau(x) is concave
in x (F_tau, the forced best response, is a maximum of linear functions). Hence

  max t  s.t.  x in X*_p,  F_tau(x) + t <= u(x, y*)  for tau in P            (max-min)
  max sum_tau (u(x, y*) - F_tau(x))  s.t. x in X*_p                           (sum; LSS L1 form)

are LPs, with F_tau(x) <= z_tau[root] through the dual of the forced best response.
An optional proximal constraint ||x - x_anchor||_1 <= delta measures compatibility with
proximal selection. HiGHS; exact to solver tolerance. No training.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

import efg


def flows(seat):
    rows, cols, vals = [0], [0], [1.]
    for i, (par, f, k) in enumerate(zip(seat.parent, seat.first, seat.actions)):
        rows += [i + 1] * (k + 1)
        cols += [par, *range(f, f + k)]
        vals += [-1.] + [1.] * k
    E = csr_matrix(coo_matrix((vals, (rows, cols)), shape=(len(seat.parent) + 1, seat.sequences)))
    e = np.zeros(E.shape[0])
    e[0] = 1.
    return E, e


def equilibrium(G, p):
    """Seat p's equilibrium realization and value (maximin LP)."""
    o = 1 - p
    Ep, ep = flows(G.seats[p])
    Eo, eo = flows(G.seats[o])
    M = G.A if p == 0 else -G.A.T           # p's payoff: x^T M y
    # max_x min_y x^T M y  =  max_x min over dual: max e_o^T w  s.t. Eo^T w <= M^T x
    nx, nw = Ep.shape[1], Eo.shape[0]
    c = np.concatenate([np.zeros(nx), -eo])
    A_ub = hstack([-M.T, Eo.T]).tocsr()
    A_eq = hstack([Ep, csr_matrix((Ep.shape[0], nw))]).tocsr()
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(A_ub.shape[0]), A_eq=A_eq, b_eq=ep,
                  bounds=[(0, None)] * nx + [(None, None)] * nw, method='highs')
    assert res.status == 0, res.message
    return res.x[:nx], -res.fun


def select(G, p, taus, objective='maxmin', anchor=None, delta=None):
    """Return (x_p, value of objective)."""
    o = 1 - p
    seat_o = G.seats[o]
    Ep, ep = flows(G.seats[p])
    Eo, _ = flows(seat_o)
    y_star, _ = equilibrium(G, o)
    x_star, v_p = equilibrium(G, p)
    # q_o(x) = Q x: the exploiter's sequence values (efg.values)
    Q = csr_matrix(G.A) if o == 0 else csr_matrix(-G.A.T)
    lin = Q.T @ y_star                       # u_o(x, y*) = lin . x
    nx, nz = Ep.shape[1], Eo.shape[0]
    blocks_ub, rhs_ub = [], []
    copies = [None] + list(taus)             # copy 0: unforced BR (equilibrium constraint)
    nt = 1 if objective == 'maxmin' else len(taus)
    nvar = nx + nz * len(copies) + nt
    extra = 0
    if delta is not None:
        extra = nx                           # |x - anchor| slack variables
    nvar += extra

    def zcol(k):
        return nx + nz * k

    # dual feasibility: for each allowed o-sequence s: z_owner(s) - sum_children z_K >= q_s(x)
    # i.e. Q[s] x - (Eo^T z)[s] <= 0
    EoT = Eo.T.tocsr()
    for k, tau in enumerate(copies):
        allowed = np.ones(seat_o.sequences, dtype=bool)
        if tau is not None:
            for i, s in efg.path_forcing(seat_o, tau).items():
                f, kk = seat_o.first[i], seat_o.actions[i]
                allowed[f:f + kk] = False
                allowed[s] = True
        idx = np.flatnonzero(allowed)
        B = hstack([Q[idx], csr_matrix((len(idx), zcol(k) - nx)), -EoT[idx],
                    csr_matrix((len(idx), nvar - zcol(k) - nz))]).tocsr()
        blocks_ub.append(B)
        rhs_ub.append(np.zeros(len(idx)))
    # equilibrium: z_0[root] <= BR value at equilibrium = -v_p (o's payoff)
    row = np.zeros(nvar)
    row[zcol(0)] = 1.
    blocks_ub.append(csr_matrix(row))
    rhs_ub.append(np.array([-v_p + 1e-12]))
    # margins: z_k[root] + t_k - lin . x <= 0
    for k in range(1, len(copies)):
        row = np.zeros(nvar)
        row[:nx] = -lin
        row[zcol(k)] = 1.
        row[nx + nz * len(copies) + (0 if objective == 'maxmin' else k - 1)] = 1.
        blocks_ub.append(csr_matrix(row))
        rhs_ub.append(np.zeros(1))
    if delta is not None:                     # |x - anchor| <= s, sum s <= delta
        I = csr_matrix(np.eye(nx))
        pad_mid = csr_matrix((nx, nz * len(copies) + nt))
        blocks_ub.append(hstack([I, pad_mid, -I]).tocsr())
        rhs_ub.append(anchor.copy())
        blocks_ub.append(hstack([-I, pad_mid, -I]).tocsr())
        rhs_ub.append(-anchor.copy())
        row = np.zeros(nvar)
        row[nvar - nx:] = 1.
        blocks_ub.append(csr_matrix(row))
        rhs_ub.append(np.array([delta]))
    A_ub = vstack(blocks_ub).tocsr()
    b_ub = np.concatenate(rhs_ub)
    A_eq = hstack([Ep, csr_matrix((Ep.shape[0], nvar - nx))]).tocsr()
    c = np.zeros(nvar)
    c[nx + nz * len(copies): nx + nz * len(copies) + nt] = -1.
    bounds = [(0, None)] * nx + [(None, None)] * (nz * len(copies)) + [(None, None)] * nt + [(0, None)] * extra
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=ep, bounds=bounds, method='highs')
    assert res.status == 0, res.message
    return res.x[:nx], -res.fun, y_star


def program(G, p, taus, objective='maxmin', floor=0., anchor=None, delta=None, scales=None, cache={}):
    """General margin program on seat p's equilibrium face (note v2, section 6).

    objective: 'maxmin'  max t              s.t. M_tau >= t (+ floor ignored)
               'sum'     max sum_tau M_tau  s.t. M_tau >= floor
               'l1'      min ||x - anchor||_1 s.t. M_tau >= floor   (proximal, LP form)
               'single'  max M_tau for the single tau in taus
    delta:     optional ||x - anchor||_1 <= delta.
    scales:    maxmin only: M_tau >= t * scales[tau] (relative max-min).
    floor:     scalar or per-tau list.
    Returns (x_p, objective value, margins lower bounds per tau as certified by the duals).
    """
    o = 1 - p
    seat_o = G.seats[o]
    key = (id(G), p)
    if key not in cache:
        cache[key] = (equilibrium(G, o)[0], equilibrium(G, p)[1])
    y_star, v_p = cache[key]
    Ep, ep = flows(G.seats[p])
    Eo, _ = flows(seat_o)
    Q = csr_matrix(G.A) if o == 0 else csr_matrix(-G.A.T)
    lin = Q.T @ y_star
    nx, nz, n = Ep.shape[1], Eo.shape[0], len(taus)
    use_t = objective == 'maxmin'
    use_s = objective == 'l1' or delta is not None
    nvar = nx + nz * (1 + n) + int(use_t) + (nx if use_s else 0)
    tcol = nx + nz * (1 + n)
    scol = tcol + int(use_t)
    EoT = Eo.T.tocsr()
    blocks, rhs = [], []
    for k, tau in enumerate([None] + list(taus)):
        allowed = np.ones(seat_o.sequences, dtype=bool)
        if tau is not None:
            for i, s in efg.path_forcing(seat_o, tau).items():
                f, kk = seat_o.first[i], seat_o.actions[i]
                allowed[f:f + kk] = False
                allowed[s] = True
        idx = np.flatnonzero(allowed)
        zc = nx + nz * k
        blocks.append(hstack([Q[idx], csr_matrix((len(idx), zc - nx)), -EoT[idx],
                              csr_matrix((len(idx), nvar - zc - nz))]).tocsr())
        rhs.append(np.zeros(len(idx)))
    row = np.zeros(nvar)
    row[nx] = 1.
    blocks.append(csr_matrix(row))
    rhs.append(np.array([-v_p + 1e-12]))
    for k in range(1, n + 1):                 # z_k + t (or floor) <= lin . x
        row = np.zeros(nvar)
        row[:nx] = -lin
        row[nx + nz * k] = 1.
        if use_t:
            row[tcol] = 1. if scales is None else scales[k - 1]
        blocks.append(csr_matrix(row))
        fl = floor if np.isscalar(floor) else floor[k - 1]
        rhs.append(np.array([0. if use_t else -fl]))
    if use_s:
        I = csr_matrix(np.eye(nx))
        mid = csr_matrix((nx, scol - nx))
        blocks += [hstack([I, mid, -I]).tocsr(), hstack([-I, mid, -I]).tocsr()]
        rhs += [anchor.copy(), -anchor.copy()]
        if delta is not None:
            row = np.zeros(nvar)
            row[scol:] = 1.
            blocks.append(csr_matrix(row))
            rhs.append(np.array([delta]))
    c = np.zeros(nvar)
    if use_t:
        c[tcol] = -1.
    elif objective == 'sum' or objective == 'single':
        c[:nx] = -n * lin
        for k in range(1, n + 1):
            c[nx + nz * k] = 1.
    elif objective == 'l1':
        c[scol:] = 1.
    A_eq = hstack([Ep, csr_matrix((Ep.shape[0], nvar - nx))]).tocsr()
    bounds = ([(0, None)] * nx + [(None, None)] * (nz * (1 + n)) + [(None, None)] * int(use_t)
              + [(0, None)] * (nx if use_s else 0))
    res = linprog(c, A_ub=vstack(blocks).tocsr(), b_ub=np.concatenate(rhs), A_eq=A_eq, b_eq=ep,
                  bounds=bounds, method='highs')
    if res.status != 0:
        return None, None, res.message
    x = res.x[:nx]
    margins = [float(lin @ x - res.x[nx + nz * k]) for k in range(1, n + 1)]
    return x, float(res.fun), margins
