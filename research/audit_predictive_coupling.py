# SPDX-License-Identifier: BSL-1.0
"""Temporal integrability, clipping-debt feasibility and matrix-game embedding."""
import json
from time import perf_counter

import numpy as np
from scipy.optimize import linprog, linear_sum_assignment

from certify_predictive_witness import R, Q


def cycle(rows, multiplicity=None):
    v = np.roll(rows, -1, axis=1) - rows
    z = np.maximum(2*rows-np.roll(rows, 1, axis=1), 0.)
    lift = np.ones(len(rows)) if multiplicity is None else np.sqrt(multiplicity)
    p = z*lift[:, None]
    p /= p.sum(axis=0)
    # A group's per-action g = v / sqrt(multiplicity). Payoffs and policies
    # are invariant under symmetric aggregation only with this rescaling.
    return p.T, (v/lift[:, None]).T, (np.roll(rows, -1, axis=1) == 0).T


def rectangles(matrix):
    return matrix[1:, 1:] - matrix[1:, :1] - matrix[:1, 1:] + matrix[0, 0]


def check(x, y):
    p, v, eligible = x
    q, w, eligible_y = y
    period = len(p)
    times = np.arange(period)
    prior = (times-1) % period
    after = (times+1) % period
    base = p@v.T + (w@q.T)[prior]
    improvement = np.sum(p[after]*v)
    dual_improvement = np.sum(q[after]*w)
    rows, cols = linear_sum_assignment(base)
    assignment = base[rows, cols].sum()
    # Debts lower the integrability matrix. Centering and rectangular
    # constraints are a linear system with nonnegative unknown debts.
    rhs = np.r_[np.sum(p*v, axis=1), np.sum(q*w, axis=1), rectangles(base).ravel()]
    columns = []
    index = [(s, int(t), int(a)) for s, mask in enumerate((eligible, eligible_y))
             for t, a in zip(*np.where(mask), strict=True)]
    for s, t, a in index:
        center = np.zeros(2*period)
        debt = np.zeros_like(base)
        if s == 0:
            center[t] = p[t, a]
            debt[:, t] = p[:, a]
        else:
            center[period+t] = q[t, a]
            debt[(t+1) % period] = q[:, a]
        columns.append(np.r_[center, rectangles(debt).ravel()])
    result = dict(x_improvement=float(improvement), y_improvement=float(dual_improvement),
                  assignment=float(assignment), assignment_columns=cols.tolist(),
                  excluded_by_assignment=bool(assignment < max(improvement, dual_improvement)-1e-10),
                  debt_coordinates=len(index))
    if columns:
        a = np.array(columns).T
        solution = linprog(np.zeros(len(columns)), A_eq=a, b_eq=rhs, bounds=(0, None), method='highs')
        result['debt_lp_status'] = int(solution.status)
        if not solution.success:
            # Farkas witness. A^T lambda >= 0 and b^T lambda < 0.
            dual = linprog(rhs, A_ub=-a.T, b_ub=np.zeros(a.shape[1]),
                           bounds=(-1., 1.), method='highs')
            if dual.success:
                result['farkas_float'] = dict(min_dual=float(min(a.T@dual.x)),
                                              rhs_dot=float(rhs@dual.x),
                                              multipliers=dual.x.tolist())
            return result
        debts = zip(index, solution.x, strict=True)
        result['debt_residual'] = float(np.max(np.abs(a@solution.x-rhs)))
    elif np.max(np.abs(rhs)) > 1e-10:
        result['debt_lp_status'] = 2
        return result
    else:
        debts = []
        result['debt_lp_status'] = 0

    g, h = v.copy(), w.copy()
    for (s, t, i), debt in debts:
        (g if s == 0 else h)[t, i] -= debt
    c = p@g.T + (h@q.T)[prior]
    f = g + (c[0, 0]-c[0])[:, None]
    h_target = -h[prior] + c[:, :1]
    # Matrix solution also checks kernel consistency at deficient rank.
    pinv_q = np.linalg.pinv(q.T)
    matrix = f.T@pinv_q + np.linalg.pinv(p)@h_target@(np.eye(q.shape[1])-q.T@pinv_q)
    xp, yp = p.mean(axis=0), q.mean(axis=0)
    residual = max(np.max(np.abs(matrix@q.T-f.T)),
                   np.max(np.abs(p@matrix-h_target)))
    result.update(matrix_residual=float(residual), rank=[int(np.linalg.matrix_rank(p)),
                                                         int(np.linalg.matrix_rank(q))])
    if residual <= 1e-9:
        gap = (matrix@yp).max() - (xp@matrix).min()
        result.update(gap=float(gap), matrix=matrix.tolist(), x_feedback=g.tolist(), y_feedback=h.tolist())
    return result


def family(copies, ratio, phase, extra=0.):
    raw = np.sqrt(Q)[:, None]*R
    r = np.r_[raw, ratio*np.roll(raw, 1, axis=1)]
    if extra:
        r = np.r_[r, np.full((1, 6), extra)]
    groups = np.ones(len(r))
    groups[[0, 5]] = copies
    return cycle(np.roll(r, phase, axis=1), groups)


def main():
    start = perf_counter()
    fixed = cycle(np.array([[1., 1.], [1., 1.]]))
    assert check(fixed, fixed)['gap'] == 0.
    records = []
    baseline = family((10**8, 10**8), .1, 0)
    for phase in range(6):
        result = check(baseline, family((10**8, 10**8), .1, phase))
        assert result['excluded_by_assignment'] and result['debt_lp_status'] == 2
        records.append(dict(kind='rotation', phase=phase, **result))

    rng = np.random.default_rng(8826)
    for trial in range(128):
        copies_x = rng.integers(10, 30000001, size=2).tolist()
        copies_y = rng.integers(10, 30000001, size=2).tolist()
        rho_x, rho_y = rng.uniform(.035, .22, 2)
        px, py = rng.integers(0, 6, size=2).tolist()
        extra = float(rng.choice([0., .125, 1., 5.]))
        x, y = family(copies_x, rho_x, px), family(copies_y, rho_y, py, extra)
        records.append(dict(kind='distinct', trial=trial,
                            x_parameters=[copies_x, rho_x, px],
                            y_parameters=[copies_y, rho_y, py, extra], **check(x, y)))
    print(json.dumps(dict(seed=8826, seconds=perf_counter()-start, fixed_control=check(fixed, fixed),
                          pairs=records), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
