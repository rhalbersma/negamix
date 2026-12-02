# SPDX-License-Identifier: BSL-1.0
"""Exact recurrence and rational interval certificates for local witnesses."""
from fractions import Fraction as F
from itertools import permutations
from math import isqrt
import json

R = [[3, 0, 2, 5, 6, 6], [3, 2, 3, 5, 6, 6], [5, 5, 6, 6, 5, 5],
     [6, 6, 5, 3, 0, 3], [6, 6, 6, 3, 0, 3]]
Q = [50, 47, 83, 77, 20]
T = range(6)


def scalar_cycle(row):
    n = len(row)
    v = [row[(t+1) % n] - row[t] for t in range(n)]
    z = [max(0, 2*row[t] - row[(t-1) % n]) for t in range(n)]
    return v, z


def sqrt_interval(value, digits):
    denominator = 10**digits
    floor = isqrt(value * denominator**2)
    return F(floor, denominator), F(floor + 1, denominator)


def correlations(copies, ratio, digits):
    mass = [[F(0), F(0)] for _ in T]
    numerator = [[F(0) for _ in T] for _ in T]
    for shift, scale in enumerate((F(1), ratio)):
        for i, (row, q) in enumerate(zip(R, Q, strict=True)):
            v, z = scalar_cycle(row)
            # Each physical action is scale*sqrt(q/n) times this row.
            n = copies[shift] if i == 0 else 1
            lo, hi = sqrt_interval(q*n, digits)
            for s in T:
                z_s = z[(s-shift) % 6]
                if not z_s:
                    continue
                mass[s][0] += scale*lo*z_s
                mass[s][1] += scale*hi*z_s
                for t in T:
                    numerator[s][t] += q*scale**2*z_s*v[(t-shift) % 6]
    assert all(not numerator[t][t] for t in T)
    return [[sorted((n/mass[s][0], n/mass[s][1])) for n in row]
            for s, row in enumerate(numerator)]


def certificate(copies, ratio, digits=14):
    d = correlations(copies, ratio, digits)
    improvement = [sum(d[(t+1) % 6][t][end] for t in T) for end in (0, 1)]
    assert improvement[1] < 0
    # Fixed chosen matching upper bound, plus simultaneous minimal lower bound.
    def assignment(pi, end):
        return sum(d[s][pi[s]][end] + d[pi[s]][(s-1) % 6][end] for s in T)

    upper, permutation = min((assignment(pi, 1), pi) for pi in permutations(T))
    lower = min(assignment(pi, 0) for pi in permutations(T))
    assert upper < improvement[0]
    # The lag pair 4 and 3 excludes every relative rotation. Cyclic relabeling
    # leaves each summed lag unchanged, and debt can only decrease correlations.
    lag_upper = sum(d[(t+k) % 6][t][1] for k in (4, 3) for t in T)
    assert lag_upper < improvement[0]
    return dict(copies=copies, ratio=str(ratio), actions=sum(copies)+8, digits=digits,
                exact_improvement_interval=list(map(str, improvement)),
                improvement_interval=list(map(float, improvement)),
                assignment_interval=[float(lower), float(upper)], permutation=permutation,
                lag_4_plus_3_upper=float(lag_upper))


def five(debt):
    rows = [[0, 1, 2, 2, 1][(t-shift) % 5] for t in range(5) for shift in range(5)]
    rows = [rows[t*5:(t+1)*5] for t in range(5)]
    prediction = [[max(0, 2*x-y) for x, y in zip(rows[t], rows[(t-1) % 5])] for t in range(5)]
    gains = []
    improvement = []
    for t in range(5):
        nxt = (t+1) % 5
        v = [b-a for a, b in zip(rows[t], rows[nxt])]
        for a in range(5):
            if (t-a) % 5 == 4:
                assert rows[nxt][a] == prediction[t][a] == prediction[nxt][a] == 0
                v[a] -= debt
        assert sum(z*g for z, g in zip(prediction[t], v)) == 0
        assert [max(0, r+g) for r, g in zip(rows[t], v)] == rows[nxt]
        assert [max(0, r+g) for r, g in zip(rows[nxt], v)] == prediction[nxt]
        gains.append(v)
        improvement.append(F(sum(z*g for z, g in zip(prediction[nxt], v)), sum(prediction[nxt])))
    return dict(debt=debt, gains=gains, improvement=str(sum(improvement)))


if __name__ == '__main__':
    print(json.dumps(dict(five=[five(k) for k in (0, 1, 1000000)],
                          published=certificate((10**8, 10**8), F(1, 10)),
                          smaller=certificate((4680000, 21320000), F(86, 1250))), indent=2))
