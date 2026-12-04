# SPDX-License-Identifier: BSL-1.0
"""G5-EQ2 exact small-game fixtures (docs/g5-eq2.md). Seat p has private types J_k with own ranges rho_k (the PBS);
the rival is uninformed and plays L with probability y; B_k(y) is the completed typed value of J_k. Exact enumeration
on a fine grid of y (the sets are intervals or curves in y), plus closed forms where available."""
import numpy as np
Y = np.linspace(0., 1., 200001)

def eqset(B, rho):
    v = sum(r * b(Y) for r, b in zip(rho, B)); m = v.min(); return Y[np.abs(v - m) <= 1e-12], m

def show(name, B, rho):
    ys, v = eqset(B, rho); T = np.array([[b(y) for b in B] for y in ys])
    return ys, v, T

# CE3 (O-EQ1): rho = (0, 0, 1), B = (y, 1 - y, c)
c = .3; B = (lambda y: y, lambda y: 1 - y, lambda y: c + 0 * y)
ys, v, T = show('CE3', B, (0, 0, 1))
mins = T.min(axis=0); attain = np.min(np.abs(T - mins).max(axis=1))
print(f'CE3: V = {v}; Y* = [{ys.min()}, {ys.max()}]; coordinate-wise minima {mins}; distance of the closest attainable'
      f' vector to the minima (sup norm) = {attain:.3f}; B1 + B2 = 1 on all of Y*: {np.allclose(T[:, 0] + T[:, 1], 1)}')
for name, l in (('coordinate-wise minima', mins), ('LSS selection (y = 1/2)', np.array([.5, .5, c]))):
    # D lower bound: max over trunk plans that may reach J1 and/or J2 of sum (B_J(y) - l_J)^+, minimized over deployed y
    D = min(max(max(0, y - l[0]), max(0, 1 - y - l[1]), max(0, y - l[0]) + max(0, 1 - y - l[1])) for y in ys[::1000])
    print(f'   targets = {name} {l}: certificate discrepancy D = min over deployed equilibria of max-plan gap = {D:.3f}')

# CE4: attainable set vs convex hull. rho = (0, 0, 1); J1 has a real decision (payoffs y or 1-y): B1 = max(y, 1-y);
# J2 dummy: B2 = y; J3 constant.
B = (lambda y: np.maximum(y, 1 - y), lambda y: y, lambda y: c + 0 * y)
ys, v, T = show('CE4', B, (0, 0, 1)); mid = np.array([1., .5, c])
print(f'CE4: Y* = [{ys.min()}, {ys.max()}]; (1, 0, c) and (1, 1, c) attainable: {np.min(np.abs(T - [1, 0, c]).max(1)) < 1e-9}, '
      f'{np.min(np.abs(T - [1, 1, c]).max(1)) < 1e-9}; their midpoint (1, 1/2, c) lies in conv T but its distance to T is'
      f' {np.min(np.abs(T - mid).max(1)):.3f}')

# CE5: direction-dependent limit at an off-support coordinate. rho0 = (0, 1, 1), B = (y, y, 1 - y).
B = (lambda y: y, lambda y: y, lambda y: 1 - y)
ys, v, T = show('CE5', B, (0, 1, 1)); print(f'CE5: at rho0 = (0,1,1): Y* = [{ys.min()}, {ys.max()}], B1 in [{T[:,0].min()}, {T[:,0].max()}]')
for eps in (1e-2, 1e-3, 1e-4):
    a = show('', B, (eps, 1, 1))[2][:, 0]; b = show('', B, (eps, 1 - 2 * eps, 1))[2][:, 0]
    print(f'   eps = {eps}: along e_1, B1 in [{a.min()}, {a.max()}] (-> min = 0); along (1, -2, 0), B1 in [{b.min()}, {b.max()}] (-> 1)')

# CE1 regularized: logit (entropy) selection for the rival, y_lam = argmin rho1 y + rho2 (1-y) + lam (y log y + (1-y) log(1-y))
lam = .05
for d in (-.1, -.01, 0., .01, .1):
    rho = (1 + d, 1 - d); y = 1 / (1 + np.exp((rho[0] - rho[1]) / lam))
    nc = (rho[0] * y + rho[1] * (1 - y)) - min(rho)            # rival's exploitability of its regularized choice
    print(f'CE1 regularized (lam = {lam}): rho = ({rho[0]:.2f}, {rho[1]:.2f}): y = {y:.4f}, typed values ({y:.4f}, {1-y:.4f}),'
          f' rival exploitability {nc:.4f} <= lam log 2 = {lam * np.log(2):.4f}')
# CE1 uniform approximation lower bound: any continuous f has sup |f - tau| >= 1/2 near the kink (tau jumps by 1)
r = np.linspace(-1e-3, 1e-3, 2001); tau = np.where(r < 0, 1., 0.); f = .5 * np.ones_like(r)
print(f'CE1 jump: best constant-near-kink continuous fit error {np.max(np.abs(f - tau))} (lower bound 1/2 for any continuous f)')
