# SPDX-License-Identifier: BSL-1.0
# Check: for pattern (+,+,+,-,-) the run bound
#   f = a1a2+a2a3-|a|^2/2 + b1b2-|b|^2/2 - a3 b1,  sum a = sum b = 1, a,b>=0
# is strictly negative (its max over the simplex pair). QP: brute-force fine grid + local polish.
import numpy as np, itertools
from scipy.optimize import minimize
best=-np.inf
rng=np.random.default_rng(0)
def f(x):
    a=np.abs(x[:3]); b=np.abs(x[3:]); a/=a.sum(); b/=b.sum()
    return -(a[0]*a[1]+a[1]*a[2]-a@a/2+b[0]*b[1]-b@b/2-a[2]*b[0])
for _ in range(3000):
    res=minimize(f,rng.random(5)+1e-3,method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-14,maxiter=4000))
    best=max(best,-res.fun)
print('max of (3,2) run bound:',best)
# also verify P-range claim directly: for P=5 the only E>=0 classes come from (2,2)+zero
