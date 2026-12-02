# SPDX-License-Identifier: BSL-1.0
# One-step adversarial search for the M invariant:  |V_{t+1}| <= max(|g_t|, |V_t|)?
# State: Zhat_t >= 0 (played), b_t >= 0, g centered against Zhat_t (<g,Zhat_t>=0), d in (0,1].
import numpy as np
from scipy.optimize import minimize
from safeguards import predict
rng=np.random.default_rng(1)
def ratio(x,n,d):
    Z=np.abs(x[:n]); b=np.abs(x[n:2*n]); q=x[2*n:3*n]
    if Z.sum()<=0: return 0.
    g=q-(Z@q)/Z.sum()
    R=np.maximum(0,b+g); Zn,lam=predict('mono',R,g,d); Vn=Zn-d*R
    den=max(np.linalg.norm(g),np.linalg.norm(Z-b))
    return np.linalg.norm(Vn)/den if den>0 else 0.
best=0; arg=None
for trial in range(400):
    n=int(rng.integers(2,8)); d=rng.uniform(.3,1.)
    x0=rng.normal(size=3*n)*rng.uniform(.1,10,3*n)
    o=minimize(lambda x:-ratio(x,n,d),x0,method='Nelder-Mead',options=dict(maxiter=3000,xatol=1e-10,fatol=1e-12))
    if -o.fun>best: best=-o.fun; arg=(n,d,o.x)
print('max |V_{t+1}| / max(|g|,|V_t|) over adversarial one-step states:',best)
n,d,x=arg; Z=np.abs(x[:n]); b=np.abs(x[n:2*n]); q=x[2*n:]; g=q-(Z@q)/Z.sum()
print('n',n,'d',round(d,3)); print('Z',Z.round(3)); print('b',b.round(3)); print('g',g.round(3))
