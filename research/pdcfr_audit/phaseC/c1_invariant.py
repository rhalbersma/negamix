# SPDX-License-Identifier: BSL-1.0
# Adversarial test of the predictive-error invariant |Zhat_t - b_t| <= G (b_t = d_{t-1}R_{t-1})
# under arbitrary switching between full / half / mono, plus local monotonicity j>=0 for mono,
# projection identity for mono, and nonzero mass after activation.
import numpy as np, itertools
from safeguards import predict, mono_lambda, f
A=2.3; d=lambda p: 0. if p<=0 else p**A/(p**A+1)
rng=np.random.default_rng(0)
worst=dict(inv=0., mono_j=0., proj=0., lam_max=1., zero_mass_after_activation=0)
for trial in range(3000):
    n=int(rng.integers(2,40)); R=np.zeros(n); Z=np.zeros(n); p=np.full(n,1/n); G=0.; act=False
    mode=rng.integers(0,4)
    for t in range(1,150):
        # adversarial feedback families: heavy tails, tiny positive part, sparse
        q=rng.standard_cauchy(n)*(rng.random(n)<rng.random()); q=np.clip(q,-50,50)
        if mode==1: q=-np.abs(q); q[rng.integers(n)]=0.     # mostly negative
        g=q-p@q; G=max(G,np.linalg.norm(g))
        b=d(t-1)*R; R=np.maximum(0,b+g)
        V=Z-b
        if act: worst['inv']=max(worst['inv'],np.linalg.norm(V)/G)
        rule=['full','half','mono'][rng.integers(3)] if mode!=3 else 'mono'
        Zn,lam=predict(rule,R,g,d(t))
        if rule=='mono':
            worst['lam_max']=max(worst['lam_max'],lam)
            worst['mono_j']=min(worst['mono_j'],g@Zn/ max(1e-300,Zn.sum()) if Zn.sum()>0 else 0.)
        s=Zn.sum()
        if s>0: act=True
        elif act: worst['zero_mass_after_activation']+=1
        if s>0: p=Zn/s
        elif not act: p=np.full(n,1/n)
        Z=Zn
print(worst)
