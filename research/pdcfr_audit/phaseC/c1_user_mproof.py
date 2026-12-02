# SPDX-License-Identifier: BSL-1.0
# Adversarial audit of the M invariant proof (comparator q_t = d_t[Z_t+g_t]_+), with the zero-vector
# convention: if the corrected vector is 0, keep the previous behavioural policy, proof vector Z := 0.
# Checks per step: (a) corrected = P_K(d R_t) (and = P_K(d R_t + g)); (b) q_t feasible;
# (c) |Zm - dR| <= |q - dR| <= d E_t; (d) raw/half E_{t+1} <= |g_t|; (e) regret recursion
# |R_t|^2 <= |R_{t-1}|^2 + |g|^2 + 2 E_t |g|; (f) local j >= 0 for M; (g) zero corrected vectors.
import numpy as np
from scipy.optimize import minimize
from safeguards import mono_lambda
A=2.3; d=lambda p: 0. if p<=0 else p**A/(p**A+1)
def projK(y,g):
    # numerical projection onto {z>=0, <g,z>>=0} via KKT bisection on mu>=0: z=[y+mu g]_+
    z=np.maximum(0,y)
    if g@z>=0: return z
    lo,hi=0.,1.
    while g@np.maximum(0,y+hi*g)<0: hi*=2
    for _ in range(200):
        m=(lo+hi)/2
        if g@np.maximum(0,y+m*g)<0: lo=m
        else: hi=m
    return np.maximum(0,y+hi*g)
rng=np.random.default_rng(3)
W=dict(proj=0.,proj_bg=0.,q_infeas=0.,c1=0.,c2=0.,raw=0.,half=0.,regret=0.,mono_j=0.,zero_events=0,corr_steps=0)
for trial in range(2000):
    n=int(rng.integers(2,30)); R=np.zeros(n); Z=np.zeros(n); p=np.full(n,1/n); fam=rng.integers(0,3)
    for t in range(1,120):
        q=rng.standard_cauchy(n)*(rng.random(n)<rng.random()); q=np.clip(q,-40,40)
        if fam==1: q=-np.abs(q)
        if fam==2: q[rng.random(n)<.5]=0.
        g=q-p@q; b=d(t-1)*R; Rn=np.maximum(0,b+g); E=np.linalg.norm(Z-b)
        W['regret']=max(W['regret'],Rn@Rn-(R@R+g@g+2*E*np.linalg.norm(g)))
        bb=d(t)*Rn; rule=rng.integers(3)
        if rule==0: Zn=np.maximum(0,bb+g); W['raw']=max(W['raw'],np.linalg.norm(Zn-bb)-np.linalg.norm(g))
        elif rule==1: Zn=np.maximum(0,bb+.5*d(t)*g); W['half']=max(W['half'],np.linalg.norm(Zn-bb)-np.linalg.norm(g))
        else:
            lam=mono_lambda(bb,g); Zn=np.maximum(0,bb+lam*g)
            if lam>1:
                W['corr_steps']+=1
                W['proj']=max(W['proj'],np.abs(Zn-projK(bb,g)).max())
                W['proj_bg']=max(W['proj_bg'],np.abs(Zn-projK(bb+g,g)).max())
                qq=d(t)*np.maximum(0,Z+g); W['q_infeas']=max(W['q_infeas'],-(g@qq))
                W['c1']=max(W['c1'],np.linalg.norm(Zn-bb)-np.linalg.norm(qq-bb))
                W['c2']=max(W['c2'],np.linalg.norm(qq-bb)-d(t)*E)
            if Zn.sum()>0: W['mono_j']=min(W['mono_j'],g@Zn/Zn.sum())
        s=Zn.sum()
        if s>0: p=Zn/s
        elif g.any(): W['zero_events']+=1          # keep previous behaviour, proof vector 0
        R,Z=Rn,(Zn if s>0 else np.zeros(n))
for k,v in W.items(): print(f'{k:12s} {v}')
