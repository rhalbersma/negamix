# SPDX-License-Identifier: BSL-1.0
# Dimension-free "collapse" bound. Per row, e_t=<g_t,Z_{t+1}> obeys
#   e_t >= a_t |V_{t+1}|^2 - beta_t |V_t|^2,  a_t=(1+d_t)/2, beta_t=d_t^2/(2(1+d_t)),  V_1:=0.
# For any weights om_t>=0:  sum om_t e_t >= -sum_t [beta_t om_t - a_{t-1} om_{t-1}]_+ |V_t|^2.
# With om_t = w_t r_{t+1}/s_{t+1}: sum w_t J_t >= -Gamma_T  (J = sum_I r_new j).
# Test 1: arbitrary (adversarial random) centered feedback, high dimension, sparse/heavy-tailed.
import numpy as np
A,GM=2.3,5
d=lambda p: 0. if p<=0 else p**A/(p**A+1)
rng=np.random.default_rng(7)
worst=-np.inf
for trial in range(300):
    n=int(rng.integers(2,200)); T=int(rng.integers(5,300))
    R=np.zeros(n); Z=np.zeros(n); p=np.full(n,1/n); Vp=np.zeros(n)
    om_prev=0.; a_prev=0.; lhs=0.; cost=0.
    for t in range(1,T+1):
        q=rng.standard_cauchy(n)*(rng.random(n)<rng.random())  # sparse heavy-tailed
        q=np.clip(q,-50,50); g=q-p@q
        b=d(t-1)*R; R=np.maximum(0,b+g); V=Z-b
        Zn=np.maximum(0,d(t)*R+g); s=Zn.sum()
        e=g@Zn
        r_reach=rng.random()  # arbitrary reach weight in (0,1)
        om=(t**GM)*r_reach/s if s>0 else 0.
        at=(1+d(t))/2; bt=d(t)**2/(2*(1+d(t)))
        lhs+=om*e
        cost+=max(0.,bt*om-a_prev*om_prev)*(V@V)
        om_prev,a_prev=om,at
        Z=Zn; p=Zn/s if s>0 else np.full(n,1/n)
    worst=max(worst,(-cost-lhs)/max(1.,abs(lhs)))
print('max relative violation of  sum om e >= -cost :',worst)
