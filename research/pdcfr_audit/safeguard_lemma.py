# SPDX-License-Identifier: BSL-1.0
# Adversarial check of the fallback lemma and of the chain inequality for arbitrary played predictions:
#  (i)  e_t = <g_t, d_t R_t> >= -(d_t/4)|V_t|^2   (V_t = Zplayed_t - b_t), any played Z_t >= 0 with <g_t,Z_t>=0
#  (ii) predictive e_t >= a_t|V_{t+1}|^2 - beta_t|V_t|^2 for ANY played Z_t (not only the predictive one)
import numpy as np
A=2.3; d=lambda p: 0. if p<=0 else p**A/(p**A+1)
rng=np.random.default_rng(0); worst1=worst2=-np.inf
for trial in range(400):
    n=int(rng.integers(2,60)); R=np.zeros(n); Z=np.zeros(n); p=np.full(n,1/n)
    for t in range(1,200):
        q=rng.standard_cauchy(n)*(rng.random(n)<.5); q=np.clip(q,-30,30); g=q-p@q
        b=d(t-1)*R; Rn=np.maximum(0,b+g); V=Z-b
        e_fb=g@(d(t)*Rn); worst1=max(worst1,(-(d(t)/4)*V@V-e_fb))
        Zp=np.maximum(0,d(t)*Rn+g); Vn=Zp-d(t)*Rn
        a=(1+d(t))/2; be=d(t)**2/(2*(1+d(t)))
        worst2=max(worst2,(a*Vn@Vn-be*V@V)-g@Zp)
        # play randomly either predictive or fallback (arbitrary switching)
        Zplay=Zp if rng.random()<.5 else d(t)*Rn
        s=Zplay.sum(); p=Zplay/s if s>0 else np.full(n,1/n); R=Rn; Z=Zplay
print('max violation (i) fallback lemma:',worst1,'  (ii) predictive step with switched history:',worst2)
