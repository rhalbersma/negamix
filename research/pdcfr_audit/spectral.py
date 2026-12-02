# SPDX-License-Identifier: BSL-1.0
import numpy as np
rng=np.random.default_rng(0)
# unclipped scalar energy identity: E = 1/2 sum_k (1-4 sin^2(pi k/P)) |vhat_k|^2 / P
for P in range(2,10):
    worst=0; mx=-np.inf
    for _ in range(2000):
        r=rng.random(P)*0.2+1   # nearly constant => no clipping
        v=np.roll(r,-1)-r; z=2*r-np.roll(r,1); assert (z>0).all()
        E=v@z; vh=np.fft.fft(v)
        S=0.5*np.sum((1-4*np.sin(np.pi*np.arange(P)/P)**2)*abs(vh)**2)/P
        worst=max(worst,abs(E-S)); mx=max(mx,E/(v@v))
    print(P,'identity err',f'{worst:.1e}','max E/|v|^2 (unclipped)',f'{mx:+.3f}', 'bound', f'{0.5*(1-4*np.sin(np.pi/P)**2):+.3f}')
