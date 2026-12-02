# SPDX-License-Identifier: BSL-1.0
import numpy as np, sys
sys.path.insert(0,'.')
from pdcfr_sim import *
rng=np.random.default_rng(2)
for trial in range(6):
    n,m=rng.integers(3,25,2); M=rng.normal(size=(n,m))
    for T in (200,2000):
        X,Y,xs,ys=run(M,T)
        w=np.arange(1,T+1,dtype=float)**GAMMA; W=w.sum()
        x_t=xs[:T]; x_t1=xs[1:T+1]; y_t=ys[:T]
        Xp=w@x_t1/W; Xb=w@x_t/W; Yb=w@y_t/W
        u=lambda a,b: a@M@b
        Jx=np.array([u(x_t1[i],y_t[i])-u(x_t[i],y_t[i]) for i in range(T)])
        gx=np.array([e['g'] for e in X.log]); gy=np.array([e['g'] for e in Y.log])
        kx=np.array([e['k'] for e in X.log]); ky=np.array([e['k'] for e in Y.log])
        Rx=(w@gx).max(); Ry=(w@gy).max()
        nc=nashconv(M,Xp,Yb)
        id2=W*nc-(Rx+Ry-w@Jx)
        cx=w@kx/W; cy=w@ky/W; Gx=w@gx/W; Gy=w@gy/W
        led=max(np.abs(Gx+cx).max(),np.abs(Gy+cy).max())
        nc7=(cx@Xp-cx.min())+(cy@Yb-cy.min())
        J7=-(cx@Xp+cy@Yb)
        print(f"n={n:2d} m={m:2d} T={T:5d} NC={nc:.2e} |sec2 id|/W={abs(id2)/W:.1e} "
              f"|G+c|={led:.2e}*sqrtT={led*np.sqrt(T):.2f} NC-NC7={nc-nc7:+.2e} avgJ={w@Jx/W:+.2e} J7={J7:+.2e} NC(Xbar)={nashconv(M,Xb,Yb):.2e}")
