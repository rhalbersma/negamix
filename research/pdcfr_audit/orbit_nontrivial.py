# SPDX-License-Identifier: BSL-1.0
import numpy as np, orbit_lp as O
from scipy.optimize import linprog
# Re-solve with objective = maximize total energy weight sum(lam_x)+sum(lam_y) (nontrivial cycling),
# then report exposure of that solution, J, and how many distinct cycles are used.
rng=np.random.default_rng(2)
P=5
for trial in range(4):
    Sx=np.exp(rng.uniform(-4,0,P)); Sy=np.exp(rng.uniform(-4,0,P))
    res,L,X,Y,ia,ib=O.solve(P,4,Sx,Sy)
    # rebuild with new objective using the same matrices: hack via monkeypatching linprog
    captured={}
    real=O.linprog
    def fake(c,**kw): captured.update(kw); captured['c']=c; return real(c,**kw)
    O.linprog=fake; O.solve(P,4,Sx,Sy); O.linprog=real
    c=np.zeros_like(captured['c']); nL=len(L)
    c[X['lam']:X['lam']+nL]=-1; c[Y['lam']:Y['lam']+nL]=-1
    kw={k:v for k,v in captured.items() if k!='c'}
    r2=real(c,**kw)
    xv=r2.x; lamx=xv[X['lam']:X['lam']+nL]; lamy=xv[Y['lam']:Y['lam']+nL]
    expo=-(captured['c']@xv)
    print(f'trial {trial}: status {r2.status}  sum lam_x={lamx.sum():.3f} sum lam_y={lamy.sum():.3f} '
          f'#cycles x={int((lamx>1e-9).sum())} y={int((lamy>1e-9).sum())}  exposure={expo:.2e}')
