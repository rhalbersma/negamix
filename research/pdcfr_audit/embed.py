# SPDX-License-Identifier: BSL-1.0
import numpy as np
rng=np.random.default_rng(3)
P,nx,ny=5,7,6
M=rng.normal(size=(nx,ny))
X=rng.dirichlet(np.ones(nx),P).T; Y=rng.dirichlet(np.ones(ny),P).T   # columns x_s, y_t (cyclic)
x=lambda s: X[:,s%P]; y=lambda t: Y[:,t%P]
gx=[M@y(t)-x(t)@M@y(t) for t in range(P)]
gy=[-(M.T@x(t+1))+x(t+1)@M@y(t) for t in range(P)]
C=np.array([[x(s)@gx[t]+y(t)@gy[(s-1)%P] for t in range(P)] for s in range(P)])
U=lambda s,t: x(s)@M@y(t)
print('C=U_{s,s-1}-U_tt:',np.abs(C-np.array([[U(s,s-1)-U(t,t) for t in range(P)] for s in range(P)])).max())
a=np.array([U(s,s-1) for s in range(P)]); b=np.array([U(t,t) for t in range(P)])
F=np.array([gx[t]+b[t] for t in range(P)]).T; H=np.array([-gy[(s-1)%P]+a[s] for s in range(P)]).T
Yp=np.linalg.pinv(Y); Xp=np.linalg.pinv(X)
M2=F@Yp+Xp.T@H.T@(np.eye(ny)-Y@Yp)
gx2=[M2@y(t)-x(t)@M2@y(t) for t in range(P)]; gy2=[-(M2.T@x(t+1))+x(t+1)@M2@y(t) for t in range(P)]
print('rebuilt feedback error:',max(np.abs(np.array(gx2)-gx).max(),np.abs(np.array(gy2)-gy).max()),' |M2-M|=',np.abs(M2-M).max())
J=sum(U(t+1,t)-U(t,t) for t in range(P))
A=lambda h: sum(x(t+h)@gx[t] for t in range(P)); B=lambda h: sum(y(t+h)@gy[t] for t in range(P))
print('A_h+B_{1-h}=J:',max(abs(A(h)+B(1-h)-J) for h in range(P)))
import itertools
print('perm sums = J:',max(abs(sum(C[s,p[s]] for s in range(P))-J) for p in itertools.permutations(range(P))))
