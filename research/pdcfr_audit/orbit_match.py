# SPDX-License-Identifier: BSL-1.0
# Given x-orbit = six-phase witness (replication N), find y local cycle (replication cone) with
#   D^y_{t,u} = T_{t,u}(b) = D^x_{u+1,u} - D^x_{u+1,t} + b_u - b_t      (sec 6 realizability)
# Linear in y's (lam, mu, pad, debts K) for fixed b: N^y_{tu} - S^y_t T_tu = 0, sum_t S^y_t = 1.
# Phase-1 LP: minimize L1 residual; outer search over b.
import numpy as np, itertools, scipy.sparse as sp
from scipy.optimize import linprog, minimize
P=6
r=[[3,0,2,5,6,6],[3,2,3,5,6,6],[5,5,6,6,5,5],[6,6,5,3,0,3],[6,6,6,3,0,3]]
q=[50,47,83,77,20]
zw=[[max(0,2*x[t]-x[(t-1)%6]) for t in range(6)] for x in r]
vw=[[x[(t+1)%6]-x[t] for t in range(6)] for x in r]
def Dx(N):
    mass=[sum(np.sqrt(q[a])*sc*(np.sqrt(N) if a==0 else 1)*zw[a][(t-sh)%6] for a in range(5) for sh,sc in [(0,1),(1,.1)]) for t in range(6)]
    return np.array([[sum(q[a]*sc*sc*zw[a][(s-sh)%6]*vw[a][(t-sh)%6] for a in range(5) for sh,sc in [(0,1),(1,.1)])/mass[s] for t in range(6)] for s in range(6)])
def library(K):
    L=[]
    for rr in itertools.product(range(K+1),repeat=P):
        rr=np.array(rr)
        if rr.max()==rr.min(): continue
        L.append((np.maximum(0,2*rr-np.roll(rr,1)), np.roll(rr,-1)-rr, [t for t in range(P) if rr[(t+1)%P]==0]))
    for x in r:
        for sh in range(P):
            rr=np.roll(np.array(x),sh); L.append((np.maximum(0,2*rr-np.roll(rr,1)),np.roll(rr,-1)-rr,[t for t in range(P) if rr[(t+1)%P]==0]))
    return L
class Matcher:
    def __init__(s,K):
        s.L=L=library(K); nL=len(L)
        s.iK={}; off=2*nL+1
        for k,(z,v,clip) in enumerate(L):
            for t in clip: s.iK[(k,t)]=off; off+=1
        s.nv=off; s.nL=nL
        # static part of rows (t,u): sum_k z_k(t)[lam v_k(u) - K_k(u)] ; mass part handled per b
        rows,cols,vals=[],[],[]
        for t in range(P):
            for u in range(P):
                i=t*P+u
                for k,(z,v,clip) in enumerate(L):
                    if z[t]==0: continue
                    if v[u]: rows.append(i);cols.append(k);vals.append(z[t]*v[u])
                    if (k,u) in s.iK: rows.append(i);cols.append(s.iK[(k,u)]);vals.append(-z[t])
        s.A0=sp.csr_matrix((vals,(rows,cols)),shape=(P*P,s.nv))
        # mass S_t = sum mu_k z_k(t) + pad : matrix Smat (P x nv)
        rows,cols,vals=[],[],[]
        for t in range(P):
            for k,(z,v,clip) in enumerate(L):
                if z[t]: rows.append(t);cols.append(nL+k);vals.append(z[t])
            rows.append(t);cols.append(2*nL);vals.append(1.)
        s.Sm=sp.csr_matrix((vals,(rows,cols)),shape=(P,s.nv))
    def residual(s,T,ret=False):
        # rows: A0 x - diag-expanded(S_t T_tu) = slack ; sum S = 1
        Srows=sp.vstack([s.Sm[t]*T[t,u] for t in range(P) for u in range(P)])
        A=(s.A0-Srows).tocsr()
        m=A.shape[0]
        Aeq=sp.hstack([A,sp.eye(m),-sp.eye(m)])
        Aeq=sp.vstack([Aeq,sp.hstack([sp.csr_matrix(s.Sm.sum(0)),sp.csr_matrix((1,2*m))])])
        beq=np.r_[np.zeros(m),1.]
        c=np.r_[np.zeros(s.nv),np.ones(2*m)]
        res=linprog(c,A_eq=Aeq,b_eq=beq,bounds=[(0,None)]*(s.nv+2*m),method='highs')
        return (res.fun,res) if ret else res.fun
def target(D,b):
    return np.array([[D[(u+1)%P,u]-D[(u+1)%P,t]+b[u]-b[t] for u in range(P)] for t in range(P)])
if __name__=='__main__':
    D=Dx(1e8); J=sum(D[(t+1)%P,t] for t in range(P)); print('witness J',J)
    M=Matcher(3); print('library',M.nL,'vars',M.nv)
    f=lambda b: M.residual(target(D,np.r_[0,b]))
    best=None
    rng=np.random.default_rng(0)
    for start in range(12):
        b0=rng.normal(size=P-1)*np.abs(D).max()
        o=minimize(f,b0,method='Nelder-Mead',options=dict(maxiter=400,xatol=1e-9,fatol=1e-12))
        print(f'start {start}: residual {o.fun:.4e}',flush=True)
        if best is None or o.fun<best.fun: best=o
    np.save('best_b.npy',best.x); print('best residual',best.fun,'scale of T',np.abs(target(D,np.r_[0,best.x])).max())
