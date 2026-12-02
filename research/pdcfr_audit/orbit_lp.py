# SPDX-License-Identifier: BSL-1.0
# LP search for coupled periodic orbits (undiscounted limit map) with positive NashConv.
# Each player's row = nonneg combination of scalar base cycles r_k (period P), with energy weight lam_k
# (sum of c^2 over copies), mass weight mu_k (sum of c over copies) and aggregate clip debts K_k(t)>=0
# allowed where r_k(t+1)=0. A constant (never-clipped) padding coordinate fixes min_a cbar(a)=0.
# Given mass profiles S^x, S^y, all constraints are linear:
#   centering   N_tt = 0,   N_st = sum_k z_k(s)[lam_k v_k(t) - K_k(t)]
#   mass        sum_k mu_k z_k(t) + mu_pad = S_t
#   rectangular N^x_st/S^x_s + N^y_{t,s-1}/S^y_t - a_s + b_t = 0     (realizability by a matrix game, sec 6)
# Objective: maximize exposure  E = sum_i (1/P^2) sum_{s,t} sum_k z_k(s)K_k(t)/S_s  (= NC of cycle average)
# Normalization: sum lam + sum K <= 1 per player.
import numpy as np, itertools, scipy.sparse as sp
from scipy.optimize import linprog
def library(P,K):
    L=[]
    for r in itertools.product(range(K+1),repeat=P):
        r=np.array(r)
        if r.max()==r.min(): continue
        z=np.maximum(0,2*r-np.roll(r,1)); v=np.roll(r,-1)-r
        clip=[t for t in range(P) if r[(t+1)%P]==0]
        L.append((r,z,v,clip))
    return L
def solve(P,Kmax,Sx,Sy,verbose=True):
    L=library(P,Kmax); nL=len(L)
    # variable layout per player: lam[nL], mu[nL], mu_pad, Kdebt[list], then a[P], b[P] shared
    cols=[]; 
    def layout(off):
        idx={}
        idx['lam']=off; off+=nL; idx['mu']=off; off+=nL; idx['pad']=off; off+=1
        idx['K']={}
        for k,(r,z,v,clip) in enumerate(L):
            for t in clip: idx['K'][(k,t)]=off; off+=1
        return idx,off
    X,off=layout(0); Y,off=layout(off); ia=off; off+=P; ib=off; off+=P; nv=off
    rows=[];rhs=[];kind=[]   # equality rows as dict col->coef
    def Nrow(I,s,t,scale):   # coefficients of N_st * scale
        d={}
        for k,(r,z,v,clip) in enumerate(L):
            if z[s]==0: continue
            if v[t]!=0: d[I['lam']+k]=d.get(I['lam']+k,0)+z[s]*v[t]*scale
            if (k,t) in I['K']: d[I['K'][(k,t)]]=d.get(I['K'][(k,t)],0)-z[s]*scale
        return d
    eq=[];beq=[]
    for I,S in ((X,Sx),(Y,Sy)):
        for t in range(P): eq.append(Nrow(I,t,t,1.)); beq.append(0.)
        for t in range(P):
            d={I['mu']+k:float(L[k][1][t]) for k in range(nL) if L[k][1][t]}
            d[I['pad']]=1.; eq.append(d); beq.append(S[t])
    for s in range(P):
        for t in range(P):
            d=Nrow(X,s,t,1/Sx[s])
            for c,vv in Nrow(Y,t,(s-1)%P,1/Sy[t]).items(): d[c]=d.get(c,0)+vv
            d[ia+s]=d.get(ia+s,0)-1; d[ib+t]=d.get(ib+t,0)+1
            eq.append(d); beq.append(0.)
    def tomat(rs):
        r_,c_,v_=[],[],[]
        for i,d in enumerate(rs):
            for c,vv in d.items(): r_.append(i);c_.append(c);v_.append(vv)
        return sp.csr_matrix((v_,(r_,c_)),shape=(len(rs),nv))
    Aeq=tomat(eq)
    ub=[]; bub=[]
    for I in (X,Y):
        d={I['lam']+k:1. for k in range(nL)}
        for c in I['K'].values(): d[c]=1.
        ub.append(d); bub.append(1.)
        ub.append({I['pad']:-1.}); bub.append(-1e-6)
    Aub=tomat(ub)
    obj=np.zeros(nv)
    for I,S in ((X,Sx),(Y,Sy)):
        for (k,t),c in I['K'].items():
            obj[c]-=sum(L[k][1][s]/S[s] for s in range(P))/P**2
    bounds=[(0,None)]*(ia)+[(None,None)]*(2*P)
    res=linprog(obj,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs')
    return res,L,X,Y,ia,ib
if __name__=='__main__':
    P=6
    rng=np.random.default_rng(0)
    best=None
    profiles=[np.ones(P)]+[np.array([1,1,1,1,1,f]) for f in (0.2,0.1,0.02)]
    profiles+= [rng.uniform(0.01,1,P) for _ in range(6)]
    for Sx in profiles:
        for Sy in profiles:
            res,L,X,Y,ia,ib=solve(P,3,Sx,Sy)
            E=-res.fun if res.status==0 else None
            print(np.round(Sx,2),np.round(Sy,2),res.status,E)
