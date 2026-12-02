# SPDX-License-Identifier: BSL-1.0
"""Column-generation search for a coupled period-6 orbit of undiscounted alternating PRM+.

x-orbit: fixed six-phase witness (sec 5), replication N.  Realizability (sec 6) forces
  D^y_{tu} = T_tu(b) = D^x_{u+1,u} - D^x_{u+1,t} + b_u - b_t.
y-row = nonneg combination of scalar accumulator cycles (replication cone):
  lambda-col (cycle k): energy lam, with attached mass eps*lam   [copy constraint mu >= eps*lam;
                        exact copy constraint mu^2 >= lam is then met by rescaling x, see note]
  mu-col     (cycle k): extra mass, no energy (many tiny copies; limit object)
  debt-col   (k,u)    : unit debt at clip phase u (r_{u+1}=0), carrying mass 1/kappa of copies of k
  pad                 : constant accumulator, g=0, never clipped => debt-free action, m_y = 0
Rows R_tu: N^y_tu - S^y_t T_tu = 0 (36, includes centering t=u since T_tt=0); sum_t S^y_t = 1.
Phase-1: minimise L1 residual. Feasible residual 0 => orbit with NashConv = -J/P > 0 (m_x=m_y=0).
"""
import numpy as np, itertools, scipy.sparse as sp
from scipy.optimize import linprog
P=6
W_r=[[3,0,2,5,6,6],[3,2,3,5,6,6],[5,5,6,6,5,5],[6,6,5,3,0,3],[6,6,6,3,0,3]]
W_q=[50,47,83,77,20]

def zv(R):
    R=np.asarray(R,dtype=np.int64)
    return np.maximum(0,2*R-np.roll(R,1,axis=-1)), np.roll(R,-1,axis=-1)-R

def witness_D(N):
    z,v=zv(W_r)
    mass=np.array([sum(np.sqrt(W_q[a])*sc*(np.sqrt(N) if a==0 else 1)*z[a][(t-sh)%P]
                   for a in range(5) for sh,sc in [(0,1),(1,.1)]) for t in range(P)])
    D=np.array([[sum(W_q[a]*sc*sc*z[a][(s-sh)%P]*v[a][(t-sh)%P] for a in range(5) for sh,sc in [(0,1),(1,.1)])
                 /mass[s] for t in range(P)] for s in range(P)])
    return D

def target(D,b):
    b=np.asarray(b)
    return np.array([[D[(u+1)%P,u]-D[(u+1)%P,t]+b[u]-b[t] for u in range(P)] for t in range(P)])

class Library:
    def __init__(s,K):
        R=np.array(list(itertools.product(range(K+1),repeat=P)),dtype=np.int64)
        R=R[R.max(1)>R.min(1)]
        s.R=R; s.Z,s.V=zv(R); s.clip=(np.roll(R,-1,axis=1)==0)   # clip[k,u]: r_{u+1}=0

class Master:
    def __init__(s,lib,T,eps=1e-4,kappa=1e3,pad_min=1e-6):
        s.lib,s.T,s.eps,s.kappa,s.pad_min=lib,T,eps,kappa,pad_min
        s.cols=[]   # (type,k,u)
        s.colset=set()
    def coldata(s,c):
        typ,k,u=c; z=s.lib.Z[k].astype(float); v=s.lib.V[k].astype(float); T=s.T
        if typ=='lam':
            a=np.outer(z,v)-s.eps*z[:,None]*T; e=s.eps*z.sum()
        elif typ=='mu':
            a=-z[:,None]*T; e=z.sum()
        else:  # debt at phase u
            a=np.zeros((P,P)); a[:,u]=-z; a+=-(z[:,None]*T)/s.kappa; e=z.sum()/s.kappa
        return a.ravel(),e
    def solve(s):
        m=P*P; ncol=len(s.cols)+1
        A=np.zeros((m,ncol)); E=np.zeros(ncol)
        for j,c in enumerate(s.cols): A[:,j],E[j]=s.coldata(c)
        A[:,-1]=(-s.T).ravel(); E[-1]=P          # pad: z=1 constant
        Aeq=np.block([[A,np.eye(m),-np.eye(m)],[E[None,:],np.zeros((1,2*m))]])
        beq=np.r_[np.zeros(m),1.]
        c=np.r_[np.zeros(ncol),np.ones(2*m)]
        bounds=[(0,None)]*(ncol-1)+[(s.pad_min,None)]+[(0,None)]*(2*m)
        res=linprog(c,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs')
        s.res=res; s.ncol=ncol
        return res
    def price(s,top=150):
        y=s.res.eqlin.marginals; Y=y[:P*P].reshape(P,P); eta=y[-1]
        L=s.lib; Z=L.Z.astype(float); V=L.V.astype(float); T=s.T
        w=(Y*T).sum(1)                          # w_t = sum_u Y_tu T_tu
        # reduced cost = -(y.a) - eta*e
        zv_term=(Z*(V@Y.T)).sum(1)              # sum_t z_t sum_u Y_tu v_u
        rc_lam=-(zv_term-s.eps*(Z@w))-eta*s.eps*Z.sum(1)
        rc_mu=(Z@w)-eta*Z.sum(1)
        rc_debt=(Z@Y)+(Z@w)[:,None]/s.kappa-eta*Z.sum(1)[:,None]/s.kappa   # [k,u]
        rc_debt=np.where(L.clip,rc_debt,np.inf)
        new=[]
        for name,rc in (('lam',rc_lam),('mu',rc_mu)):
            idx=np.argsort(rc)[:top]
            new+=[(name,int(k),-1) for k in idx if rc[k]<-1e-9]
        flat=np.argsort(rc_debt,axis=None)[:top]
        for f in flat:
            k,u=divmod(int(f),P)
            if rc_debt[k,u]<-1e-9: new.append(('debt',k,u))
        added=[c for c in new if c not in s.colset]
        for c in added: s.cols.append(c); s.colset.add(c)
        return len(added)
    def run(s,maxit=25,verbose=False):
        for it in range(maxit):
            res=s.solve()
            if res.status!=0: return np.inf
            if res.fun<1e-10: return res.fun
            if s.price()==0: return res.fun
            if verbose: print(it,res.fun,len(s.cols))
        return s.solve().fun
    def solution(s):
        x=s.res.x[:s.ncol]
        out=[]
        for j,c in enumerate(s.cols):
            if x[j]>1e-12: out.append((c,x[j]))
        return out,x[-1]
