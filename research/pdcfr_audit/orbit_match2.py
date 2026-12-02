# SPDX-License-Identifier: BSL-1.0
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import orbit_match as OM
P=6
def residual(M,T,delta,ret=False):
    Srows=sp.vstack([M.Sm[t]*T[t,u] for t in range(P) for u in range(P)])
    A=(M.A0-Srows).tocsr(); m=A.shape[0]
    Aeq=sp.vstack([sp.hstack([A,sp.eye(m),-sp.eye(m)]),
                   sp.hstack([sp.csr_matrix(M.Sm.sum(0)),sp.csr_matrix((1,2*m))])])
    beq=np.r_[np.zeros(m),1.]
    Aub=sp.hstack([-M.Sm,sp.csr_matrix((P,2*m))]); bub=-delta*np.ones(P)   # S_t >= delta
    c=np.r_[np.zeros(M.nv),np.ones(2*m)]
    res=linprog(c,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=[(0,None)]*(M.nv+2*m),method='highs')
    return (res.fun,res) if ret else res.fun
if __name__=='__main__':
    D=OM.Dx(1e8); M=OM.Matcher(3)
    rng=np.random.default_rng(0)
    b=np.r_[0,rng.normal(size=P-1)*np.abs(D).max()]
    for delta in (0,1e-4,1e-3,1e-2,0.05,1/6*0.99):
        f,res=residual(M,OM.target(D,b),delta,True)
        x=res.x; S=(M.Sm@x[:M.nv])
        print(f'delta={delta:.4f} residual={f:.3e}  S={np.round(S,4)} sum lam={x[:M.nL].sum():.3f}')
