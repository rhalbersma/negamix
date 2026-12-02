# SPDX-License-Identifier: BSL-1.0
# L1 / L2 mass profiles and Nash-gap bookkeeping for a column-generation solution.
import numpy as np, sys, json, colgen as C
def profile(M):
    sol,pad=M.solution(); L=M.lib
    S=np.full(C.P,pad); Q=np.zeros(C.P); debt=0.; nlam=nmu=ndebt=0
    for (typ,k,u),x in sol:
        z=L.Z[k].astype(float)
        if typ=='lam': S+=M.eps*x*z; Q+=x*z*z; nlam+=1
        elif typ=='mu': S+=x*z; nmu+=1
        else: S+=x*z/M.kappa; debt+=x; ndebt+=1
    return dict(L1=(S/S.max()).round(4).tolist(), L2=(np.sqrt(Q)/np.sqrt(Q).max()).round(4).tolist() if Q.max()>0 else None,
                pad_mass=pad, columns=dict(lam=nlam,mu=nmu,debt=ndebt), total_debt=debt, residual=M.res.fun)
if __name__=='__main__':
    K=int(sys.argv[1]); b=np.array(json.loads(sys.argv[2])) if len(sys.argv)>2 else np.zeros(5)
    D=C.witness_D(1e8); J=sum(D[(t+1)%6,t] for t in range(6))
    M=C.Master(C.Library(K),C.target(D,np.r_[0,b])); M.run(maxit=60)
    out=profile(M); out['J']=J; out['NC_if_exact']=-J/6
    for k,v in out.items(): print(k,':',v)
