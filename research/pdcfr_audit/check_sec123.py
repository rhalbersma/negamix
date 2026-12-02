# SPDX-License-Identifier: BSL-1.0
import numpy as np, sys
sys.path.insert(0,'.')
from pdcfr_sim import *
rng=np.random.default_rng(1)
worst={}
def upd(k,v): worst[k]=max(worst.get(k,-np.inf),v)
for trial in range(40):
    n,m=rng.integers(2,16,2)
    M=rng.normal(size=(n,m))
    if trial%4==0: M=np.round(M*2)  # degenerate ties
    T=400
    X,Y,xs,ys=run(M,T)
    for S in (X,Y):
        G=max(np.linalg.norm(e['g']) for e in S.log)
        for e in S.log:
            t=e['t']; g,b,R,k,Z,Zn,d=e['g'],e['b'],e['R'],e['k'],e['Z'],e['Zn'],e['d']
            upd('R bound', np.linalg.norm(R)-G*np.sqrt(3*t))
            upd('ledger g=R-b-k', np.abs(g-(R-b-k)).max())
            upd('Zn=[db+(1+d)g]', np.abs(Zn-np.maximum(0,d*b+(1+d)*g)).max())
            if Z is None: continue
            V=Z-b; Vn=Zn-d*R; s=Z.sum(); sn=Zn.sum()
            upd('|V|<=G', np.linalg.norm(V)-G)
            lhs=2*(1+d)*(Zn@g)
            rhs=np.sum((Zn-d*b)**2)-d*d*np.sum(V**2)+np.sum((Zn-d*Z)**2)
            upd('sec3 main ineq (rhs-lhs)', rhs-lhs)
            upd('coord |Zn-db|>=(1+d)|Vn|', ((1+d)*np.abs(Vn)-np.abs(Zn-d*b)).max())
            kap=e['dprev']/(1+e['dprev'])
            upd('b>=kappa Z', (kap*Z-b).max())
            upd('b<=(bprev+Z)/2 surrogate', 0)
            if s>0:
                upd('<Z,Zn> >= d kap |Z|^2', d*kap*Z@Z-Z@Zn)
                nn=(Z>0).sum()
                upd('ratio bound', 2*d*kap/(1+np.sqrt(nn))*s-sn)
            H=np.maximum(0,d*Z+g)
            upd('<g,H> >= 0', -(g@H))
print('\n'.join(f'{k:32s} {v:+.3e}' for k,v in worst.items()))
