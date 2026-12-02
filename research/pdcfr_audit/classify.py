# SPDX-License-Identifier: BSL-1.0
import numpy as np, itertools, math, sys
def energies(P,K):
    grid=np.array(list(itertools.product(range(K+1),repeat=P)),dtype=np.int64)
    r=grid; rp=np.roll(r,1,axis=1); rn=np.roll(r,-1,axis=1)
    v=rn-r; z=np.maximum(0,2*r-rp)
    E=(v*z).sum(1); Enext=(v*np.roll(z,-1,axis=1)).sum(1)
    return r,E,Enext
def canon(row):
    g=math.gcd(*[int(x) for x in row]) or 1
    row=tuple(int(x)//g for x in row)
    return min(row[i:]+row[:i] for i in range(len(row)))
for P,K in [(2,40),(3,40),(4,30),(5,20),(6,12)]:
    r,E,En=energies(P,K)
    nonconst=r.max(1)>r.min(1)
    neg=nonconst&(E<0); zero=nonconst&(E==0)
    cz=sorted({canon(x) for x in r[zero]}); cn=sorted({canon(x) for x in r[neg]})
    print(f"P={P} K={K}: E<0 classes {len(cn)} {cn[:8]}  E=0 classes {len(cz)} {cz[:10]}")
print('--- E>=0 nonconstant classes')
for P,K in [(2,60),(3,40),(4,30),(5,24),(6,12)]:
    r,E,En=energies(P,K)
    nonconst=r.max(1)>r.min(1)
    pos=nonconst&(E>0)
    print(P,K,'E>0:',len({canon(x) for x in r[pos]}),
          ' max E/sum v^2 =', max([0]+[ (E[i]/((np.roll(r[i],-1)-r[i])**2).sum()) for i in np.where(nonconst)[0][:200000]]))
