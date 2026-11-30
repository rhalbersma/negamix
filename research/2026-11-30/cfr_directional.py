# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from order_comparison import rm,center,kj,qvalues,gap
GAMES=[('MP',np.array([[1.,-1.],[-1.,1.]])),('RPS',np.array([[0.,-1.,1.],[1.,0.,-1.],[-1.,1.,0.]])),('RPS*',np.array([[0.,-1.,2.],[1.,0.,-2.],[-2.,2.,0.]])),('Kuhn',None)]
def run():
 rows=[]
 for name,A in GAMES:
  k=A is None
  Q=(lambda p:qvalues(p[:,1])) if k else (lambda p:np.array([A@p[1],-A.T@p[0]]))
  J=kj if k else (lambda p,d:Q(d))
  E=(lambda p:gap(p[:,1])/1e6) if k else (lambda p:.5*((A@p[1]).max()-(p[0]@A).min()))
  n=6 if k else 1
  for seed in [42,43,44]:
   rng=np.random.default_rng(seed);p0=rng.uniform(.25,1.,size=(12,2) if k else (2,len(A)));p0/=p0.sum(1,keepdims=True)
   E(p0);Q(p0)
   for mode in ['CFR+','predict-FD','predict-JVP','optimistic-alt','secant-alt']:
    p=p0.copy();r=.1*p/np.linalg.norm(p,axis=1,keepdims=True);s=np.zeros_like(p);w=np.zeros((len(p),1));old=np.zeros_like(r);start=time.perf_counter()
    for t in range(1,4097):
     reach=np.ones_like(w)
     if k:reach[3:6,0]=p[:3,0]
     s+=t*reach*p;w+=t*reach
     if mode in ('predict-FD','predict-JVP'):
      q=Q(p);pred=rm(r+center(q,p));u=Q(pred) if mode=='predict-FD' else q+J(p,pred-p)
      r=np.maximum(r+center(u,pred),0);p=rm(r)
     else:
      for sl in [slice(0,n),slice(n,2*n)]:
       q=Q(p);g=center(q,p)[sl]
       r[sl]=np.maximum(r[sl]+g,0)
       if mode=='CFR+':p[sl]=rm(r[sl])
       else:
        pred=g if mode=='optimistic-alt' else g-old[sl]
        p[sl]=rm(r[sl]+pred);old[sl]=g
     if t in [64,256,1024,4096]:rows.append((name,seed,mode,2*t,E(p),E(s/w),time.perf_counter()-start))
   print(name,seed,flush=True)
 with open('/mnt/data/cfr_directional.csv','w') as f:
  w=csv.writer(f);w.writerow(['game','seed','mode','work_units','current_gap','average_gap','seconds']);w.writerows(rows)
if __name__=='__main__':run()
