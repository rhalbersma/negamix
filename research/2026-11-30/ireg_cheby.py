# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from numba import njit
from cfr_energy import N,owner,n,eval_tree,gap,rm
from ireg_alternating import predict
from ireg_cached import cached
@njit
def block(r,p,prev,lo,hi,scale,mu,adapt):
 h=np.zeros_like(r)
 for t in range(lo,hi+1):
  q,_=eval_tree(p);z=p.copy();predict(r,h,z,q,-1);u,_=eval_tree(z)
  for j in range(N):
   if owner[j]<0:continue
   for x in range(3):
    k=n[j];v=r[j,x,:k].copy();norm=np.linalg.norm(v);g=u[j,x,:k]-q[j,x,:k];d=g-np.dot(g,p[j,x,:k]);w=np.maximum(v+scale*d+mu*(v-prev[j,x,:k]),0.);nn=np.linalg.norm(w)
    if nn>0:
     w*=max(norm,nn)/nn if adapt else norm/nn
     r[j,x,:k]=w
    prev[j,x,:k]=v
   rm(r,p,j)
if __name__=='__main__':
 p0=np.zeros((N,3,3));r0=p0.copy()
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j];r0[j,:,:n[j]]=.01
 q,_=eval_tree(p0);gap(p0);block(r0.copy(),p0.copy(),r0.copy(),1,1,1.,.5,False);cached(r0.copy(),p0.copy(),p0*0,q.copy(),1,1,1,2.)
 with open('/mnt/data/ireg_cheby.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['warm_evals','step','momentum','adaptive_norm','total_evals','gap_microBB','norm','seconds'])
  for warm in [0,4096,32768]:
   r=r0.copy()*np.sqrt(2);p=p0.copy();av=p0*0;start=time.perf_counter()
   if warm:cached(r,p,av,q.copy(),1,warm-1,1,2.)
   elapsed=time.perf_counter()-start;print('warm',warm,gap(p),flush=True)
   for scale,mu,adapt in [(1.,0.,False),(2.,0.,False),(2.,.9,False),(3.5,.9,False),(2.,.98,False),(2.,.9,True)]:
    R=r.copy();P=p.copy();prev=R.copy();last=0;clock=elapsed
    for t in [0,64,256,1024,4096]:
     start=time.perf_counter();block(R,P,prev,last+1,t,scale,mu,adapt);clock+=time.perf_counter()-start;last=t;row=[warm,scale,mu,adapt,warm+2*t,gap(P),np.linalg.norm(R),clock];w.writerow(row);print(row,flush=True)
