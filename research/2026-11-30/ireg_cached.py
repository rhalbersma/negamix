# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from numba import njit
from cfr_energy import N,owner,n,child,eval_tree,gap,run,average
from ireg_alternating import predict,correct,train
@njit
def cached(r,p,av,q,lo,hi,mode,b):
 h=np.zeros_like(r)
 for t in range(lo,hi+1):
  own=np.zeros((N,2,3));own[0,:,:]=1.
  for j in range(N):
   o=owner[j]
   if o>=0:
    for x in range(3):av[j,x,:]+=t*own[j,o,x]*p[j,x,:]
   for k in range(n[j]):
    c=child[j,k];own[c]=own[j]
    if o>=0:
     for x in range(3):own[c,o,x]*=p[j,x,k]
  first=t%2
  if mode==0:
   predict(r,h,p,q,first);m,_=eval_tree(p);predict(r,h,p,m,1-first);u,_=eval_tree(p)
  elif mode==1:
   predict(r,h,p,q,-1);u,_=eval_tree(p)
  else:
   q,_=eval_tree(p);predict(r,h,p,q,-1);u,_=eval_tree(p)
  correct(r,h,p,q,q+b*(u-q),-1);q=u
 return q
if __name__=='__main__':
 p0=np.zeros((N,3,3));r0=p0.copy()
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j];r0[j,:,:n[j]]=.01
 q0,_=eval_tree(p0);gap(p0);cached(r0.copy(),p0.copy(),p0*0,q0.copy(),1,1,0,1.);train(r0.copy(),p0.copy(),p0*0,1,1,2);run(p0.copy(),p0*0,p0*0,p0*0,1,1,True)
 with open('/mnt/data/ireg_cached.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['mode','iterations','joint_evals','current_microBB','avg_microBB','norm','seconds'])
  for mode,b,name,cost,init in [(0,1.,'cached_gs',2,1),(0,2.,'cached_gs_b2',2,1),(1,1.,'cached_jacobi',1,1),(1,2.,'cached_jacobi_b2',1,1),(2,1.,'jacobi',2,0),(2,4.,'jacobi_b4',2,0),(3,1.,'gs',3,0),(4,1.,'alt_cfr+',2,0)]:
   p=p0.copy();r=r0.copy()*np.sqrt(b) if mode<4 else p0*0;av=p0*0;regsum=p0*0;q=q0.copy();last=0;elapsed=0
   for budget in [16,64,256,1024,4096,16384]:
    t=(budget-init)//cost;start=time.perf_counter()
    if mode<3:q=cached(r,p,av,q,last+1,t,mode,b)
    elif mode==3:train(r,p,av,last+1,t,2)
    else:run(p,r,av,regsum,last+1,t,True)
    elapsed+=time.perf_counter()-start;last=t;row=[name,t,t*cost+init,gap(p),gap(average(av,p)),np.linalg.norm(r),elapsed];w.writerow(row);print(row,flush=True)
