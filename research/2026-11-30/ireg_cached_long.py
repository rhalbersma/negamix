# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from ireg_cached import cached
from cfr_energy import N,owner,n,eval_tree,gap,run,average
p0=np.zeros((N,3,3));r0=p0.copy()
for j in range(N):
 if owner[j]>=0:p0[j,:,:n[j]]=1/n[j];r0[j,:,:n[j]]=.01
q0,_=eval_tree(p0);gap(p0);cached(r0.copy(),p0.copy(),p0*0,q0.copy(),1,1,1,2.);run(p0.copy(),p0*0,p0*0,p0*0,1,1,True)
with open('/mnt/data/ireg_cached_long.csv','w',buffering=1) as f:
 w=csv.writer(f);w.writerow(['mode','iterations','joint_evals','current_microBB','avg_microBB','norm','seconds'])
 for mode,b,name,cost,init in [(1,2.,'cached_jacobi_b2',1,1),(2,4.,'jacobi_b4',2,0),(3,1.,'alt_cfr+',2,0)]:
  p=p0.copy();r=r0.copy()*np.sqrt(b) if mode<3 else p0*0;av=p0*0;regsum=p0*0;q=q0.copy();last=0;elapsed=0
  for budget in range(1000,131001,1000):
   t=(budget-init)//cost;start=time.perf_counter()
   if mode<3:q=cached(r,p,av,q,last+1,t,mode,b)
   else:run(p,r,av,regsum,last+1,t,True)
   elapsed+=time.perf_counter()-start;last=t;row=[name,t,t*cost+init,gap(p),gap(average(av,p)),np.linalg.norm(r),elapsed];w.writerow(row)
   if budget%16000==0:print(row,flush=True)
