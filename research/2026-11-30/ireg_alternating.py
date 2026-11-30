# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from numba import njit
from cfr_energy import N,owner,n,eval_tree,gap,run,average,rm
@njit
def predict(r,h,p,qq,seat):
 for j in range(N):
  if owner[j]<0 or (seat>=0 and owner[j]!=seat):continue
  for x in range(3):
   k=n[j];v=r[j,x,:k]+qq[j,x,:k];d=v-np.max(v);nn=np.sum(r[j,x,:k]**2)
   ds=np.sort(d)[::-1];s=0.;ss=0.;a=0.
   for i in range(k):
    s+=ds[i];ss+=ds[i]**2;cnt=i+1
    a=(-s+np.sqrt(max(0.,s*s+cnt*(nn-ss))))/cnt
    if i==k-1 or ds[i+1]+a<=0:break
   h[j,x,:k]=d+a
   z=np.maximum(d+a,0.);sm=z.sum();p[j,x,:k]=z/sm if sm>0 else np.ones(k)/k
@njit
def correct(r,h,p,base,qq,seat):
 for j in range(N):
  if owner[j]<0 or (seat>=0 and owner[j]!=seat):continue
  for x in range(3):
   k=n[j];g=qq[j,x,:k]-base[j,x,:k];r[j,x,:k]=np.maximum(h[j,x,:k]+g-np.dot(g,p[j,x,:k]),0.)
  rm(r,p,j)
@njit
def train(r,p,av,lo,hi,mode):
 h=np.zeros_like(r)
 for t in range(lo,hi+1):
  q,reach=eval_tree(p)
  for j in range(N):
   if owner[j]>=0:
    for x in range(3):av[j,x,:]+=t*reach[j,owner[j],x]*p[j,x,:]
  if mode==0:
   predict(r,h,p,q,-1);u,_=eval_tree(p);correct(r,h,p,q,u,-1)
  elif mode==1:
   predict(r,h,p,q,0);u,_=eval_tree(p);correct(r,h,p,q,u,0);q,_=eval_tree(p);predict(r,h,p,q,1);u,_=eval_tree(p);correct(r,h,p,q,u,1)
  else:
   first=t%2;predict(r,h,p,q,first);m,_=eval_tree(p);predict(r,h,p,m,1-first);u,_=eval_tree(p);correct(r,h,p,q,u,-1)
if __name__=='__main__':
 p0=np.zeros((N,3,3));r0=p0.copy()
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j];r0[j,:,:n[j]]=.01
 for mode in range(3):train(r0.copy(),p0.copy(),p0*0,1,1,mode)
 run(p0.copy(),p0*0,p0*0,p0*0,1,1,True);gap(p0)
 with open('/mnt/data/ireg_alternating.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['mode','iterations','joint_evals','current_microBB','avg_microBB','norm','seconds'])
  for mode,name,cost in [(0,'jacobi_ireg',2),(1,'coordinate_ireg',4),(2,'gs_predict_ireg',3),(3,'alt_cfr+',2),(4,'sim_cfr+',1)]:
   p=p0.copy();r=r0.copy() if mode<3 else p0*0;av=p0*0;regsum=p0*0;last=0;elapsed=0
   for budget in [16,64,256,1024,4096,16384]:
    t=budget//cost;start=time.perf_counter()
    if mode<3:train(r,p,av,last+1,t,mode)
    else:run(p,r,av,regsum,last+1,t,mode==3)
    elapsed+=time.perf_counter()-start;last=t;row=[name,t,t*cost,gap(p),gap(average(av,p)),np.linalg.norm(r),elapsed];w.writerow(row);print(row,flush=True)
