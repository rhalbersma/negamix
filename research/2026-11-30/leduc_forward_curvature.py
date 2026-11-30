# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
@njit
def sweep(p,r,av,t,reverse,sign,accumulate):
 for s in range(2):
  seat=1-s if reverse else s
  q,reach=eval_tree(p)
  for j in range(N):
   if owner[j]!=seat:continue
   for a in range(3):
    m=0.
    for k in range(n[j]):m+=p[j,a,k]*q[j,a,k]
    for k in range(n[j]):
     if accumulate:av[j,a,k]+=t*reach[j,seat,a]*p[j,a,k]
     r[j,a,k]=max(0.,r[j,a,k]+sign*(q[j,a,k]-m))
   rm(r,p,j)
@njit
def corrected(p,r,av,lo,hi,beta,warm):
 for t in range(lo,hi+1):
  if t<=warm:
   sweep(p,r,av,t,False,1.,True);continue
  old=r.copy(); back=r.copy(); pb=p.copy()
  sweep(p,r,av,t,False,1.,True)
  back=r.copy(); pb=p.copy()
  sweep(pb,back,av,t,False,1.,False)
  for j in range(N):
   if owner[j]<0:continue
   for a in range(3):
    for k in range(n[j]):r[j,a,k]=max(0.,r[j,a,k]+beta*(back[j,a,k]-2*r[j,a,k]+old[j,a,k]))
   rm(r,p,j)
if __name__=='__main__':
 p0=np.zeros((N,3,3));z=np.zeros_like(p0)
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 train(p0.copy(),z.copy(),z.copy(),1,1,0.);corrected(p0.copy(),z.copy(),z.copy(),1,1,.25,0);gap(p0)
 with open('/mnt/data/leduc_forward_curvature.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','seat_evals','current_microBB','average_microBB','seconds'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for name,beta,warm in [('alt',0.,0),('optimistic',.5,0),('forward025',.25,0),('forward05',.5,0),('warm256',.25,256)]:
    p=pinit.copy();r=z.copy();av=z.copy()
    if seed:
     for j in range(N):
      if owner[j]>=0:r[j]=.1*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0.
    for budget in [512,2048,8192,32768,131072]:
     t=budget//2 if name in ('alt','optimistic') else (budget//2 if budget<=2*warm else warm+(budget-2*warm)//4)
     start=time.perf_counter()
     if name in ('alt','optimistic'):train(p,r,av,last+1,t,beta)
     else:corrected(p,r,av,last+1,t,beta,warm)
     elapsed+=time.perf_counter()-start;last=t
     row=[seed,name,budget,gap(p),gap(average(av,p)),elapsed];w.writerow(row);print(row,flush=True)
