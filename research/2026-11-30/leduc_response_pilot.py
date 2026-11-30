# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
@njit
def response(p,r,av,lo,hi,mode):
 for t in range(lo,hi+1):
  q,reach=eval_tree(p); pred=r.copy()
  for j in range(N):
   if owner[j]<0:continue
   for a in range(3):
    m=0.
    for k in range(n[j]):m+=p[j,a,k]*q[j,a,k]
    for k in range(n[j]):
     av[j,a,k]+=t*reach[j,owner[j],a]*p[j,a,k]
     pred[j,a,k]=max(0.,r[j,a,k]+q[j,a,k]-m)
   rm(pred,pred,j)
  dq=eval_tree(pred)[0]-q
  for j in range(N):
   if owner[j]<0:continue
   for a in range(3):
    m=0.;dm=0.
    for k in range(n[j]):m+=p[j,a,k]*q[j,a,k];dm+=p[j,a,k]*dq[j,a,k]
    for k in range(n[j]):
     g=q[j,a,k]-m;h=dq[j,a,k]-dm
     base=g if mode==0 else (g if mode==2 and (p[j,a,k]==0 or pred[j,a,k]==0) else 0.)
     r[j,a,k]=max(0.,r[j,a,k]+base+h)
   rm(r,p,j)
if __name__=='__main__':
 p0=np.zeros((N,3,3));z=np.zeros_like(p0)
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 train(p0.copy(),z.copy(),z.copy(),1,1,0.);response(p0.copy(),z.copy(),z.copy(),1,1,0);gap(p0)
 with open('/mnt/data/leduc_response_pilot.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','tree_passes','current_microBB','average_microBB','seconds'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for name,mode in [('CFR+',-1),('force+response',0),('response-only',1),('support-force+response',2)]:
    p=pinit.copy();r=z.copy();av=z.copy()
    if seed:
     for j in range(N):
      if owner[j]>=0:r[j]=.1*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0.
    for t in [64,256,1024,4096,16384]:
     start=time.perf_counter()
     if mode<0:train(p,r,av,last+1,t,0.)
     else:response(p,r,av,last+1,t,mode)
     elapsed+=time.perf_counter()-start;last=t
     row=[seed,name,2*t,gap(p),gap(average(av,p)),elapsed];w.writerow(row);print(row,flush=True)
