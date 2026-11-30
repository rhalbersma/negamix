# SPDX-License-Identifier: BSL-1.0
from cfr_energy import *
@njit
def train(p,r,av,lo,hi,lam):
 for t in range(lo,hi+1):
  for seat in range(2):
   q,reach=eval_tree(p)
   for j in range(N):
    if owner[j]!=seat:continue
    for a in range(3):
     mean=0.
     for k in range(n[j]):mean+=p[j,a,k]*q[j,a,k]
     s=0.
     for k in range(n[j]):
      av[j,a,k]+=t*reach[j,seat,a]*p[j,a,k]
      g=q[j,a,k]-mean
      r[j,a,k]=max(0.,r[j,a,k]+g)
      p[j,a,k]=max(0.,r[j,a,k]+lam*g);s+=p[j,a,k]
     for k in range(n[j]):p[j,a,k]=p[j,a,k]/s if s>0 else 1/n[j]
if __name__=='__main__':
 p0=np.zeros((N,3,3))
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 z=np.zeros_like(p0);train(p0.copy(),z.copy(),z.copy(),1,1,1.);gap(p0)
 with open('/mnt/data/leduc_optimism.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','initial_norm','lambda','iterations','seat_traversals','current_microBB','avg_microBB','seconds','norm'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for lam in [0.,1.,.5,2.]:
    p=pinit.copy();r=z.copy();av=z.copy();norm=.1 if seed else 0.
    if norm:
     for j in range(N):
      if owner[j]>=0:r[j]=norm*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0
    for t in [64,256,1024,4096,16384]:
     start=time.perf_counter();train(p,r,av,last+1,t,lam);elapsed+=time.perf_counter()-start;last=t
     row=[seed,norm,lam,t,2*t,gap(p),gap(average(av,p)),elapsed,np.linalg.norm(r)];w.writerow(row);print(row,flush=True)
