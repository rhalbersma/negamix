# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
if __name__=='__main__':
 p0=np.zeros((N,3,3))
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 z=np.zeros_like(p0);train(p0.copy(),z.copy(),z.copy(),1,1,1.);gap(p0)
 with open('/mnt/data/leduc_optimism_switch.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','switch','lambda','iterations','seat_traversals','current_microBB','avg_microBB','seconds','norm'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for sw,lam in [(0,0.),(0,.5),(0,1.),(256,.25),(256,.5),(1024,.25),(1024,.5),(4096,.5)]:
    p=pinit.copy();r=z.copy();av=z.copy();norm=.1 if seed else 0.
    if norm:
     for j in range(N):
      if owner[j]>=0:r[j]=norm*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0
    for t in [64,256,1024,4096,8192,16384,32768]:
     start=time.perf_counter()
     if last<sw:train(p,r,av,last+1,min(t,sw),0.)
     if t>sw:train(p,r,av,max(last,sw)+1,t,lam)
     elapsed+=time.perf_counter()-start;last=t
     row=[seed,sw,lam,t,2*t,gap(p),gap(average(av,p)),elapsed,np.linalg.norm(r)];w.writerow(row)
