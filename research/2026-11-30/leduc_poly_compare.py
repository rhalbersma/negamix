# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
@njit
def center(q,p):
 for j in range(N):
  if owner[j]<0:continue
  for a in range(3):
   m=0.
   for k in range(n[j]):m+=p[j,a,k]*q[j,a,k]
   for k in range(n[j]):q[j,a,k]-=m
 return q
@njit
def polynomial(p,r,av,lo,hi,mode):
 for t in range(lo,hi+1):
  q,reach=eval_tree(p)
  for j in range(N):
   if owner[j]<0:continue
   for a in range(3):
    for k in range(n[j]):av[j,a,k]+=t*reach[j,owner[j],a]*p[j,a,k]
  g=center(q,p);prev=g.copy();chosen=g.copy()
  for step in range(1,mode):
   pred=np.maximum(r+prev,0.)
   for j in range(N):
    if owner[j]>=0:rm(pred,pred,j)
   u=center(eval_tree(pred)[0],p)
   if step==1:chosen=u.copy()
   if mode==3 and step==2:chosen=u.copy()
   if mode==4 and step==3:chosen-=.5*(u-prev)
   prev=u
  for j in range(N):
   if owner[j]<0:continue
   for a in range(3):
    for k in range(n[j]):r[j,a,k]=max(0.,r[j,a,k]+chosen[j,a,k])
   rm(r,p,j)
if __name__=='__main__':
 p0=np.zeros((N,3,3));z=np.zeros_like(p0)
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 train(p0.copy(),z.copy(),z.copy(),1,1,0.);polynomial(p0.copy(),z.copy(),z.copy(),1,1,4);gap(p0)
 with open('/mnt/data/leduc_poly_compare.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','seat_evals','current_microBB','average_microBB','seconds','iterations'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for name,mode in [('alt',0),('sim',1),('force-response',2),('picard3',3),('poly4',4)]:
    p=pinit.copy();r=z.copy();av=z.copy()
    if seed:
     for j in range(N):
      if owner[j]>=0:r[j]=.1*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0.;cost=2*max(1,mode)
    for budget in [384,1536,6144,24576,98304]:
     t=budget//cost;start=time.perf_counter()
     if mode==0:train(p,r,av,last+1,t,0.)
     else:polynomial(p,r,av,last+1,t,mode)
     elapsed+=time.perf_counter()-start;last=t
     row=[seed,name,t*cost,gap(p),gap(average(av,p)),elapsed,t];w.writerow(row);print(row,flush=True)
