# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from numba import njit
from cfr_energy import N,owner,n,eval_tree,gap,run,average
from ireg_alternating import predict,correct
from ireg_cached import cached
mask=np.broadcast_to((owner[:,None,None]>=0)&(np.arange(3)[None,None,:]<n[:,None,None]),(N,3,3)).copy()
@njit
def mapping(p,norm):
 r=np.zeros_like(p)
 for j in range(N):
  if owner[j]>=0:
   for a in range(3):
    z=p[j,a,:n[j]];r[j,a,:n[j]]=z*(norm[j,a]/np.sqrt(np.dot(z,z)))
 h=np.zeros_like(r);z=p.copy();q,_=eval_tree(p);predict(r,h,z,q,-1);u,_=eval_tree(z);correct(r,h,z,q,u,-1)
 return z,np.sqrt(np.sum(r*r,axis=2))
@njit
def project(p):
 z=p.copy()
 for j in range(N):
  if owner[j]>=0:
   k=n[j]
   for a in range(3):
    v=z[j,a,:k];s=np.sort(v)[::-1];c=0.;th=0.
    for i in range(k):
     c+=s[i];th=(c-1)/(i+1)
     if i==k-1 or s[i+1]<=th:break
    z[j,a,:k]=np.maximum(v-th,0.)
 return z
def aa(p0,norm0,depth,adapt,checkpoints):
 p=p0.copy();norm=norm0.copy();xs=[];fs=[];count=0;elapsed=0.;restarts=0;prior=None;trial=False;fallback=None
 for target in checkpoints:
  while count+2<=target:
   start=time.perf_counter();z,newnorm=mapping(p,norm);count+=2;f=(z-p)[mask];fn=np.linalg.norm(f)
   if trial and fn>2*prior:
    p=fallback;xs=[];fs=[];trial=False;restarts+=1;elapsed+=time.perf_counter()-start;continue
   if adapt:norm=newnorm
   if depth:
    xs.append(z[mask].copy());fs.append(f.copy());xs=xs[-(depth+1):];fs=fs[-(depth+1):]
    if len(fs)>1:
     F=np.column_stack(fs);M=F.T@F;reg=max(np.trace(M)*1e-10,1e-30);M.flat[::len(fs)+1]+=reg
     try:
      c=np.linalg.solve(M,np.ones(len(fs)));c/=c.sum()
      if np.linalg.norm(c,1)>100:raise np.linalg.LinAlgError()
      cand=z.copy();cand[mask]=np.column_stack(xs)@c;candidate=project(cand);fallback=z;prior=fn;p=candidate;trial=True
     except np.linalg.LinAlgError:
      p=z;xs=[];fs=[];trial=False;restarts+=1
    else:p=z;trial=False
   else:p=z;trial=False
   elapsed+=time.perf_counter()-start
  yield count,gap(p),elapsed,restarts,float(np.linalg.norm(norm))
if __name__=='__main__':
 p0=np.zeros((N,3,3));r0=p0.copy()
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j];r0[j,:,:n[j]]=.01
 q,_=eval_tree(p0);gap(p0);mapping(p0,np.sqrt(np.sum(r0*r0,axis=2)));project(p0);cached(r0.copy(),p0.copy(),p0*0,q.copy(),1,1,1,2.);run(p0.copy(),p0*0,p0*0,p0*0,1,1,True)
 with open('/mnt/data/ireg_anderson.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['warm_evals','method','joint_evals','microBB','training_seconds','restarts','norm'])
  P=p0.copy();R=p0*0;av=R.copy();regsum=R.copy();last=0;clock=0
  for budget in [64,256,1024,4096,8192,16384,32768,40960]:
   t=budget//2;st=time.perf_counter();run(P,R,av,regsum,last+1,t,True);clock+=time.perf_counter()-st;last=t;row=[0,'CFR+ avg',budget,gap(average(av,P)),clock,0,np.linalg.norm(R)];w.writerow(row);print(row,flush=True)
  for warm in [0,4096,32768]:
   P=p0.copy();R=r0.copy()*np.sqrt(2);av=p0*0;st=time.perf_counter()
   if warm:cached(R,P,av,q.copy(),1,warm-1,1,2.)
   warmclock=time.perf_counter()-st;norm=np.sqrt(np.sum(R*R,axis=2));print('warm',warm,gap(P),flush=True)
   for depth,adapt in ([(0,True),(8,True),(16,True)] if warm==0 else [(0,False),(8,False),(16,False),(32,False),(16,True)]):
    name=f'AA{depth}-'+('adaptive' if adapt else 'frozen')
    for cost,e,sec,restarts,nn in aa(P,norm,depth,adapt,[64,256,1024,4096,8192]):
     row=[warm,name,cost+warm,e,sec+warmclock,restarts,nn];w.writerow(row);print(row,flush=True)
