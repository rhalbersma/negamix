# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
@njit
def sweep(p,r,av,t,seat,mode,cap):
 reach=np.zeros((N,2,3));reach[0,:,:]=1.;v=np.zeros((N,3,3))
 for j in range(N):
  o=owner[j]
  for k in range(n[j]):
   c=child[j,k];reach[c]=reach[j]
   if o>=0:
    for a in range(3):reach[c,o,a]*=p[j,a,k]
 for j in range(N-1,-1,-1):
  o=owner[j]
  if o==-1:v[j]=pay[j];continue
  if o==-2:
   for a in range(3):
    for b in range(3):
     for k in range(3):v[j,a,b]+=chance[a,b,k]*v[child[j,k],a,b]
   continue
  old=p[j].copy()
  if o==seat:
   for x in range(3):
    q=np.zeros(3)
    for y in range(3):
     a=x if seat==0 else y;b=y if seat==0 else x
     w=private[a,b]*reach[j,1-seat,y]*(chance[a,b,board[j]] if board[j]>=0 else 1.)*(1 if seat==0 else -1)
     for k in range(n[j]):q[k]+=w*v[child[j,k],a,b]
    mean=0.
    for k in range(n[j]):mean+=old[x,k]*q[k]
    gg=0.;rr=0.
    for k in range(n[j]):
     gg+=(q[k]-mean)**2;rr+=r[j,x,k]**2
    lam=cap/(1+np.sqrt(gg/(rr+1e-30)))**2
    total=0.
    for k in range(n[j]):
     av[j,x,k]+=t*reach[j,seat,x]*old[x,k]
     r[j,x,k]=max(0.,r[j,x,k]+q[k]-mean)
     p[j,x,k]=max(0.,r[j,x,k]+lam*(q[k]-mean));total+=p[j,x,k]
    for k in range(n[j]):p[j,x,k]=p[j,x,k]/total if total>0 else 1/n[j]
  for a in range(3):
   for b in range(3):
    x=a if o==0 else b
    for k in range(n[j]):v[j,a,b]+=(p[j,x,k] if mode else old[x,k])*v[child[j,k],a,b]
@njit
def run_depth(p,r,av,lo,hi,mode,cap):
 for t in range(lo,hi+1):
  for seat in range(2):sweep(p,r,av,t,seat,mode,cap)
if __name__=='__main__':
 p0=np.zeros((N,3,3))
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 z=np.zeros_like(p0);run_depth(p0.copy(),z.copy(),z.copy(),1,1,1,.5);train(p0.copy(),z.copy(),z.copy(),1,1,0.);gap(p0)
 p=p0.copy();r=z.copy();av=z.copy();p2=p.copy();r2=r.copy();av2=av.copy();run_depth(p,r,av,1,20,0,0.);train(p2,r2,av2,1,20,0.);print('control errors',np.max(abs(p-p2)),np.max(abs(r-r2)),np.max(abs(av-av2)),flush=True)
 with open('/mnt/data/leduc_depth_trust.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','traversals','current','average','seconds','current_gate','average_gate'])
  for seed in [0,42,43]:
   init=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));init[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for name,mode,cap in [('CFR+',0,0.),('trust',0,.5),('depth-GS',1,0.),('depth-trust',1,.5)]:
    p=init.copy();r=z.copy();av=z.copy()
    if seed:
     for j in range(N):
      if owner[j]>=0:r[j]=.1*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0.;streak=[0,0];gate=[0,0]
    for t in sorted(set([64,256,1024,4096,16384,65536]+list(range(100,65601,100)))):
     start=time.perf_counter()
     run_depth(p,r,av,last+1,t,mode,cap)
     elapsed+=time.perf_counter()-start;last=t;c=gap(p);a=gap(average(av,p))
     if t%100==0:
      for i,val in enumerate([c,a]):
       streak[i]=streak[i]+1 if val<=1 else 0
       if streak[i]==100 and not gate[i]:gate[i]=2*t
     w.writerow([seed,name,2*t,c,a,elapsed,*gate])
    print(seed,name,c,a,elapsed,gate,flush=True)
