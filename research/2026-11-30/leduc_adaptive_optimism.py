# SPDX-License-Identifier: BSL-1.0
from leduc_optimism import *
@njit
def adaptive(p,r,av,prev,ema,lo,hi,mode,cap):
 for t in range(lo,hi+1):
  for seat in range(2):
   q,reach=eval_tree(p)
   for j in range(N):
    if owner[j]!=seat:continue
    for a in range(3):
     mean=0.; qm=0.
     for k in range(n[j]):
      mean+=p[j,a,k]*q[j,a,k];qm+=q[j,a,k]/n[j]
     gg=0.;rr=0.;dd=0.;clip=0.
     for k in range(n[j]):
      g=q[j,a,k]-mean;gg+=g*g;rr+=r[j,a,k]**2
      d=q[j,a,k]-qm-prev[j,a,k];dd+=d*d
      clip+=min(0.,r[j,a,k]+g)**2
     rel=np.sqrt(gg/(rr+1e-30)); rate=np.sqrt(dd/(gg+1e-30))
     if mode==1: lam=cap/(1+rel)**2
     elif mode==2:
      ema[j,a]=.95*ema[j,a]+.05*min(rate,20.)
      lam=min(cap,max(0.,.8/(ema[j,a]+1e-12)-.5))/(1+rel)**2
     else:lam=cap*max(0.,1-np.sqrt(clip/(gg+1e-30)))/(1+rel)**2
     s=0.
     for k in range(n[j]):
      av[j,a,k]+=t*reach[j,seat,a]*p[j,a,k]
      g=q[j,a,k]-mean;prev[j,a,k]=q[j,a,k]-qm
      r[j,a,k]=max(0.,r[j,a,k]+g)
      p[j,a,k]=max(0.,r[j,a,k]+lam*g);s+=p[j,a,k]
     for k in range(n[j]):p[j,a,k]=p[j,a,k]/s if s>0 else 1/n[j]
if __name__=='__main__':
 p0=np.zeros((N,3,3))
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 z=np.zeros_like(p0); em=np.ones((N,3));adaptive(p0.copy(),z.copy(),z.copy(),z.copy(),em.copy(),1,1,1,.5);train(p0.copy(),z.copy(),z.copy(),1,1,0.);gap(p0)
 with open('/mnt/data/leduc_adaptive_optimism.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','traversals','current','average','seconds','first_below','sustained_at'])
  for seed in [0,42,43]:
   pinit=p0.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in range(N):
     if owner[j]>=0:
      a=rng.uniform(.25,1,(3,n[j]));pinit[j,:,:n[j]]=a/a.sum(1,keepdims=True)
   for name,mode,cap in [('CFR+',0,0),('hybrid',-1,.25),('trust',1,.5),('secant',2,.5),('clip',3,.5),('clip1',3,1.)]:
    p=pinit.copy();r=z.copy();av=z.copy();prev=z.copy();ema=em.copy()
    if seed:
     for j in range(N):
      if owner[j]>=0:r[j]=.1*p[j]/np.linalg.norm(p[j],axis=1,keepdims=True)
    last=0;elapsed=0.;first=0;sustain=0;streak=0
    checkpoints=sorted(set([64,256,1024,4096,8192,16384,32768,65536]+list(range(100,65537,100))))
    for t in checkpoints:
     start=time.perf_counter()
     if mode<=0:
      if mode==0:train(p,r,av,last+1,t,0.)
      else:
       if last<256:train(p,r,av,last+1,min(t,256),0.)
       if t>256:train(p,r,av,max(last,256)+1,t,cap)
     else:adaptive(p,r,av,prev,ema,last+1,t,mode,cap)
     elapsed+=time.perf_counter()-start;last=t
     c=gap(p);a=gap(average(av,p));best=min(c,a)
     if t%100==0:
      if best<=1:
       if not first:first=2*t
       streak+=1
       if streak==100 and not sustain:sustain=2*t
      else:streak=0
     if t in [64,256,1024,4096,8192,16384,32768,65536]:
      row=[seed,name,2*t,c,a,elapsed,first,sustain];w.writerow(row);print(row,flush=True)
