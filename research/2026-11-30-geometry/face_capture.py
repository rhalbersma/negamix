# SPDX-License-Identifier: BSL-1.0
from face_newton_direct import *
from scipy.sparse.linalg import lsmr

def init(p):
 x,y=realize(p);return np.r_[x,y,dual(a@y,0),-dual(-a.T@x,1)]
def branches(z):
 x,y,u,v=split(z);return np.r_[x-(e.T@u-a@y),y-(a.T@x-f.T@v)]
def trial(p,z,maxsteps=3):
 best=gap(p);base=best;initial=np.linalg.norm(residual(z));count=0;last=initial;switch=0
 for k in range(maxsteps):
  r=residual(z);J=explicit(z);d=spsolve(J.T@J+1e-12*eye(D,format='csr'),-J.T@r);count+=1
  for l in range(12):
   zz=z+2.**(-l)*d;new=np.linalg.norm(residual(zz))
   if new<last*(1-1e-4*2.**(-l)):break
  else:break
  switch+=np.count_nonzero((branches(z)<=0)!=(branches(zz)<=0));z=zz;last=new;x,y,u,v=split(z);best=min(best,gap(behavior(x,y,p)))
  if best<=1:break
 return best,initial,last,count,switch
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 gap(p);run(p.copy(),p*0,p*0,p*0,1,1,True)
 with open('/mnt/data/face_capture.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['seed','iterations','gap','branch_flips','robust_flips','residual','trial_gap','trial_residual','steps','trial_branch_flips','cfr_s','trial_s'])
  for seed in [0,42,43]:
   P=p.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in np.flatnonzero(owner>=0):P[j,:,:n[j]]=rng.dirichlet(np.ones(n[j]),3)
   R=P*0;av=R.copy();regsum=R.copy();last=0;elapsed=0;prev=None
   for t in [16,32,64,128,256,512,768,1024,1536,2048,3072,4096,6144,8192,12288,16384]:
    st=time.perf_counter();run(P,R,av,regsum,last+1,t,True);elapsed+=time.perf_counter()-st;last=t;pa=average(av,P);g=gap(pa);z=init(pa);b=branches(z);flips=-1 if prev is None else np.count_nonzero((b<=0)!=(prev<=0));robust=-1 if prev is None else np.count_nonzero(((b<=0)!=(prev<=0))&(np.maximum(abs(b),abs(prev))>1e-6));prev=b
    st=time.perf_counter();best,initial,final,steps,switch=trial(pa,z);sec=time.perf_counter()-st;row=[seed,t,g,flips,robust,initial,best,final,steps,switch,elapsed,sec];w.writerow(row);print(row,flush=True)
