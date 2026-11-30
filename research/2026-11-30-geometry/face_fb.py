# SPDX-License-Identifier: BSL-1.0
from face_capture import *
def fb(z,mu):
 x,y,u,v=split(z);s=e.T@u-a@y;t=a.T@x-f.T@v
 X=np.r_[x,y];S=np.r_[s,t];h=np.sqrt(X*X+S*S+2*mu*mu);h=np.maximum(h,1e-30);d=X/h-1;c=S/h-1
 J=bmat([[diags(d[:n0]),-diags(c[:n0])@a,diags(c[:n0])@e.T,None],[diags(c[n0:])@a.T,diags(d[n0:]),None,-diags(c[n0:])@f.T],[e,None,None,None],[None,f,None,None]],format='csr')
 return np.r_[h-X-S,e@x-rhs[0],f@y-rhs[1]],J

def solvefb(p,steps=10):
 z=init(p);best=gap(p);initial=np.linalg.norm(residual(z));mu=0.;last=initial
 for k in range(steps):
  r,J=fb(z,mu);norm=np.linalg.norm(r);success=False
  for damping in [1e-12,1e-8,1e-4]:
   d=spsolve(J.T@J+damping*eye(D,format='csr'),-J.T@r)
   for l in range(15):
    zz=z+2.**(-l)*d;new=np.linalg.norm(fb(zz,mu)[0]);
    if new<norm*(1-1e-4*2.**(-l)):success=True;break
   if success:break
  if not success:break
  z=zz;x,y,u,v=split(z);best=min(best,gap(behavior(x,y,p)));last=np.linalg.norm(residual(z))
  if best<=1:break
 return best,k+1,last
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 gap(p);run(p.copy(),p*0,p*0,p*0,1,1,True)
 with open('/mnt/data/face_fb.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['seed','iterations','initial_gap','fb_gap','steps','residual','seconds'])
  for seed in [0,42,43]:
   P=p.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in np.flatnonzero(owner>=0):P[j,:,:n[j]]=rng.dirichlet(np.ones(n[j]),3)
   R=P*0;av=R.copy();regsum=R.copy();last=0
   for t in [256,512,1024,2048,4096,8192]:
    run(P,R,av,regsum,last+1,t,True);last=t;pa=average(av,P);st=time.perf_counter();best,k,res=solvefb(pa);row=[seed,t,gap(pa),best,k,res,time.perf_counter()-st];w.writerow(row);print(row,flush=True)
