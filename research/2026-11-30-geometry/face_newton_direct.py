# SPDX-License-Identifier: BSL-1.0
from face_krylov import *
from scipy.sparse import diags,bmat,eye
from scipy.sparse.linalg import spsolve

def explicit(z):
 x,y,u,v=split(z);ix=x<=e.T@u-a@y;iy=y<=a.T@x-f.T@v;X=diags(ix.astype(float));Y=diags(iy.astype(float));S=diags((~ix).astype(float));T=diags((~iy).astype(float));return bmat([[X,-S@a,S@e.T,None],[T@a.T,Y,None,-T@f.T],[e,None,None,None],[None,f,None,None]],format='csr')
def solve_direct(p):
 x,y=realize(p);z=np.r_[x,y,dual(a@y,0),-dual(-a.T@x,1)];best=gap(p);rows=[]
 for it in range(100):
  r=residual(z);norm=np.linalg.norm(r);J=explicit(z);g=J.T@r;success=False
  for damping in [1e-12,1e-9,1e-6,1e-3,.1]:
   step=spsolve(J.T@J+damping*eye(D,format='csr'),-g)
   for k in range(20):
    zz=z+2.**(-k)*step;new=np.linalg.norm(residual(zz))
    if new<norm*(1-1e-4*2.**(-k)):success=True;break
   if success:break
  if not success:break
  z=zz;x,y,u,v=split(z);g=gap(behavior(x,y,p));best=min(best,g);rows.append([it+1,new,g,best,min(x.min(),y.min()),k,damping])
  if new<1e-10 or best<1e-6:break
 return rows,best
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 R=p*0;av=R.copy();regsum=R.copy();gap(p);run(p.copy(),R.copy(),av.copy(),regsum.copy(),1,1,True);last=0
 with open('/mnt/data/face_newton_direct.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['cfr_iterations','initial_gap','newton_steps','residual','gap','best_gap','min_realization','backtracks','damping','elapsed'])
  for t in [0,16,64,256,1024,4096]:
   run(p,R,av,regsum,last+1,t,True);last=t;pa=average(av,p);g=gap(pa);st=time.perf_counter();rows,best=solve_direct(pa);elapsed=time.perf_counter()-st
   for row in rows:w.writerow([t,g,*row,elapsed])
   print(t,g,best,rows[-1] if rows else None,elapsed,flush=True)
