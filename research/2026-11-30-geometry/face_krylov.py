# SPDX-License-Identifier: BSL-1.0
from face_solver import *
from scipy.sparse.linalg import lsmr, LinearOperator
from scipy.sparse import csr_matrix
# x maximizes, y minimizes. dual slack s=E.T u-Ay, t=A.T x-F.T v.
e,f=map(csr_matrix,E);a=csr_matrix(A);n0,n1=sizes;m0,m1=[len(z) for z in rhs];D=n0+n1+m0+m1

def realize(p):
 out=[np.ones(k) for k in sizes]
 for o in range(2):
  for j,k,par,ids in infos[o]:out[o][ids]=out[o][par]*p[j,k,:n[j]]
 return out

def dual(c,o):
 # maximizing c dot realization. dual E.T u >= c; backward dynamic programming
 u=np.zeros(len(rhs[o]));q=c.copy()
 for i in range(len(infos[o])-1,-1,-1):
  j,k,par,ids=infos[o][i];u[i+1]=max(q[ids]);q[par]+=u[i+1]
 u[0]=q[0];return u

def split(z):return np.split(z,[n0,n0+n1,n0+n1+m0])
def residual(z):
 x,y,u,v=split(z);s=e.T@u-a@y;t=a.T@x-f.T@v
 return np.r_[np.minimum(x,s),np.minimum(y,t),e@x-rhs[0],f@y-rhs[1]]
def jac(z):
 x,y,u,v=split(z);s=e.T@u-a@y;t=a.T@x-f.T@v;ix=x<=s;iy=y<=t
 def mv(h):
  X,Y,U,V=split(h);return np.r_[np.where(ix,X,e.T@U-a@Y),np.where(iy,Y,a.T@X-f.T@V),e@X,f@Y]
 def rm(h):
  X,Y,U,V=split(h);xx=X*(~ix);yy=Y*(~iy);return np.r_[X*ix+a@yy+e.T@U,Y*iy-a.T@xx+f.T@V,e@xx,-f@yy]
 return LinearOperator((D,D),matvec=mv,rmatvec=rm,dtype=float)
def solve_newton(p,maxouter=35):
 x,y=realize(p);z=np.r_[x,y,dual(a@y,0),-dual(-a.T@x,1)];best=gap(p);bestp=p;count=0;rows=[]
 for it in range(maxouter):
  r=residual(z);norm=np.linalg.norm(r);J=jac(z);sol=lsmr(J,-r,atol=1e-10,btol=1e-10,maxiter=1500,damp=1e-7);count+=sol[2];step=sol[0]
  for k in range(18):
   zz=z+2.**(-k)*step;new=np.linalg.norm(residual(zz))
   if new<norm*(1-1e-4*2.**(-k)):break
  else:break
  z=zz;x,y,u,v=split(z);p1=behavior(x,y,p);g=gap(p1)
  if g<best:best=g;bestp=p1
  rows.append((it+1,count,new,g,best,min(x.min(),y.min()),k))
  if new<1e-10 or best<1e-6:break
 return rows,best
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 R=p*0;av=R.copy();regsum=R.copy();gap(p);run(p.copy(),R.copy(),av.copy(),regsum.copy(),1,1,True)
 last=0
 with open('/mnt/data/face_krylov.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['cfr_iterations','initial_gap','newton_steps','lsmr_iterations','residual','gap','best_gap','min_realization','backtracks','elapsed'])
  for t in [0,16,64,256,1024,4096]:
   run(p,R,av,regsum,last+1,t,True);last=t;pa=average(av,p);g=gap(pa);st=time.perf_counter();rows,best=solve_newton(pa);elapsed=time.perf_counter()-st
   for row in rows:w.writerow([t,g,*row,elapsed])
   print(t,g,best,rows[-1] if rows else None,elapsed,flush=True)
