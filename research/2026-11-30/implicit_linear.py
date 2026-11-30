# SPDX-License-Identifier: BSL-1.0
import numpy as np,csv
from scipy.linalg import null_space
from numpy.polynomial.chebyshev import chebval

def matrix(A):
 B=null_space(np.ones((1,len(A))))
 M=B.T@A@B
 return M

def test(name,M):
 L=np.block([[np.zeros((M.shape[0],M.shape[0])),M],[-M.T,np.zeros((M.shape[1],M.shape[1]))]])
 w=np.linalg.svd(M,compute_uv=False);lo,hi=min(w),max(w)
 rng=np.random.default_rng(42);e=rng.normal(size=len(L));r0=np.linalg.norm(L@e)
 # Each operator application counts one joint JVP; extragradient uses two.
 rows=[]
 for mode in ['extragradient','chebyshev','chebyshev_loose','implicit_oracle']:
  x=e.copy();prev=x.copy();theta=0.;cost=0;h=1/np.sqrt(lo**2+hi**2)
  if mode=='implicit_oracle':
   x=np.linalg.solve(np.eye(len(L))-10/lo*L,x)
   rows.append([name,mode,0,np.linalg.norm(L@x)/r0,hi/lo]);continue
  a,b=lo**2,hi**2
  if mode=='chebyshev_loose':a/=4;b*=4
  d=(a+b)/2;c=(b-a)/2
  for k in range(1,10001):
   if mode=='extragradient':x=x+h*(L@x)+h*h*(L@(L@x))
   else:
    # Chebyshev iteration x_k=P_k(-L^2)x_0, P_k(0)=1.
    if c<1e-14*d: x=x+L@(L@x)/d
    elif k==1:
     prev=x.copy();x=x+L@(L@x)/d;theta=c/d
    else:
     newtheta=1/(2*d/c-theta);new=2*newtheta/c*(d*x+L@(L@x))-newtheta*theta*prev;prev,x=x,new;theta=newtheta
   cost+=2;err=np.linalg.norm(L@x)/r0
   if k in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192] or err<=1e-6:
    rows.append([name,mode,cost,err,hi/lo])
   if err<=1e-6:break
 return rows
if __name__=='__main__':
 games=[('MP',matrix(np.array([[1.,-1],[-1,1]]))),('RPS',matrix(np.array([[0.,-1,1],[1,0,-1],[-1,1,0]]))),('RPS*',matrix(np.array([[0.,-1,2],[1,0,-2],[-2,2,0]]))),('Kuhn-face',np.array([[-3,0],[1,-1],[0,3]])/6),('synthetic-k53',np.diag(np.geomspace(1,53,46)))]
 rows=[]
 for n,m in games:
  rr=test(n,m);rows+=rr
  for mode in ['extragradient','chebyshev','chebyshev_loose','implicit_oracle']:
   print([r for r in rr if r[1]==mode][-1])
 with open('/mnt/data/implicit_linear.csv','w') as f:
  w=csv.writer(f);w.writerow(['game','method','joint_operator_applications','relative_residual','condition_ratio']);w.writerows(rows)
