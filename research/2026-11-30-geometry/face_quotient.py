# SPDX-License-Identifier: BSL-1.0
from face_certificate import *
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix
# all branch inequalities X>=0,S>=0; on an affine root the selected component is zero.
I=eye(n0+n1,format='csr'); Z=csr_matrix((n0+n1,m0+m1))
Xmap=hstack([I,Z],format='csr')
Smap=bmat([[None,-a,e.T,None],[a.T,None,None,-f.T]],format='csr')
C=vstack([Xmap,Smap],format='csr')
def test(p):
 z=init(p);r=residual(z);J=explicit(z).toarray();U,S,V=svd(J,full_matrices=False,check_finite=False);rank=np.count_nonzero(S>S[0]*1e-12);d=-(V[:rank].T@((U[:,:rank].T@r)/S[:rank]));zz=z+d;Q=V[rank:].T;lin=np.linalg.norm(J@d+r);base=gap(p);g=gap(behavior(*split(zz)[:2],p));neg=max(0,-(C@zz).min());st=time.perf_counter();status='inconsistent';gg=np.nan;rr=np.nan;vi=np.nan;move=np.nan
 if lin<1e-9:
  # Find a feasible member of the affine solution family, no extra equilibrium objective.
  M=C@Q;res=linprog(np.zeros(Q.shape[1]),A_ub=-M,b_ub=C@zz,bounds=[(None,None)]*Q.shape[1],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});status=str(res.status)
  if res.success:
   Z1=zz+Q@res.x;gg=gap(behavior(*split(Z1)[:2],p));rr=np.linalg.norm(residual(Z1));vi=max(0,-(C@Z1).min());move=np.linalg.norm(Q@res.x)
 return [base,D-rank,S[rank-1],lin,neg,g,status,gg,rr,vi,move,time.perf_counter()-st]
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 gap(p);run(p.copy(),p*0,p*0,p*0,1,1,True)
 with open('/mnt/data/face_quotient.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['seed','iterations','initial_gap','nullity','sigma_retained','affine_residual','endpoint_negativity','minimum_norm_gap','repair_status','repaired_gap','repaired_residual','repaired_negativity','nullspace_move','repair_seconds','total_seconds'])
  for seed in [0,42,43]:
   P=p.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in np.flatnonzero(owner>=0):P[j,:,:n[j]]=rng.dirichlet(np.ones(n[j]),3)
   R=P*0;av=R.copy();regsum=R.copy();last=0
   for t in [256,1024,4096,8192,16384]:
    run(P,R,av,regsum,last+1,t,True);last=t;pa=average(av,P);st=time.perf_counter();row=[seed,t,*test(pa),time.perf_counter()-st];w.writerow(row);print(row,flush=True)
