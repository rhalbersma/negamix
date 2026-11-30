# SPDX-License-Identifier: BSL-1.0
from face_fb import *
from scipy.linalg import svd, lstsq
# Row maps of each (realization, slack) pair. Their two rows have disjoint support.
# Thus ||C_i||_2=max(1,||slack row||_2).
c=np.maximum(1,np.r_[np.sqrt(np.asarray(e.power(2).sum(axis=0)).ravel()+np.asarray(a.power(2).sum(axis=1)).ravel()),np.sqrt(np.asarray(f.power(2).sum(axis=0)).ravel()+np.asarray(a.power(2).sum(axis=0)).ravel())])
def pairs(z):
 x,y,u,v=split(z);return np.r_[x,y],np.r_[e.T@u-a@y,a.T@x-f.T@v]
def diagnose(z,p,mu):
 r,J=fb(z,mu) if mu else (residual(z),explicit(z));J=J.toarray();U,S,V=svd(J,full_matrices=False,check_finite=False);rank=np.count_nonzero(S>S[0]*1e-12);d=-(V[:rank].T@((U[:,:rank].T@r)/S[:rank]));eta=np.linalg.norm(d);B=1/S[-1] if rank==D else np.inf
 X,Y=pairs(z);xx,ss=pairs(z+d);flips=np.count_nonzero((X<=Y)!=(xx<=ss));margin=np.min(abs(X-Y)/np.sqrt(1+c*c));lin=np.linalg.norm(J@d+r)
 K=np.linalg.norm(c*c)/(np.sqrt(2)*mu) if mu else np.nan
 h=B*K*eta if mu else np.nan
 # local ball radius 2 eta: sufficient self-contained Kantorovich test
 rad=np.maximum(0,np.hypot(X,Y)-2*eta*c);Kloc=np.linalg.norm(c*c/np.sqrt(rad*rad+2*mu*mu)) if mu else np.nan
 hl=B*Kloc*eta if mu else np.nan
 zz=z+d;x,y,u,v=split(zz);p1=behavior(x,y,p);g=gap(p1);rr=np.linalg.norm(residual(zz));viol=max(0,-xx.min(),-ss.min());return [rank,D-rank,S[-1],S[rank-1],eta,margin,flips,lin,K,h,hl,rr,viol,g]
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 gap(p);run(p.copy(),p*0,p*0,p*0,1,1,True)
 with open('/mnt/data/face_certificate.csv','w',buffering=1) as file:
  w=csv.writer(file);w.writerow(['seed','iterations','initial_gap','mu','rank','nullity','sigma_min','sigma_min_retained','eta','face_radius','branch_flips','linear_residual','K_global','h_global','h_local_2eta','endpoint_residual','endpoint_negativity','endpoint_gap'])
  for seed in [0,42,43]:
   P=p.copy();rng=np.random.default_rng(seed)
   if seed:
    for j in np.flatnonzero(owner>=0):P[j,:,:n[j]]=rng.dirichlet(np.ones(n[j]),3)
   R=P*0;av=R.copy();regsum=R.copy();last=0
   for t in [256,1024,4096,8192,16384]:
    run(P,R,av,regsum,last+1,t,True);last=t;pa=average(av,P);z=init(pa);g=gap(pa)
    for mu in [0,1e-2,1e-4,1e-6]:
     row=[seed,t,g,mu,*diagnose(z,pa,mu)];w.writerow(row);print(seed,t,mu,'nullity',row[5],'h',row[13], 'flips',row[10],'endpoint',row[-1],flush=True)
