# SPDX-License-Identifier: BSL-1.0
from face_solver import *
def safe(s0,s1,p):
 i=np.flatnonzero(s0);j=np.flatnonzero(s1);e,f=E;r0,r1=rhs
 l=linprog(np.r_[np.zeros(len(i)),-r1],A_ub=np.column_stack([-A[i,:].T,f.T]),b_ub=np.zeros(sizes[1]),A_eq=np.column_stack([e[:,i],np.zeros((len(r0),len(r1)))]),b_eq=r0,bounds=[(0,None)]*len(i)+[(None,None)]*len(r1),method='highs')
 r=linprog(np.r_[np.zeros(len(j)),r0],A_ub=np.column_stack([A[:,j],-e.T]),b_ub=np.zeros(sizes[0]),A_eq=np.column_stack([f[:,j],np.zeros((len(r1),len(r0)))]),b_eq=r1,bounds=[(0,None)]*len(j)+[(None,None)]*len(r0),method='highs')
 if not l.success or not r.success:return None,np.nan
 x=np.zeros(sizes[0]);y=np.zeros(sizes[1]);x[i]=l.x[:len(i)];y[j]=r.x[:len(j)];return behavior(x,y,p),(l.fun+r.fun)*250000
p=np.zeros((N,3,3))
for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
R=p*0;av=R.copy();regsum=R.copy();gap(p);run(p.copy(),R.copy(),av.copy(),regsum.copy(),1,1,True)
last=0;elapsed=0
with open('/mnt/data/face_safe.csv','w') as f:
 w=csv.writer(f);w.writerow(['cfr_iterations','threshold','seq0','seq1','cfr_avg_microBB','safe_microBB','lp_dual_gap_microBB','cfr_seconds','lp_seconds'])
 for t in [16,64,256,1024,4096]:
  st=time.perf_counter();run(p,R,av,regsum,last+1,t,True);elapsed+=time.perf_counter()-st;last=t;pa=average(av,p);base=gap(pa)
  for threshold in [.00001,.001,.01,.05]:
   s=[np.ones(k,bool) for k in sizes]
   for o in range(2):
    for j,a,par,ids in infos[o]:
     v=pa[j,a,:n[j]];s[o][ids]=s[o][par]&((v>=threshold)|(np.arange(n[j])==np.argmax(v)))
   st=time.perf_counter();z,cert=safe(*s,pa);sec=time.perf_counter()-st;row=[t,threshold,s[0].sum(),s[1].sum(),base,gap(z) if z is not None else np.nan,cert,elapsed,sec];w.writerow(row);print(row,flush=True)
