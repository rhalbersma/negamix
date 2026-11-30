# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from scipy.optimize import linprog
from scipy.sparse import lil_matrix,csr_matrix,bmat
from cfr_energy import N,owner,n,child,pay,private,chance,board,run,average,gap
# construct sequences per seat, each infoset has unique predecessor for private rank
seq=[{},{}]; infos=[[],[]]; parent=np.zeros((N,2,3),int); sizes=[1,1]
for j in range(N):
 o=owner[j]
 if o>=0:
  for a in range(3):
   ids=np.arange(sizes[o],sizes[o]+n[j]);sizes[o]+=n[j];seq[o][j,a]=ids;infos[o].append((j,a,parent[j,o,a],ids))
 for k in range(n[j]):
  c=child[j,k];parent[c]=parent[j]
  if o>=0:
   for a in range(3):parent[c,o,a]=seq[o][j,a][k]
A=np.zeros(sizes)
for j in np.flatnonzero(owner==-1):
 for a in range(3):
  for b in range(3):A[parent[j,0,a],parent[j,1,b]]+=private[a,b]*pay[j,a,b]*(chance[a,b,board[j]] if board[j]>=0 else 1.)
E=[];rhs=[]
for o in range(2):
 M=np.zeros((1+len(infos[o]),sizes[o]));M[0,0]=1
 for i,(j,a,par,ids) in enumerate(infos[o],1):M[i,par]=-1;M[i,ids]=1
 E.append(M);rhs.append(np.r_[1.,np.zeros(len(infos[o]))])
def behavior(x,y,fallback):
 p=fallback.copy()
 for o,v in enumerate([x,y]):
  for j,a,par,ids in infos[o]:
   z=np.maximum(v[ids],0);s=z.sum()
   if s>1e-14:p[j,a,:n[j]]=z/s
 return p
# seat0 maximizes A; seat1 minimizes. restricted sequence LP for each player, dual constraints for opponent
# max e_y^T v s.t. F^T v <= A^T x, E x=e ; x>=0
# min e_x^T u s.t. E^T u >= A y, F y=f ; y>=0
# keep all flow rows including unreachable ones; prune using bounds on sequences, dual constraints only for retained sequences.
def solve(s0,s1,p):
 i=np.flatnonzero(s0);j=np.flatnonzero(s1);a=A[np.ix_(i,j)];e=E[0][:,i];f=E[1][:,j];r0,r1=rhs
 l=linprog(np.r_[np.zeros(len(i)),-r1],A_ub=np.column_stack([-a.T,f.T]),b_ub=np.zeros(len(j)),A_eq=np.column_stack([e,np.zeros((len(r0),len(r1)))]),b_eq=r0,bounds=[(0,None)]*len(i)+[(None,None)]*len(r1),method='highs')
 r=linprog(np.r_[np.zeros(len(j)),r0],A_ub=np.column_stack([a,-e.T]),b_ub=np.zeros(len(i)),A_eq=np.column_stack([f,np.zeros((len(r1),len(r0)))]),b_eq=r1,bounds=[(0,None)]*len(j)+[(None,None)]*len(r0),method='highs')
 if not l.success or not r.success:return None
 x=np.zeros(sizes[0]);y=np.zeros(sizes[1]);x[i]=l.x[:len(i)];y[j]=r.x[:len(j)];return behavior(x,y,p)
if __name__=='__main__':
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 R=p*0;av=R.copy();regsum=R.copy();gap(p);run(p.copy(),R.copy(),av.copy(),regsum.copy(),1,1,True)
 print('sizes',sizes,'nnz',np.count_nonzero(A),'flow',list(map(lambda x:x.shape,E)),flush=True)
 full=solve(np.ones(sizes[0],bool),np.ones(sizes[1],bool),p);print('full gap',gap(full),flush=True)
 last=0;elapsed=0
 with open('/mnt/data/face_solver.csv','w') as f:
  w=csv.writer(f);w.writerow(['cfr_iterations','threshold','seq0','seq1','cfr_avg_microBB','restricted_microBB','cfr_seconds','lp_seconds'])
  for t in [0,4,16,64,256,1024,4096]:
   start=time.perf_counter();run(p,R,av,regsum,last+1,t,True);elapsed+=time.perf_counter()-start;last=t;pa=average(av,p);base=gap(pa)
   for threshold in [.001,.01,.05,.1,.2]:
    s=[np.ones(k,bool) for k in sizes]
    for o in range(2):
     for j,a,par,ids in infos[o]:
      v=pa[j,a,:n[j]];s[o][ids]=s[o][par] & ((v>=threshold)|(np.arange(n[j])==np.argmax(v)))
    start=time.perf_counter();z=solve(*s,pa);sec=time.perf_counter()-start;row=[t,threshold,s[0].sum(),s[1].sum(),base,gap(z) if z is not None else np.nan,elapsed,sec];w.writerow(row);print(row,flush=True)
