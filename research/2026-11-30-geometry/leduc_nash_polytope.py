# SPDX-License-Identifier: BSL-1.0
import numpy as np,csv,time
from scipy.optimize import linprog
from scipy.linalg import null_space
from face_solver import A,E,rhs,infos,sizes,behavior
from cfr_energy import N,owner,n,child,board,gap
from scipy.sparse import csr_matrix
opts={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
paths={0:''}
for j in range(N):
 for k in range(n[j]):
  label=('JQK'[k] if owner[j]==-2 else (['F','C','R'][k] if n[j]==3 else ['C','R'][k]))
  paths[child[j,k]]=paths[j]+' '+label

def poly(o):
 a=A if o==0 else -A.T; e,f=E[o],E[1-o]; er,fr=rhs[o],rhs[1-o];nx=e.shape[1];nv=f.shape[0];C=np.column_stack([a.T,-f.T]);B=np.column_stack([e,np.zeros((len(er),nv))]);cost=np.r_[np.zeros(nx),-fr];bounds=[(0,None)]*nx+[(None,None)]*nv
 def lp(c,B=B,b=er):return linprog(c,A_ub=-csr_matrix(C),b_ub=np.zeros(C.shape[0]),A_eq=csr_matrix(B),b_eq=b,bounds=bounds,method='highs',options=opts)
 sol=lp(cost);assert sol.success;value=-sol.fun;B=np.vstack([B,-cost]);b=np.r_[er,value];
 def opt(c):return lp(c,B,b)
 # find relative interior via iterative sum of undiscovered nonnegative slacks / primal coordinates
 W=np.vstack([np.column_stack([np.eye(nx),np.zeros((nx,nv))]),C]);alive=np.zeros(len(W),bool);pts=[]
 for it in range(len(W)):
  s=opt(-W[~alive].sum(axis=0));assert s.success,s.message;new=(W@s.x>1e-8)&~alive
  if not new.any():break
  alive|=new;pts.append(s.x)
 eq=np.vstack([B,W[~alive]]);Q=null_space(eq,rcond=1e-10);sig=np.linalg.svd(Q[:nx],compute_uv=False);dim=sum(sig>1e-8);center=np.mean(pts,axis=0); print('SEAT',o,'value',value,'relative interior iterations',it,'positive sequences',alive[:nx].sum(),'possible slack',alive[nx:].sum(),'extended dim',Q.shape[1],'realization dim',dim,'projection singular values',sig[:dim+3],flush=True)
 # actual coordinate extrema
 lo=np.zeros(nx);hi=np.zeros(nx)
 for i in np.flatnonzero(alive[:nx]):
  cc=np.zeros(nx+nv);cc[i]=1; l=opt(cc);h=opt(-cc);assert l.success and h.success;lo[i]=l.fun;hi[i]=-h.fun
 varying=hi-lo>1e-8;print('varying seq',sum(varying),'fixed positive',sum((hi>1e-8)&~varying),'zero',sum(hi<=1e-8),flush=True)
 # conditional probability ranges via Charnes Cooper: use b scaled by scalar and parent normalized
 result=[]
 for j,rank,par,ids in infos[o]:
  if hi[par]<=1e-8:status='unreachable';ranges=[(0,1)]*len(ids)
  elif not any(varying[np.r_[par,ids]]):status='fixed';ranges=[(lo[i]/lo[par],hi[i]/hi[par]) for i in ids]
  else:
   # fractional extrema on positive reach, homogeneous constraints
   Bt=np.column_stack([B,-b]);row=np.zeros(nx+nv+1);row[par]=1;Bt=np.vstack([Bt,row]);bt=np.r_[np.zeros(len(b)),1];Ct=np.column_stack([C,np.zeros(len(C))]);bb=bounds+[(0,None)];ranges=[]
   for i in ids:
    cc=np.zeros(nx+nv+1);cc[i]=1
    kw=dict(A_ub=-csr_matrix(Ct),b_ub=np.zeros(len(Ct)),A_eq=csr_matrix(Bt),b_eq=bt,bounds=bb,method='highs',options=opts)
    l=linprog(cc,**kw);h=linprog(-cc,**kw);assert l.success and h.success,(j,rank,l.message,h.message);ranges.append((max(0,l.fun),min(1,-h.fun)))
   status='variable' if any(h-l>1e-8 for l,h in ranges) else 'fixed'
  for k,(l,h) in enumerate(ranges):result.append([o,j,'JQK'[rank],paths[j],board[j],k,par,ids[k],lo[par],hi[par],lo[ids[k]],hi[ids[k]],l,h,status])
 print('infoset counts', {s:sum(r[-1]==s for r in result)/1 for s in ['fixed','variable','unreachable']},flush=True)
 np.savez('/mnt/data/leduc_nash_seat%d.npz'%o,center=center[:nx],basis=Q[:nx],lo=lo,hi=hi,eq=eq,value=value)
 return result,center[:nx]
if __name__=='__main__':
 st=time.perf_counter();a,x=poly(0);b,y=poly(1)
 with open('/mnt/data/leduc_nash_ranges.csv','w') as f:w=csv.writer(f);w.writerow(['seat','node','private','path','board','action_index','parent_sequence','sequence','parent_min','parent_max','realization_min','realization_max','policy_min','policy_max','status']);w.writerows(a+b)
 p=np.zeros((N,3,3))
 for j in np.flatnonzero(owner>=0):p[j,:,:n[j]]=1/n[j]
 print('center gap',gap(behavior(x,y,p)),'seconds',time.perf_counter()-st,flush=True)
