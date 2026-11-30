# SPDX-License-Identifier: BSL-1.0
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from face_solver import A,E,rhs,infos,behavior,parent
from cfr_energy import N,owner,n,child,pay,private,chance,board,gap
p=pd.read_csv('/mnt/data/leduc_nash_ranges.csv');x=[np.load(f'/mnt/data/leduc_nash_seat{o}.npz')['center'] for o in range(2)]
paths={0:''};action={}
for j in range(N):
 if owner[j]==-2:labels=list('JQK')
 elif owner[j]>=0:
  c=child[j,0];fold=owner[c]==-1 and np.all(pay[c]==pay[c,0,0]) and pay[c,0,0]!=0
  labels= (['F','C','R'] if n[j]==3 else ['F','C'] if fold else ['C','R'])
 else:labels=[]
 for k in range(n[j]):paths[child[j,k]]=paths[j]+' '+labels[k];action[j,k]=labels[k]
p['path']=p.node.map(paths);p['action']=[action[j,k] for j,k in zip(p.node,p.action_index)];p['subgame']=p.path.str.extract(r'^(.*?[JQK])',expand=False).str.strip();p['joint_reach']=0.
for idx,r in p.drop_duplicates(['seat','node','private']).iterrows():
 o,j,a=int(r.seat),int(r.node),'JQK'.index(r.private);z=0.
 for b in range(3):
  a0,a1=(a,b) if o==0 else (b,a)
  ch=private[a0,a1]*(chance[a0,a1,board[j]] if board[j]>=0 else 1.)
  z+=ch*x[1-o][parent[j,1-o,b]]*x[o][parent[j,o,a]]
 p.loc[(p.seat==o)&(p.node==j)&(p.private==r.private),'joint_reach']=z
p.to_csv('/mnt/data/leduc_nash_ranges.csv',index=False)
rows=[];blocks=[]
for o in [0,1]:
 B=np.load(f'/mnt/data/leduc_nash_seat{o}.npz')['basis']; blocks.append([])
 for g,part in p[(p.seat==o)&p.subgame.notna()].groupby('subgame'):
  ids=part.sequence.to_numpy();r=np.linalg.svd(B[ids],compute_uv=False);on=np.linalg.svd(B[part[part.joint_reach>1e-10].sequence.to_numpy()],compute_uv=False);row=[o,g,int(sum(r>1e-8)),int(sum(on>1e-8))];rows.append(row);blocks[-1].append(ids)
print(pd.DataFrame(rows,columns=['seat','subgame','dimension','onpath']).to_string(index=False),flush=True)
pd.DataFrame(rows,columns=['seat','subgame','dimension','onpath']).to_csv('/mnt/data/leduc_nash_blocks.csv',index=False)
# sample optimal extremes using random linear objectives, recombine subgame pieces, test full best response
rng=np.random.default_rng(42);samples=[]
for o in [0,1]:
 a=A if o==0 else -A.T;e,f=E[o],E[1-o];er,fr=rhs[o],rhs[1-o];nx=e.shape[1];nv=f.shape[0];value=float(np.load(f'/mnt/data/leduc_nash_seat{o}.npz')['value']);C=csr_matrix(np.column_stack([-a.T,f.T]));B=csr_matrix(np.vstack([np.column_stack([e,np.zeros((len(er),nv))]),np.r_[np.zeros(nx),fr]]));b=np.r_[er,value];out=[]
 for i in range(60):
  cost=np.r_[rng.normal(size=nx),np.zeros(nv)];s=linprog(cost,A_ub=C,b_ub=np.zeros(C.shape[0]),A_eq=B,b_eq=b,bounds=[(0,None)]*nx+[(None,None)]*nv,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});assert s.success,s.message;out.append(s.x[:nx])
 samples.append(np.array(out))
p0=np.zeros((N,3,3))
for j in np.flatnonzero(owner>=0):p0[j,:,:n[j]]=1/n[j]
print('original sample gap max',max(gap(behavior(a,b,p0)) for a,b in zip(*samples)),flush=True)
gaps=[]
for i in range(200):
 pair=[]
 for o in [0,1]:
  y=x[o].copy()
  for ids in blocks[o]:y[ids]=samples[o][rng.integers(len(samples[o])),ids]
  pair.append(y)
 gaps.append(gap(behavior(*pair,p0)))
print('recombined gaps max median min',max(gaps),np.median(gaps),min(gaps),'above micro',sum(np.array(gaps)>1),flush=True)
pd.DataFrame({'trial':np.arange(len(gaps)), 'exploitability_microBB':gaps}).to_csv('/mnt/data/leduc_nash_recombinations.csv',index=False)
