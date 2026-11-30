# SPDX-License-Identifier: BSL-1.0
import numpy as np, csv, time
from numba import njit
nodes=[]
def tree(rd,board,p,c,raises,checks):
 j=len(nodes);nodes.append(None);opp=1-p;cost=c[opp]-c[p];ch=[];pay=np.zeros((3,3))
 def end_round(cc):
  if rd==0:
   k=len(nodes);nodes.append(None);cs=[tree(1,b,0,cc,0,0) for b in range(3)];nodes[k]=(-2,cs,np.zeros((3,3)), -1);return k
  k=len(nodes);u=np.zeros((3,3))
  for a in range(3):
   for b in range(3):
    x=(a==board,a);y=(b==board,b);u[a,b]=cc[1] if x>y else -cc[0] if x<y else 0
  nodes.append((-1,[],u,board));return k
 if cost>0:
  k=len(nodes);nodes.append((-1,[],np.full((3,3),-c[0] if p==0 else c[1]),board));ch.append(k)
  cc=list(c);cc[p]+=cost;ch.append(end_round(cc))
 else:
  ch.append(end_round(c) if checks else tree(rd,board,opp,c,raises,1))
 if raises<2:
  cc=list(c);cc[p]+=cost+(2 if rd==0 else 4);ch.append(tree(rd,board,opp,cc,raises+1,0))
 nodes[j]=(p,ch,pay,board);return j
tree(0,-1,0,[1,1],0,0);N=len(nodes);owner=np.array([v[0] for v in nodes]);n=np.array([len(v[1]) for v in nodes]);child=np.full((N,3),-1);pay=np.array([v[2] for v in nodes]);board=np.array([v[3] for v in nodes]);chance=np.zeros((3,3,3));private=np.zeros((3,3))
for j,v in enumerate(nodes):child[j,:n[j]]=v[1]
for a in range(3):
 for b in range(3):
  private[a,b]=2*(2-(a==b))/30
  for k in range(3):chance[a,b,k]=(2-(a==k)-(b==k))/4
@njit
def rm(r,p,j):
 for a in range(3):
  s=0.
  for k in range(n[j]):s+=r[j,a,k]
  for k in range(n[j]):p[j,a,k]=r[j,a,k]/s if s>0 else 1/n[j]
@njit
def eval_tree(p):
 reach=np.zeros((N,2,3));reach[0,:,:]=1.;v=np.zeros((N,3,3));q=np.zeros_like(p)
 for j in range(N):
  o=owner[j]
  for k in range(n[j]):
   c=child[j,k];reach[c]=reach[j]
   if o>=0:
    for a in range(3):reach[c,o,a]*=p[j,a,k]
 for j in range(N-1,-1,-1):
  o=owner[j]
  for a in range(3):
   for b in range(3):
    if o==-1:v[j,a,b]=pay[j,a,b]
    elif o==-2:
     for k in range(3):v[j,a,b]+=chance[a,b,k]*v[child[j,k],a,b]
    else:
     x=a if o==0 else b;y=b if o==0 else a;w=private[a,b]*reach[j,1-o,y]*(chance[a,b,board[j]] if board[j]>=0 else 1.)
     for k in range(n[j]):
      z=v[child[j,k],a,b];v[j,a,b]+=p[j,x,k]*z;q[j,x,k]+=(1 if o==0 else -1)*w*z
 return q,reach
@njit
def br(p,seat):
 q,reach=eval_tree(p);v=np.zeros((N,3,3))
 for j in range(N-1,-1,-1):
  o=owner[j]
  if o==seat:
   for x in range(3):
    best=-1e100;bestk=0
    for k in range(n[j]):
     z=0.
     for y in range(3):
      a=x if seat==0 else y;b=y if seat==0 else x;w=private[a,b]*reach[j,1-seat,y]*(chance[a,b,board[j]] if board[j]>=0 else 1.)
      z+=w*v[child[j,k],a,b]*(1 if seat==0 else -1)
     if z>best:best=z;bestk=k
    for y in range(3):
     a=x if seat==0 else y;b=y if seat==0 else x;v[j,a,b]=v[child[j,bestk],a,b]
  else:
   for a in range(3):
    for b in range(3):
     if o==-1:v[j,a,b]=pay[j,a,b]
     elif o==-2:
      for k in range(3):v[j,a,b]+=chance[a,b,k]*v[child[j,k],a,b]
     else:
      x=a if o==0 else b
      for k in range(n[j]):v[j,a,b]+=p[j,x,k]*v[child[j,k],a,b]
 return np.sum(private*v[0])*(1 if seat==0 else -1)
@njit
def gap(p):return (br(p,0)+br(p,1))*250000 # half NashConv, 2 chips/BB
@njit
def update(p,r,av,regsum,q,reach,t,seat):
 energy=0.;loss=0.;err=0.
 for j in range(N):
  if owner[j]!=seat:continue
  for a in range(3):
   mean=0.
   for k in range(n[j]):mean+=p[j,a,k]*q[j,a,k]
   for k in range(n[j]):
    av[j,a,k]+=t*reach[j,seat,a]*p[j,a,k];g=q[j,a,k]-mean;regsum[j,a,k]+=t*g;energy+=g*g;z=r[j,a,k]+g;err+=r[j,a,k]*g
    if z<0:loss+=z*z;z=0.
    r[j,a,k]=z
  rm(r,p,j)
 return energy,loss,err
@njit
def run(p,r,av,regsum,post,lo,hi,alt):
 e=0.;l=0.;cross=0.
 for t in range(lo,hi+1):
  q,reach=eval_tree(p);a,b,c=update(p,r,av,regsum,q,reach,t,0);e+=a;l+=b;cross+=c
  if alt:
   q,reach=eval_tree(p)
   for j in range(N):
    if owner[j]==0:
     for a in range(3):
      for k in range(n[j]):post[j,a,k]+=t*reach[j,0,a]*p[j,a,k]
  a,b,c=update(p,r,av,regsum,q,reach,t,1);e+=a;l+=b;cross+=c
 return e,l,cross
@njit
def average(av,p):
 out=p.copy()
 for j in range(N):
  if owner[j]>=0:
   for a in range(3):
    s=av[j,a,:].sum()
    if s>0:out[j,a,:]=av[j,a,:]/s
 return out
if __name__=='__main__':
 print('nodes',N,'infosets',3*sum(owner>=0),'chance sum',private.sum(),flush=True)
 p0=np.zeros((N,3,3))
 for j in range(N):
  if owner[j]>=0:p0[j,:,:n[j]]=1/n[j]
 z=np.zeros_like(p0);run(p0.copy(),z.copy(),z.copy(),z.copy(),z.copy(),1,1,True);gap(p0)
 with open('/mnt/data/cfr_shifted_average.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['mode','iterations','seat_traversals','current_microBB','avg_microBB','norm','max_local_norm','interval_energy','interval_clip','energy_identity_error','weighted_regret_bound_microBB','training_seconds','shifted_avg_microBB','telescoping_bound_microBB'])
  for alt in [True]:
   p=p0.copy();r=z.copy();av=z.copy();regsum=z.copy();post=z.copy();last=0;elapsed=0
   for t in [16,64,256,1024,4096,16384,65536]:
    old=np.sum(r*r);start=time.perf_counter();e,l,c=run(p,r,av,regsum,post,last+1,t,alt);elapsed+=time.perf_counter()-start;last=t;norm=np.linalg.norm(r);bound=np.maximum(regsum.max(axis=-1),0).sum()/(t*(t+1)/2)*250000;both=av.copy();both[owner==0]=post[owner==0];shiftgap=gap(average(both,p));tel=2*np.maximum(r.max(axis=-1),0).sum()/(t+1)*250000;row=['alt' if alt else 'sim',t,2*t,gap(p),gap(average(av,p)),norm,np.linalg.norm(r,axis=-1).max(),e,l,norm**2-old-e+l,bound,elapsed,shiftgap,tel];w.writerow(row);print(row,flush=True)
