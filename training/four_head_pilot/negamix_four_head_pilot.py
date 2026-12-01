# SPDX-License-Identifier: BSL-1.0
# Small standalone pilot; exact LP labels, nonincremental shared MLP.
import numpy as np, scipy.sparse as sp, torch, time, json, itertools
from scipy.optimize import linprog
from pathlib import Path
from torch import nn
from numba import njit
from threadpoolctl import threadpool_limits
threadpool_limits(1); torch.set_num_threads(1)
class Game:
 def __init__(self,name):
  self.name=name; self.groups=[[],[]]; maps=[{},{}]; self.n=[1,1]; entries=[]
  def seq(s,key,parent,k):
   if key not in maps[s]:
    a=np.arange(self.n[s],self.n[s]+k);self.n[s]+=k;maps[s][key]=a;self.groups[s].append((parent,a))
   return maps[s][key]
  def end(x,y,prob,v):entries.append((x,y,prob*v))
  if name in ('MP','RPS','RPS*'):
   A=np.array({'MP':[[1,-1],[-1,1]],'RPS':[[0,-1,1],[1,0,-1],[-1,1,0]],'RPS*':(np.array([[0,-3,3],[3,0,-1],[-3,1,0]])+3)/6}[name]);k=len(A)
   x=seq(0,'root',0,k);y=seq(1,'root',0,k)
   for i,j in np.ndindex(k,k):end(x[i],y[j],1,A[i,j])
  elif name=='KP':
   def rec(cards,h,s,xy,prob):
    if h in ('cc','bf','cbf','bc','cbc'):
     v={'cc':np.sign(cards[0]-cards[1]),'bf':1,'cbf':-1,'bc':2*np.sign(cards[0]-cards[1]),'cbc':2*np.sign(cards[0]-cards[1])}[h];end(*xy,prob,v);return
    acts=('f','c') if h.endswith('b') else ('c','b')
    for i,a in enumerate(seq(s,(h,cards[s]),xy[s],2)):
     q=list(xy);q[s]=a;rec(cards,h+acts[i],1-s,q,prob)
   for cards in itertools.permutations(range(3),2):rec(cards,'',0,[0,0],1/6)
  else:
   def rec(cards,board,h,s,xy,prob,chips,raises,checked):
    other=1-s; owing=chips[other]-chips[s];acts=(['f'] if owing else [])+['c']+(['r'] if raises<2 else [])
    for a,z in zip(acts,seq(s,(h,board,cards[s]),xy[s],len(acts))):
     q=list(xy);q[s]=z;c=list(chips)
     if a=='f':end(*q,prob,min(chips)*(1 if s==1 else -1));continue
     c[s]+=owing
     if a=='r':
      c[s]+=2 if board<0 else 4;rec(cards,board,h+'r',other,q,prob,c,raises+1,False)
     elif owing or checked:
      if board<0:
       for b in range(3):
        n=2-cards.count(b)
        if n:rec(cards,b,h+'c/'+str(b),0,q,prob*n/4,c,0,False)
      else:
       v=c[0]*np.sign((cards[0]+3*(cards[0]==board))-(cards[1]+3*(cards[1]==board)));end(*q,prob,v)
     else:rec(cards,board,h+'c',other,q,prob,c,raises,True)
   for a,b in np.ndindex(3,3):rec((a,b),-1,'',0,[0,0],2*(2-(a==b))/30,[1,1],0,False)
  i,j,v=zip(*entries);self.A=sp.coo_matrix((v,(i,j)),shape=self.n).tocsr();self.E=[];self.b=[]
  for s in range(2):
   e=sp.lil_matrix((len(self.groups[s])+1,self.n[s]));e[0,0]=1
   for k,(par,aa) in enumerate(self.groups[s],1):e[k,par]=-1;e[k,aa]=1
   self.E.append(e.tocsr());self.b.append(np.r_[1.,np.zeros(len(self.groups[s]))])
  self.roots=[aa for par,aa in self.groups[0] if par==0];self.ri=np.concatenate(self.roots);self.np=len(self.ri)
  keep=np.r_[True,[par!=0 for par,_ in self.groups[0]]];P=sp.coo_matrix((np.ones(self.np),(np.arange(self.np),self.ri)),shape=(self.np,self.n[0])).tocsr()
  self.obj=np.r_[np.zeros(self.n[0]),-self.b[1]];self.ub=sp.hstack([-self.A.T,self.E[1].T],format='csr');self.bounds=[(0,None)]*self.n[0]+[(None,None)]*len(self.b[1]);
  self.eq=sp.hstack([self.E[0],sp.csr_matrix((len(self.b[0]),len(self.b[1])))],format='csr');ep=sp.vstack([self.E[0][keep],P]);self.pin_eq=sp.hstack([ep,sp.csr_matrix((ep.shape[0],len(self.b[1])))],format='csr');self.pin_b=self.b[0][keep]
  self.vstar,self.xstar,_,_=self.solve();self.pstar=self.xstar[self.ri];self.beh=self.behavior(self.xstar)
  self.arr=[]
  for s in range(2):
   gs=sorted(self.groups[s],key=lambda t:t[0]);self.arr.append((np.array([p for p,a in gs],np.int64),np.concatenate([a for p,a in gs]),np.r_[0,np.cumsum([len(a) for p,a in gs])].astype(np.int64)))
 def solve(self,p=None):
  eq,b=(self.eq,self.b[0]) if p is None else (self.pin_eq,np.r_[self.pin_b,p]); r=linprog(self.obj,A_ub=self.ub,b_ub=np.zeros(self.n[1]),A_eq=eq,b_eq=b,bounds=self.bounds,method='highs');assert r.success,r.message
  return -r.fun,r.x[:self.n[0]],-r.eqlin.marginals[-self.np:] if p is not None else None,r.ineqlin.residual
 def behavior(self,x):
  b=np.zeros_like(x);b[0]=1
  for par,aa in self.groups[0]:b[aa]=x[aa]/x[par] if x[par]>1e-10 else 1/len(aa)
  return b
 def random(self,rng):
  b=np.ones(self.n[0]);
  for par,aa in self.groups[0]:b[aa]=rng.dirichlet(np.ones(len(aa)))
  return b
 def center(self,g):
  g=g.copy();i=0
  for a in self.roots:k=len(a);g[i:i+k]-=g[i:i+k].mean();i+=k
  return g
 def cheap(self,b):
  x=realize(b,*self.arr[0]);y=br(-self.A.T@x,*self.arr[1]);return self.center(back(self.A@y,b,*self.arr[0])[self.ri])
 def proposal(self,b,q,step):
  z=b.copy();i=0
  for a in self.roots:
   k=len(a);v=z[a]+step*q[i:i+k];u=np.sort(v)[::-1];rho=np.flatnonzero(u-(np.cumsum(u)-1)/np.arange(1,k+1)>0)[-1];z[a]=np.maximum(v-(u[:rho+1].sum()-1)/(rho+1),0);i+=k
  return z
@njit
def realize(b,par,aa,starts):
 x=np.zeros_like(b);x[0]=1
 for i,p in enumerate(par):
  for j in range(starts[i],starts[i+1]):a=aa[j];x[a]=x[p]*b[a]
 return x
@njit
def br(g,par,aa,starts):
 v=g.copy();b=np.zeros_like(g);b[0]=1
 for i in range(len(par)-1,-1,-1):
  a=aa[starts[i]]
  for j in range(starts[i]+1,starts[i+1]):
   if v[aa[j]]>v[a]:a=aa[j]
  b[a]=1;v[par[i]]+=v[a]
 return realize(b,par,aa,starts)
@njit
def back(g,b,par,aa,starts):
 v=g.copy()
 for i in range(len(par)-1,-1,-1):
  for j in range(starts[i],starts[i+1]):a=aa[j];v[par[i]]+=b[a]*v[a]
 return v
class Net(nn.Module):
 def __init__(self,n,outs):
  super().__init__();self.body=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU());self.heads=nn.ModuleList(nn.Linear(64,k) for k in outs)
 def forward(self,x):z=self.body(x);return [h(z) for h in self.heads]
def run(name,N=400):
 g=Game(name);rng=np.random.default_rng(42);print(name,'seq',g.n,'root',g.np,'v*',g.vstar,flush=True)
 steps=np.array([.03,.15,.6]);X=[];Y=[[],[],[],[]];B=[];t0=time.perf_counter()
 # Constant equilibrium root target deliberately exposes memorization limitation.
 for i in range(N):
  r=g.random(rng);mix=rng.choice([.001,.01,.05,.2,.6,1.]);b=(1-mix)*g.beh+mix*r
  if i%3==0:
   b=g.beh.copy();a=g.roots[rng.integers(len(g.roots))];b[a]=(1-mix)*b[a]+mix*r[a]
  elif i%3==1:b[g.ri]=(1-mix)*g.pstar+mix*r[g.ri]
  v,x,dual,slack=g.solve(b[g.ri]);q=g.cheap(b);delta=[g.solve(g.proposal(b,q,s)[g.ri])[0]-v for s in steps]
  X.append(np.r_[b[1:],q]);Y[0].append([v]);Y[1].append(g.pstar);Y[2].append(np.r_[g.center(dual),slack]);Y[3].append(delta);B.append(b)
 X=np.array(X,np.float32);Y=[np.array(y,np.float32) for y in Y];G=Y[3];B=np.array(B);perm=rng.permutation(N);tr,te=perm[:int(.75*N)],perm[int(.75*N):];xm=X[tr].mean(0);xs=X[tr].std(0).clip(.01);X=(X-xm)/xs
 ym=[y[tr].mean(0) for y in Y];ys=[y[tr].std(0).clip(.001) for y in Y];Z=[(y-m)/s for y,m,s in zip(Y,ym,ys)];xt=torch.tensor(X);zt=[torch.tensor(z) for z in Z];torch.manual_seed(42);model=Net(X.shape[1],[y.shape[1] for y in Y]);opt=torch.optim.AdamW(model.parameters(),lr=.002)
 for e in range(120):
  for idx in np.array_split(rng.permutation(tr),10):
   pred=model(xt[idx]);loss=sum((p-z[idx]).square().mean() for p,z in zip(pred,zt));opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():pred=[p.numpy()*s+m for p,s,m in zip(model(xt[te]),ys,ym)]
 mae=[float(np.mean(abs(p-y[te]))) for p,y in zip(pred,Y)];base=[float(np.mean(abs(m-y[te]))) for m,y in zip(ym,Y)];truth=G[te];gpred=pred[3];
 price=max(float(np.quantile(np.maximum(0,G[tr].max(1)),.5)),1e-6);net=np.c_[np.zeros(len(te)),truth-price];pn=np.c_[np.zeros(len(te)),gpred-price];choice=pn.argmax(1);best=net.argmax(1);fixed=int(np.argmax(np.mean(G[tr],axis=0)))+1;ar=np.arange(len(te));gross=np.c_[np.zeros(len(te)),truth]
 t=time.perf_counter()
 for b in B[te]:q=g.cheap(b);g.proposal(b,q,steps[fixed-1])
 baseline_us=(time.perf_counter()-t)/len(te)*1e6;t=time.perf_counter()
 with torch.no_grad():
  for b in B[te]:
   q=g.cheap(b);xx=torch.tensor((np.r_[b[1:],q].astype(np.float32)-xm)/xs);p=model(xx)[3].numpy()*ys[3]+ym[3];a=np.argmax(np.r_[0,p-price]);
   if a:g.proposal(b,q,steps[a-1])
 learned_us=(time.perf_counter()-t)/len(te)*1e6
 res=dict(game=name,seq=g.n,root=g.np,value=g.vstar,pstar=g.pstar.tolist(),N=N,mae=mae,constant_mae=base,dual_mae=float(np.mean(abs(pred[2][:,:g.np]-Y[2][te,:g.np]))),dual_constant=float(np.mean(abs(ym[2][:g.np]-Y[2][te,:g.np]))),slack_mae=float(np.mean(abs(pred[2][:,g.np:]-Y[2][te,g.np:]))),slack_constant=float(np.mean(abs(ym[2][g.np:]-Y[2][te,g.np:]))),price=price,always_gain=float(truth[:,fixed-1].mean()),learned_gain=float(gross[ar,choice].mean()),oracle_gain=float(gross[ar,best].mean()),always_net=float(net[:,fixed].mean()),learned_net=float(net[ar,choice].mean()),oracle_net=float(net[ar,best].mean()),learned_stop=float((choice==0).mean()),oracle_stop=float((best==0).mean()),learned_worse=float((gross[ar,choice]<-1e-8).mean()),always_worse=float((truth[:,fixed-1]<-1e-8).mean()),baseline_us=baseline_us,learned_us=learned_us,elapsed=time.perf_counter()-t0)
 print(json.dumps(res),flush=True);return res
if __name__=='__main__':
 results=[]
 for name in ['MP','RPS','RPS*','KP','LP']:
  results.append(run(name));Path('/mnt/data/negamix_four_head_results.json').write_text(json.dumps(results,indent=2))
