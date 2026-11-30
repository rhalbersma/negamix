# SPDX-License-Identifier: BSL-1.0
import numpy as np,time,csv
from kuhn_selection import qvalues,gap

def rm(r):
 p=np.maximum(r,0);s=p.sum(1,keepdims=True);return np.divide(p,s,out=np.full_like(p,1/p.shape[1]),where=s>0)
def center(q,p):return q-(q*p).sum(1,keepdims=True)
def shift(r,q):
 z=r+q;z-=z.max(1,keepdims=True);N=np.linalg.norm(r,axis=1,keepdims=True);lo=np.zeros_like(N);hi=N.copy()
 for _ in range(42):
  a=(lo+hi)/2;big=np.linalg.norm(np.maximum(z+a,0),axis=1,keepdims=True)>N;hi=np.where(big,a,hi);lo=np.where(big,lo,a)
 return z+(lo+hi)/2

def kj(p,d):
 out=np.zeros((12,2));p=p[:,1];d=d[:,1]
 for a in range(3):
  for b in range(3):
   if a==b:continue
   s=1. if a>b else -1.;j=p[a];c=p[3+a];bet=p[6+b];dj=d[a];dc=d[3+a];db=d[6+b];dl=d[9+b]
   out[a,0]+=(db*(-s-1+c*(1+2*s))+bet*dc*(1+2*s))/6
   out[a,1]+=dl*(2*s-1)/6
   out[3+a,0]-=db/6;out[3+a,1]+=db*2*s/6
   out[6+b,0]+=dj*s/6;out[6+b,1]+=(-dj*(1-c*(1+2*s))-(1-j)*dc*(1+2*s))/6
   out[9+b,0]-=dj/6;out[9+b,1]-=dj*2*s/6
 return out

def run():
 rng=np.random.default_rng(42);rows=[]
 for name,A in [('MP',np.array([[1.,-1.],[-1.,1.]])),('RPS',np.array([[0.,-1.,1.],[1.,0.,-1.],[-1.,1.,0.]])),('RPS*',np.array([[0.,-1.,2.],[1.,0.,-2.],[-2.,2.,0.]])),('Kuhn',None)]:
  k=A is None
  Q=(lambda p:qvalues(p[:,1])) if k else (lambda p:np.array([A@p[1],-A.T@p[0]]))
  J=kj if k else (lambda p,d:Q(d))
  E=(lambda p:gap(p[:,1])/1e6) if k else (lambda p:.5*((A@p[1]).max()-(p[0]@A).min()))
  p0=rng.uniform(.25,1.,size=(12,2) if k else (2,len(A)));p0/=p0.sum(1,keepdims=True);d=rng.normal(size=p0.shape);d-=d.mean(1,keepdims=True)
  print(name,'JVP check',np.max(np.abs(J(p0,d)-(Q(p0+1e-4*d)-Q(p0-1e-4*d))/2e-4)),flush=True)
  for mode in ['CFR+','IREG-FD','IREG-JVP']:
   p=p0.copy();r=.1*p/np.linalg.norm(p,axis=1,keepdims=True);s=np.zeros_like(p);w=np.zeros((len(p),1));start=time.perf_counter()
   for t in range(1,4097):
    reach=np.ones_like(w)
    if k:reach[3:6,0]=p[:3,0]
    s+=t*reach*p;w+=t*reach
    q=Q(p)
    if mode=='CFR+':
     n=len(p)//2;r[:n]=np.maximum(r[:n]+center(q,p)[:n],0);p=rm(r);q=Q(p);r[n:]=np.maximum(r[n:]+center(q,p)[n:],0);p=rm(r)
    else:
     h=shift(r,q);pred=rm(h);dif=Q(pred)-q if mode=='IREG-FD' else J(p,pred-p);r=np.maximum(h+center(dif,pred),0);p=rm(r)
    if t in [16,64,256,1024,4096]:
     row=(name,mode,2*t,E(p),E(s/w),time.perf_counter()-start);rows.append(row);print(row,flush=True)
 with open('/mnt/data/order_comparison.csv','w') as f:
  w=csv.writer(f);w.writerow(['game','mode','work_units','current_gap','average_gap','seconds']);w.writerows(rows)
if __name__=='__main__':run()
