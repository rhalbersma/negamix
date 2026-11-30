# SPDX-License-Identifier: BSL-1.0
"""Kuhn equilibrium-selection and neutral-coordinate ledger.
Indices 0:3 opening bet, 3:6 call after check-bet, 6:9 bet after check,
9:12 call against opening bet. Each probability denotes action 1.
MMD and R-NaD rows are explicitly restricted-face entropy models, not full-game implementations.
"""
import numpy as np,csv,time
from numba import njit
from scipy.optimize import brentq
@njit
def qvalues(p):
 q=np.zeros((12,2))
 for a in range(3):
  for b in range(3):
   if a==b:continue
   s=1. if a>b else -1.;j=p[a];c=p[3+a];bet=p[6+b];call=p[9+b]
   q[a,0]+=((1-bet)*s+bet*(-1+c*(1+2*s)))/6
   q[a,1]+=(1-call+call*2*s)/6
   q[3+a,0]-=bet/6;q[3+a,1]+=bet*2*s/6
   q[6+b,0]-=(1-j)*s/6;q[6+b,1]+=(1-j)*(1-c*(1+2*s))/6
   q[9+b,0]-=j/6;q[9+b,1]-=j*2*s/6
 return q
@njit
def value(p):
 q=qvalues(p);return np.sum((1-p[:3])*q[:3,0]+p[:3]*q[:3,1])
@njit
def gap(p):
 z=p.copy();q=qvalues(z)
 for i in range(3,6):z[i]=1. if q[i,1]>q[i,0] else 0.
 q=qvalues(z)
 for i in range(3):z[i]=1. if q[i,1]>q[i,0] else 0.
 v=value(z);z=p.copy();q=qvalues(z)
 for i in range(6,12):z[i]=1. if q[i,1]>q[i,0] else 0.
 return (v-value(z))*.5e6
@njit
def coord(r):return r[0,1]-r[0,0]+3*(r[2,1]-r[2,0])+r[4,1]-r[4,0]
@njit
def neutral(g):return g[0,1]-g[0,0]+3*(g[2,1]-g[2,0])+g[4,1]-g[4,0]
@njit
def rm(r):
 p=np.empty(12)
 for i in range(12):
  a=max(0.,r[i,0]);b=max(0.,r[i,1]);p[i]=b/(a+b) if a+b else .5
 return p
@njit
def center(q,p):
 g=q.copy()
 for i in range(12):g[i]-=q[i,0]*(1-p[i])+q[i,1]*p[i]
 return g
@njit
def alpha(p):return (p[0]+3*p[2]+p[4]-1/3)/11
@njit
def avgpolicy(s,w,p):
 out=p.copy()
 for i in range(12):
  if w[i]>0:out[i]=s[i]/w[i]
 return out
@njit
def rnorms(r):return np.array([np.linalg.norm(r[i]) for i in (0,2,4)])
@njit
def fixed(p,restrict):
 if restrict:
  p[1]=0.;p[3]=0.;p[5]=1.;p[7]=0.;p[8]=1.;p[9]=0.;p[11]=1.
 return p
@njit
def isactive(i,restrict):return not restrict or i==0 or i==2 or i==4 or i==6 or i==10
@njit
def ledger_run(mode,restrict,alt,steps):
 p=fixed(np.full(12,.5),restrict);r=np.zeros((12,2))
 if mode==4:
  r[:,:]=.01
 s=np.zeros(12);w=np.zeros(12);C0=coord(r);off=0.;clip=0.;disc=0.;out=np.empty((len(steps),15));last=0
 for kk,T in enumerate(steps):
  for t in range(last+1,T+1):
   # realization-weighted average of coherent pre-update profile
   wt=1. if mode==0 else t*t if mode in (2,3) else float(t)
   for i in range(12):
    reach=1-p[i-3] if 3<=i<6 else 1.;s[i]+=wt*reach*p[i];w[i]+=wt*reach
   q=qvalues(p)
   if mode==4:
    h=r.copy();pred=p.copy()
    for i in range(12):
     if not isactive(i,restrict):continue
     N=np.linalg.norm(r[i]);d=r[i,1]-r[i,0]+q[i,1]-q[i,0]
     if d>=N:h[i,0]=N-d;h[i,1]=N
     elif d<=-N:h[i,0]=N;h[i,1]=N+d
     else:
      u=np.sqrt(2*N*N-d*d);h[i,0]=(u-d)/2;h[i,1]=(u+d)/2
     a=max(0.,h[i,0]);b=max(0.,h[i,1]);pred[i]=b/(a+b) if a+b else .5
    u=qvalues(pred);g=center(u-q,pred);z=h+g;off+=neutral(u);before=coord(z)
    for i in range(12):
     if isactive(i,restrict):r[i]=np.maximum(z[i],0.)
    clip+=coord(r)-before
    p=fixed(rm(r),restrict)
   else:
    for player in range(2):
     if player==1 and alt:q=qvalues(p)
     g=center(q,p) # simultaneous uses old q, but player1 own policy unchanged
     if player==0:off+=neutral(g)
     for i in range(6*player,6*player+6):
      if not isactive(i,restrict):continue
      old=r[i].copy()
      if mode in (2,3):
       a=t**1.5/(t**1.5+1);b=.5
       for j in range(2):r[i,j]*=a if r[i,j]>=0 else b
       if player==0:
        v=1. if i in (0,4) else 3. if i==2 else 0.;disc+=v*((r[i,1]-r[i,0])-(old[1]-old[0]))
      r[i]+=g[i]
      if mode in (1,3):
       before=r[i,1]-r[i,0];r[i]=np.maximum(r[i],0.)
       if player==0:
        v=1. if i in (0,4) else 3. if i==2 else 0.;clip+=v*(r[i,1]-r[i,0]-before)
     if alt or player==1:
      z=fixed(rm(r),restrict)
      if player==0:p[:6]=z[:6]
      else:p=z
   # end
  pa=avgpolicy(s,w,p);norm=rnorms(r);C=coord(r)
  out[kk]=np.array([T,gap(p),gap(pa),alpha(p),alpha(pa),C,off,clip,disc,C-C0-off-clip-disc,norm[0],norm[1],norm[2],p[0],p[2]])
  last=T
 return out
@njit
def entropic_run(mode,steps):
 p=fixed(np.full(12,.5),True);l=np.zeros(12);ref=l.copy();s=np.array([0,2,4,6,10]);out=np.zeros((len(steps),6));last=0
 for kk,T in enumerate(steps):
  for t in range(last+1,T+1):
   q=qvalues(p);g=q[:,1]-q[:,0];lr=.8;reg=.3
   for i in s:
    if mode==0:l[i]=(l[i]+lr*g[i]+lr*reg*ref[i])/(1+lr*reg)
    else:l[i]+=lr*(g[i]-reg*(l[i]-ref[i]))
    p[i]=1/(1+np.exp(-l[i]))
   if mode==0:
    ref=.98*ref+.02*l
   elif t%1000==0:ref=l.copy()
  out[kk]=np.array([T,gap(p),alpha(p),l[0]+3*l[2]+l[4],p[0],p[2]]);last=T
 return out
if __name__=='__main__':
 steps=np.array([16,64,256,1024,4096,16384,65536,262144]);labels=['CFR','CFR+','DCFR','DCFR+','IREG']
 with open('/mnt/data/kuhn_selection.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['mode','restricted','alternating','iterations','current_microante','avg_microante','current_alpha','average_alpha','neutral','off_face','clip','discount','ledger_error','norm_J','norm_K','norm_C','current_J','current_K'])
  for rest in (True,False):
   for m in range(5):
    for alt in ((True,False) if m<4 else (False,)):
     a=ledger_run(m,rest,alt,steps);w.writerows([[labels[m],rest,alt,*row] for row in a]);print(labels[m],rest,alt,a[-1],flush=True)
 with open('/mnt/data/kuhn_entropy_selection.csv','w') as f:
  w=csv.writer(f);w.writerow(['model','iterations','gap_microante','alpha','neutral','J','K'])
  for m in range(2):
   a=entropic_run(m,steps);w.writerows([[['MMD restricted logit magnet','RNaD restricted logit reference'][m],*row] for row in a]);print('entropy',m,a[-1],flush=True)
 f=lambda p:np.log(p/(1-p));a=brentq(lambda a:f(a)+3*f(3*a)+f(1/3+a),1e-10,1/3-1e-10);print('entropy prediction',a)
