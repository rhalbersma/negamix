# SPDX-License-Identifier: BSL-1.0
# Alternating PDCFR+ (actual schedule, zero start) on games whose actions are cloned with multiplicities.
# Clones of one action share Q, hence identical R,Z; policy on clone group = mult*Z/sum(mult*Z).
import numpy as np
A,GM=2.3,5
d=lambda p: 0. if p<=0 else p**A/(p**A+1)
def run(M,mx,my,T,cps):
    out={}
    st=[dict(R=np.zeros(len(mu)),p=mu/mu.sum(),mu=mu,avg=np.zeros(len(mu)),ncol=0,s=None) for mu in (mx,my)]
    for t in range(1,T+1):
        w=(t/T)**GM
        for k in (0,1):
            S=st[k]; o=st[1-k]
            q=M@o['p'] if k==0 else -(M.T@o['p'])     # p = group probabilities
            S['avg']+=w*S['p']
            g=q-S['p']@q
            R=np.maximum(0,d(t-1)*S['R']+g); Z=np.maximum(0,d(t)*R+g)
            mass=(S['mu']*Z).sum()
            if S['s'] is not None and mass<S['s']/4: S['ncol']+=1
            S['s']=mass
            S['p']=S['mu']*Z/mass if mass>0 else S['mu']/S['mu'].sum(); S['R']=R
        if t in cps:
            X=st[0]['avg']/st[0]['avg'].sum(); Y=st[1]['avg']/st[1]['avg'].sum()
            out[t]=((M@Y).max()-(X@M).min(), st[0]['ncol'], st[1]['ncol'])
    return out
if __name__=="__main__":
    rng=np.random.default_rng(3)
    cps={1000,10000,100000}
    worst=[]
    for trial in range(60):
        n,m=rng.integers(2,6,2)
        M=rng.normal(size=(n,m))
        mx=10.**rng.integers(0,8,n); my=10.**rng.integers(0,8,m)
        o=run(M,mx,my,100000,cps)
        worst.append((o[100000][0]*100000**.5,o[10000][0]*10000**.5,trial,n,m,o))
    worst.sort(reverse=True)
    for x in worst[:6]:
        print(f"trial {x[2]} {x[3]}x{x[4]}  NC*sqrtT @1e4={x[1]:.3e} @1e5={x[0]:.3e}  collapses(x,y)={x[5][100000][1:]}")
