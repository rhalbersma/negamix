# SPDX-License-Identifier: BSL-1.0
import numpy as np
A,GM=2.3,5
d=lambda p: 0. if p<=0 else p**A/(p**A+1)
def run(M,T,warm=None,rng=None):
    n,m=M.shape; st=[]
    for k,dim in ((0,n),(1,m)):
        R=np.zeros(dim) if warm is None else warm*rng.random(dim)
        st.append(dict(R=R,Z=np.zeros(dim),p=np.full(dim,1/dim),omp=0.,ap=0.,cost=0.,ncol=0,avg=np.zeros(dim)))
    W=0.; sumJ=0.
    for t in range(1,T+1):
        w=float(t)**GM; W+=w
        for k in (0,1):
            S=st[k]; o=st[1-k]
            q=M@o['p'] if k==0 else -(M.T@o['p'])
            S['avg']+=w*S['p']
            g=q-S['p']@q; b=d(t-1)*S['R']; R=np.maximum(0,b+g); V=S['Z']-b
            Zn=np.maximum(0,d(t)*R+g); s=Zn.sum()
            om=w/s if s>0 else 0.; bt=d(t)**2/(2*(1+d(t)))
            c=max(0.,bt*om-S['ap']*S['omp'])*(V@V)
            if c>0: S['ncol']+=1
            S['cost']+=c; S['omp'],S['ap']=om,(1+d(t))/2
            pn=Zn/s if s>0 else np.full(len(Zn),1/len(Zn))
            if k==0: sumJ+=w*(pn@g)
            S['R'],S['Z'],S['p']=R,Zn,pn
    X=st[0]['avg']/W; Y=st[1]['avg']/W
    return (M@Y).max()-(X@M).min(), sumJ/W, st[0]['cost']/W, st[1]['cost']/W, st[0]['ncol'], st[1]['ncol']
rng=np.random.default_rng(11)
for name,M in [('rand 12x12',rng.normal(size=(12,12))),('rand 40x40',rng.normal(size=(40,40))),
               ('int 30x33',rng.integers(-1,2,(30,33)).astype(float)),
               ('sparse 50x50',rng.normal(size=(50,50))*(rng.random((50,50))<.1))]:
    for T in (1000,20000):
        nc,J,cx,cy,nx,ny=run(M,T)
        print(f'{name:12s} T={T:6d} NC={nc:.2e} avgJ={J:+.2e} collapse cost x={cx:.2e} y={cy:.2e} #collapse steps x={nx} y={ny}')
