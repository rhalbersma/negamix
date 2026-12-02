# SPDX-License-Identifier: BSL-1.0
# Exercise the B / DB acceptance and fallback code paths on the section-5 six-phase witness
# (undiscounted d=1, warm start, multiplicity-weighted row with replication N for row A).
# Feedback is the witness increment, re-centred against the policy actually played.
# Code-path test only: an external feedback sequence, not a game.
import numpy as np
r=[[3,0,2,5,6,6],[3,2,3,5,6,6],[5,5,6,6,5,5],[6,6,5,3,0,3],[6,6,6,3,0,3]]; q=[50,47,83,77,20]; N=1e8
coords=[]; mu=[]
for sh,sc in ((0,1.),(1,.1)):
    for a in range(5):
        c=np.sqrt(q[a])*sc/(np.sqrt(N) if a==0 else 1.); coords.append(np.roll(np.array(r[a],float),sh)*c); mu.append(N if a==0 else 1.)
traj=np.array(coords); mu=np.array(mu)              # traj[k,t] = r_k(t)
v=np.roll(traj,-1,axis=1)-traj
def wmono(b,g):
    f=lambda l:(mu*g)@np.maximum(0,b+l*g)
    if f(1.)>=0: return 1.
    lo,hi=1.,2.
    while f(hi)<0: hi*=2
    for _ in range(100):
        m=(lo+hi)/2
        if f(m)<0: lo=m
        else: hi=m
    return hi
for mode in ('raw','B','DB'):
    R=traj[:,0].copy(); Zp=np.maximum(0,2*traj[:,0]-traj[:,-1]); p=mu*Zp/(mu*Zp).sum()
    acct=0.; D=np.zeros(len(mu)); used=dict(raw=0,half=0,mono=0); amin=0.; Jsum=0.
    for t in range(1,6*400+1):
        ph=(t-1)%6; g=v[:,ph]-(p@v[:,ph])           # re-centred feedback
        b=R; Rn=np.maximum(0,b+g); D+=np.maximum(0,-b-g); m=D.min()
        for rule in (('raw',) if mode=='raw' else ('raw','half','mono')):
            z={'raw':np.maximum(0,Rn+g),'half':np.maximum(0,Rn+.5*g)}.get(rule)
            if rule=='mono': z=np.maximum(0,Rn+wmono(Rn,g)*g)
            pn=mu*z/(mu*z).sum() if (mu*z).sum()>0 else p
            J=pn@g; new=acct+J
            if mode=='raw' or new+(m if mode=='DB' else 0.)>=-1e-12 or rule=='mono': break
        used[rule]+=1; acct=new; amin=min(amin,acct+(m if mode=='DB' else 0.)); p=pn; R=Rn
    print(f'{mode:3s}: final account {acct:+.4f}  min guarded account {amin:+.2e}  rules {used}')
