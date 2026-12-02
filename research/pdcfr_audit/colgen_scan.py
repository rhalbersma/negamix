# SPDX-License-Identifier: BSL-1.0
# Bounded scan: exhaustive-pricing column generation (cycles with entries <= K) at random b,
# then finite-difference descent from the best few. Records every residual (negative results kept).
import numpy as np, sys, json, time, colgen as C
K=int(sys.argv[1]); nb=int(sys.argv[2]); seed=int(sys.argv[3])
D=C.witness_D(1e8); lib=C.Library(K); rng=np.random.default_rng(seed)
scale=np.abs(D).max()
def f(b): return C.Master(lib,C.target(D,np.r_[0,b])).run()
log=[]
for i in range(nb):
    b=rng.normal(size=5)*scale*rng.uniform(.1,2); r=f(b); log.append((r,b.tolist()))
    print(f'scan {i}: {r:.4e}',flush=True)
log.sort(key=lambda x:x[0])
for r0,b in log[:3]:
    b=np.array(b); r=r0; h=0.05*scale
    for it in range(15):
        g=np.array([(f(b+h*e)-r)/h for e in np.eye(5)])
        if np.linalg.norm(g)==0: break
        step=None
        for lr in (1.,.3,.1,.03):
            bn=b-lr*h*g/np.linalg.norm(g)*5; rn=f(bn)
            if rn<r: step=(bn,rn); break
        if step is None: h/=3; continue
        b,r=step
    print(f'descent from {r0:.4e} -> {r:.4e}',flush=True); log.append((r,b.tolist()))
json.dump(sorted(log)[:10],open(f'scan_K{K}_s{seed}.json','w'))
