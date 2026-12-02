# SPDX-License-Identifier: BSL-1.0
# Exercise B / DB fallback paths (never triggered on the benchmark games) with adversarial
# centered feedback on a single seat-0 row. Checks: account invariant at every step, the
# predictive-error invariant E_t <= G, and which rule was used.
import numpy as np
from safeguards import mono_lambda
A=2.3; d=lambda p: 0. if p<=0 else p**A/(p**A+1)
rng=np.random.default_rng(11); tot=dict(raw=0,half=0,mono=0); worst=dict(acct=0.,dbacct=0.,E=0.)
for trial in range(400):
    n=int(rng.integers(2,25)); R=np.zeros(n); Z=np.zeros(n); p=np.full(n,1/n); G=0.; acct=0.
    Dn=np.zeros(n); dbmode=trial%2==1
    for t in range(1,200):
        b=d(t-1)*R
        best=None
        for _ in range(40):                     # adversary: most negative raw improvement
            q=rng.normal(size=n)*rng.uniform(.1,5); gg=q-p@q
            zr=np.maximum(0,d(t)*np.maximum(0,b+gg)+gg); jr=(zr@gg)/zr.sum() if zr.sum()>0 else 0
            if best is None or jr<best[0]: best=(jr,gg)
        g=best[1]; G=max(G,np.linalg.norm(g))
        Rn=np.maximum(0,b+g); E=np.linalg.norm(Z-b); worst['E']=max(worst['E'],E/G if G>0 else 0)
        wr=((t-1)/t)**5
        Dn=wr*Dn+np.maximum(0,-b-g)+(d(t-1)-wr)*R; m=Dn.min()
        for rule in ('raw','half','mono'):
            bb=d(t)*Rn
            z={'raw':np.maximum(0,bb+g),'half':np.maximum(0,bb+.5*d(t)*g)}.get(rule)
            if rule=='mono': z=np.maximum(0,bb+mono_lambda(bb,g)*g)
            pn=z/z.sum() if z.sum()>0 else p
            new=wr*acct+pn@g
            if (new+(m if dbmode else 0.))>=-1e-12 or rule=='mono': break
        tot[rule]+=1; acct=new
        if dbmode: worst['dbacct']=min(worst['dbacct'],acct+m)
        else: worst['acct']=min(worst['acct'],acct)
        p=pn; R=Rn; Z=z if z.sum()>0 else np.zeros(n)
print('rules used',tot,' min B account',worst['acct'],' min DB account',worst['dbacct'],' max E/G',worst['E'])
