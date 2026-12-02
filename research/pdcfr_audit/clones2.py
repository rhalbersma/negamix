# SPDX-License-Identifier: BSL-1.0
import numpy as np, sys
sys.path.insert(0,'.')
from clones import run
rng=np.random.default_rng(3)
games=[]
for trial in range(60):
    n,m=rng.integers(2,6,2); M=rng.normal(size=(n,m))
    mx=10.**rng.integers(0,8,n); my=10.**rng.integers(0,8,m)
    games.append((M,mx,my))
cps={10**3,10**4,10**5,10**6}
for tr in (45,38,58):
    M,mx,my=games[tr]
    print('trial',tr,'mult x',mx,'mult y',my)
    for e in (0.25,0.5,1.0):
        o=run(M,mx**e,my**e,10**6,cps)
        print(f'  mult^{e}: sqrt(total actions)={np.sqrt((mx**e).sum()+(my**e).sum()):.0f}  '+'  '.join(f'T={t:.0e} NC={o[t][0]:.2e}' for t in sorted(o)))
