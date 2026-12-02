# SPDX-License-Identifier: BSL-1.0
# Exact-ish (60-digit decimal) audit of the six-phase witness; finds minimal replication N.
from decimal import Decimal as D, getcontext
from itertools import permutations
getcontext().prec=60
r=[[3,0,2,5,6,6],[3,2,3,5,6,6],[5,5,6,6,5,5],[6,6,5,3,0,3],[6,6,6,3,0,3]]
q=[50,47,83,77,20]
v=[[x[(t+1)%6]-x[t] for t in range(6)] for x in r]
z=[[max(0,2*x[t]-x[(t-1)%6]) for t in range(6)] for x in r]
# validity: accumulator recurrence r_{t+1}=[r_t+v_t]_+ with no clipping needed; centering per phase
assert all(x[(t+1)%6]==max(0,x[t]+v[a][t]) for a,x in enumerate(r) for t in range(6))
copies=[(0,D(1)),(1,D('0.1'))]
def stats(N):
    sN=D(N).sqrt()
    def coord(a,sh,sc): return D(q[a]).sqrt()*sc*(sN if a==0 else 1)
    mass=[sum(coord(a,sh,sc)*z[a][(s-sh)%6] for a in range(5) for sh,sc in copies) for s in range(6)]
    # <x_s, v_t>: replicated coordinate a=0 has N copies of scale coord/sN
    def inner(s,t):
        tot=D(0)
        for a in range(5):
            for sh,sc in copies:
                c=D(q[a])*sc*sc   # N*(coord/sN)^2 = q sc^2 for a=0 too
                tot+=c*z[a][(s-sh)%6]*v[a][(t-sh)%6]
        return tot/mass[s]
    Dm=[[inner(s,t) for t in range(6)] for s in range(6)]
    for t in range(6): assert abs(Dm[t][t])<D('1e-50')   # centering
    J=sum(Dm[(t+1)%6][t] for t in range(6))
    A=[sum(Dm[(t+k)%6][t] for t in range(6)) for k in range(6)]
    C=[[Dm[s][t]+Dm[t][(s-1)%6] for t in range(6)] for s in range(6)]
    val=min(sum(C[s][p[s]] for s in range(6)) for p in permutations(range(6)))
    return J,A,val
lo,hi=1,10**12
while lo<hi:
    m=(lo+hi)//2
    if stats(m)[0]<0: hi=m
    else: lo=m+1
print('minimal N with J<0:',lo, ' J(N-1)=',float(stats(lo-1)[0]),' J(N)=',float(stats(lo)[0]))
for N in (lo, 10**8):
    J,A,val=stats(N)
    print(N,'J',float(J),'A4+A3-J',float(A[4]+A[3]-J),'assign-J',float(val-J))
