# SPDX-License-Identifier: BSL-1.0
"""Verify local periodic witnesses without allocating replicated actions.

External feedback, undiscounted warm state, NOT self-play convergence tests.
Integer numerators exact; normalized correlations evaluated in double precision.
"""
import math
from fractions import Fraction
from itertools import permutations

r = [[3,0,2,5,6,6], [3,2,3,5,6,6], [5,5,6,6,5,5],
     [6,6,5,3,0,3], [6,6,6,3,0,3]]
q = [50,47,83,77,20]
v = [[row[(t+1)%6]-row[t] for t in range(6)] for row in r]
z = [[max(0,2*row[t]-row[(t-1)%6]) for t in range(6)] for row in r]
assert [sum(q[a]*v[a][t]*z[a][t] for a in range(5))
        for t in range(6)] == [0]*6
H = [sum(q[a]*v[a][t]*z[a][(t+1)%6] for a in range(5))
     for t in range(6)]
assert H == [-47,861,1704,347,1746,2619]
h = [Fraction(H[t])+Fraction(H[(t-1)%6],100) for t in range(6)]
assert h[0] == Fraction(-2081,100)

def evaluate(N):
    mass = [sum(math.sqrt(q[a])*scale*(math.sqrt(N) if a==0 else 1)
                *z[a][(t-shift)%6]
                for a in range(5) for shift,scale in [(0,1),(1,.1)])
            for t in range(6)]
    D = [[sum(q[a]*scale**2*z[a][(s-shift)%6]*v[a][(t-shift)%6]
              for a in range(5) for shift,scale in [(0,1),(1,.1)])
          /mass[s] for t in range(6)] for s in range(6)]
    J = sum(D[(t+1)%6][t] for t in range(6))
    A = [sum(D[(t+k)%6][t] for t in range(6)) for k in range(6)]
    C = [[D[s][t]+D[t][(s-1)%6] for t in range(6)] for s in range(6)]
    val, pi = min((sum(C[s][p[s]] for s in range(6)),p)
                  for p in permutations(range(6)))
    return J,A,val,pi

# Conservative rational bounds for existence at N=10^10.
# At negative phase, mass <= sum of upper integer sqrt bounds times
# max z<=12 times 1.1; the replicated coordinates contribute zero.
# At every positive phase at least one replicated coordinate has
# z>=4, scale>=1/10 and sqrt(q_A)>7.
N=10**10
negative_mass_upper = Fraction(11,10)*12*sum(math.isqrt(a)+1 for a in q)
positive_mass_lower = Fraction(1,10)*7*4*math.isqrt(N)
upper = h[0]/negative_mass_upper + sum(h[1:])/positive_mass_lower
# If this coarse estimate is too loose, increase replication (finite).
while upper >= 0:
    N *= 100
    positive_mass_lower *= 10
    upper = h[0]/negative_mass_upper + sum(h[1:])/positive_mass_lower
assert upper < 0
print("Exact conservative negative-cycle bound", N, upper)
J,A,val,pi=evaluate(10**8)
print("J",J,"lags",A,"assignment",val,pi)
assert J < 0 and A[4]+A[3] < J and val < J
# The last inequalities are numerical checks, not interval certificates.
