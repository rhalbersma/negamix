# SPDX-License-Identifier: BSL-1.0
# Minimal alternating CFR-D test: half-street bluff, horizon cut after P1's bet/check.
# P1 trunk: rows H, L (check, bet), PDCFR+ alpha 2.3, gamma 5, alternating (P1 then P2).
# Continuation at the bet state: P2 call probability phi. A "nested solve" at P1 range r returns
# the exact continuation equilibrium = P2's best response to the posterior h = r_H/(r_H+r_L)
# (tie or zero range -> selection rule SEL). P1's boundary values are P1's typed values vs that phi.
# Each round has two solves: seat 0's (at p0^t) and seat 1's (at p0^{t+1}).
#   own   : P2's deployed continuation accumulates phi from seat 1's own solve (as in S2)
#   cross : P2's deployed continuation accumulates phi from seat 0's solve, i.e. the
#           continuation P1's values were computed against (CFR-D consistent)
import numpy as np, sys
A,G=2.3,5
d=lambda p: 0. if p<=0 else p**A/(p**A+1)
CHK={'H':1.,'L':-1.}; CALL={'H':2.,'L':-2.}; FOLD=1.
def br_phi(rH,rL,sel):
    m=rH+rL
    if m<=0: return sel
    h=rH/m; v=-2*h+2*(1-h)           # P2's payoff of calling minus... P2 call: -(h*2 + (1-h)*(-2)); fold: -1
    call=-(2*h-2*(1-h)); fold=-1.
    if abs(call-fold)<1e-15: return sel
    return 1. if call>fold else 0.
def nashconv(bet,phi):
    # P1 BR vs phi: each type max(check, bet value); P2 BR vs P1 average: max over call/fold
    v1=0.5*sum(max(CHK[t], phi*CALL[t]+(1-phi)*FOLD) for t in 'HL')
    u1=0.5*sum((1-bet[t])*CHK[t]+bet[t]*(phi*CALL[t]+(1-phi)*FOLD) for t in 'HL')
    # P2 best response: choose call or fold given unnormalized ranges
    rb={t:0.5*bet[t] for t in 'HL'}
    def u1_given(ph): return 0.5*sum((1-bet[t])*CHK[t] for t in 'HL')+sum(rb[t]*(ph*CALL[t]+(1-ph)*FOLD) for t in 'HL')
    v2=-min(u1_given(0.),u1_given(1.))
    return v1+v2
def run(T,mode,sel):
    R={t:np.zeros(2) for t in 'HL'}; p={t:np.array([.5,.5]) for t in 'HL'}
    num={t:np.zeros(2) for t in 'HL'}; phi_num=0.; phi_den=0.
    for t in range(1,T+1):
        f=((t-1)/t)**G; dp,dc=d(t-1),d(t)
        # seat 0 update: solve at p0^t
        phi_a=br_phi(.5*p['H'][1],.5*p['L'][1],sel)
        newp={}
        for ty in 'HL':
            num[ty]=f*num[ty]+p[ty]          # P1 rows are roots: own reach 1
            q=np.array([CHK[ty], phi_a*CALL[ty]+(1-phi_a)*FOLD])
            g=q-p[ty]@q; b=dp*R[ty]; R[ty]=np.maximum(0,b+g); z=np.maximum(0,dc*R[ty]+g)
            newp[ty]=z/z.sum() if z.sum()>0 else np.array([.5,.5])
        p=newp
        # seat 1 update: solve at p0^{t+1}
        phi_b=br_phi(.5*p['H'][1],.5*p['L'][1],sel)
        phi_used = phi_b if mode=='own' else phi_a
        phi_num=f*phi_num+phi_used; phi_den=f*phi_den+1.
    bet={ty:num[ty][1]/num[ty].sum() for ty in 'HL'}
    return nashconv(bet,phi_num/phi_den), bet, phi_num/phi_den
for sel in (0., 2/3, 1.):
    for T in (100,1000,10000):
        a=run(T,'own',sel); b=run(T,'cross',sel)
        print(f'sel={sel:.3f} T={T:6d}  own: NC={a[0]:.3e} (bet L {a[1]["L"]:.4f}, phi {a[2]:.4f})   cross: NC={b[0]:.3e} (bet L {b[1]["L"]:.4f}, phi {b[2]:.4f})')
