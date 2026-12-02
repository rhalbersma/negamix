# SPDX-License-Identifier: BSL-1.0
# Alternating PDCFR+ on Kuhn poker: checks PD identity, J = sum r_new j, sec-4 activation factorization,
# sec-1 ledger, sec-7 reduced-cost NashConv identity. Exact recurrence of apply_seat.
import numpy as np, itertools
ALPHA,GAMMA=2.3,5
disc=lambda p: 0. if p<=0 else p**ALPHA/(p**ALPHA+1)
deals=[(a,b) for a in range(3) for b in range(3) if a!=b]
# info sets: player -> list of (card,hist); actions 2 each
IS={0:[(c,h) for c in range(3) for h in ('','cb')],1:[(c,h) for c in range(3) for h in ('c','b')]}
idx={pl:{I:i for i,I in enumerate(IS[pl])} for pl in (0,1)}
parent={0:{},1:{}}
for c in range(3):
    parent[0][(c,'')]=None; parent[0][(c,'cb')]=((c,''),0)
    parent[1][(c,'c')]=None; parent[1][(c,'b')]=None
def term(h,cards):
    win=1 if cards[0]>cards[1] else -1
    return {'cc':win,'bf':1,'bc':2*win,'cbf':-1,'cbc':2*win}.get(h)
def walk(pol,pl,cards,h,reach_other,own_reach,Q,V,u0):
    """returns value for player pl under pol; accumulates Q (cf values) for pl's infosets."""
    t=term(h,cards)
    if t is not None: return t if pl==0 else -t
    mover=len(h)%2
    I=(cards[mover],h); p=pol[mover][idx[mover][I]]
    acts=['c','b'] if h in ('','c') else ['f','c']
    vals=[]
    for ai,a in enumerate(acts):
        if mover==pl: vals.append(walk(pol,pl,cards,h+a,reach_other,own_reach*p[ai],Q,V,u0))
        else: vals.append(walk(pol,pl,cards,h+a,reach_other*p[ai],own_reach,Q,V,u0))
    val=p@np.array(vals)
    if mover==pl:
        Q[idx[pl][I]]+=reach_other*np.array(vals)
    return val
def cfv(pol,pl):
    Q=np.zeros((6,2)); v=0
    for cards in deals: v+=walk(pol,pl,cards,'',1/6,1.,Q,None,None)
    return Q,v
def realization(pp,pl):
    r=np.zeros(6); x=np.zeros((6,2))
    for I,i in idx[pl].items():
        par=parent[pl][I]; r[i]=1. if par is None else x[idx[pl][par[0]],par[1]]
        x[i]=r[i]*pp[i]
    # order: parents before children holds since '' before 'cb' in IS lists
    return r,x
def payoff(pol):  # u for player 0
    return cfv(pol,0)[1]
def u_plan(xplan,yplan):
    # bilinear payoff via behavioral reconstruction is messy; compute via sequence-form sum over terminals
    tot=0
    for cards in deals:
        for h in ('cc','bf','bc','cbf','cbc'):
            sx=1.;sy=1.
            for k,a in enumerate(h):
                hist=h[:k]; mover=k%2; I=(cards[mover],hist)
                acts=['c','b'] if hist in ('','c') else ['f','c']; ai=acts.index(a)
                if k==len(h)-1 or True:
                    pass
            # sequence weights: last own action at each player
            xs=[(k,a) for k,a in enumerate(h) if k%2==0]; ys=[(k,a) for k,a in enumerate(h) if k%2==1]
            def seqw(plan,seq,pl):
                if not seq: return 1.
                k,a=seq[-1]; hist=h[:k]; I=(cards[pl],hist)
                acts=['c','b'] if hist in ('','c') else ['f','c']
                return plan[idx[pl][I],acts.index(a)]
            tot+=seqw(xplan,xs,0)*seqw(yplan,ys,1)*term(h,cards)/6
    return tot
class Seat:
    def __init__(s): s.p=np.full((6,2),.5); s.R=np.zeros((6,2)); s.Z=None
rng=np.random.default_rng(0)
S=[Seat(),Seat()]; T=3000
w=np.arange(1,T+1,dtype=float)**GAMMA; W=w.sum()
hist={pl:dict(g=[],k=[],xplan=[],xplan_new=[]) for pl in (0,1)}
worst=dict(PD=0,Jdecomp=0,Afact=0)
for t in range(1,T+1):
    for pl in (0,1):
        pol=[S[0].p,S[1].p]
        Q,_=cfv(pol,pl); s=S[pl]
        g=Q-(s.p*Q).sum(1,keepdims=True)
        b=disc(t-1)*s.R; R=np.maximum(0,b+g); k=np.maximum(0,-b-g)
        Zn=np.maximum(0,disc(t)*R+g); m=Zn.sum(1,keepdims=True)
        pn=np.where(m>0,Zn/np.where(m>0,m,1),.5)
        r_old,x_old=realization(s.p,pl); r_new,x_new=realization(pn,pl)
        # PD identity for random comparator plan and for x_new
        zb=rng.dirichlet([1,1],6); _,zplan=realization(zb,pl)
        opp=[S[0].p,S[1].p]
        def u_pl(plan):
            return u_plan(plan,realization(opp[1],1)[1]) if pl==0 else -u_plan(realization(opp[0],0)[1],plan)
        worst['PD']=max(worst['PD'],abs((zplan*g).sum()-(u_pl(zplan)-u_pl(x_old))))
        j=(pn*g).sum(1); J=(r_new*j).sum()
        worst['Jdecomp']=max(worst['Jdecomp'],abs(J-(u_pl(x_new)-u_pl(x_old))))
        # sec-4 factorization: sum_I (r_new-r_old) Psi(I) = sum_K r_new(K) <dp(K), D(K)>, arbitrary Psi
        Psi=rng.random(6)
        lhs=((r_new-r_old)*Psi).sum()
        rhs=0
        for I,i in idx[pl].items():
            Dk=np.zeros(2)
            for I2,i2 in idx[pl].items():
                par=parent[pl][I2]
                if par is not None and par[0]==I: Dk[par[1]]+=Psi[i2]
            rhs+=r_new[i]*((pn[i]-s.p[i])@Dk)
        worst['Afact']=max(worst['Afact'],abs(lhs-rhs))
        hist[pl]['g'].append(g); hist[pl]['k'].append(k); hist[pl]['xplan'].append(x_old); hist[pl]['xplan_new'].append(x_new)
        s.R,s.Z,s.p=R,Zn,pn
print('max errors',worst)
# sec 7: NC(Xplus,Ybar) vs reduced-cost formula, plus explicit ledger remainder
Xp=np.tensordot(w,np.array(hist[0]['xplan_new']),1)/W; Yb=np.tensordot(w,np.array(hist[1]['xplan']),1)/W
def best_resp(pl,opp_plan):
    # max over pure plans of own utility = recursive over sequence tree using linear payoff
    best=-1e9
    for choice in itertools.product([0,1],repeat=6):
        bb=np.array([[1-c,c] for c in choice],float); _,pl_plan=realization(bb,pl)
        val=u_plan(pl_plan,opp_plan) if pl==0 else -u_plan(opp_plan,pl_plan)
        best=max(best,val)
    return best
NC=best_resp(0,Yb)+best_resp(1,Xp)
def redcost(c,plan,pl):
    m={}
    for I in reversed(IS[pl]):
        i=idx[pl][I]; tot=c[i].copy()
        for I2 in IS[pl]:
            par=parent[pl][I2]
            if par is not None and par[0]==I: tot[par[1]]+=m[I2]
        m[I]=tot.min(); lam=tot-tot.min()
        m[(I,'lam')]=lam
    return sum((plan[idx[pl][I]]*m[(I,'lam')]).sum() for I in IS[pl])
c0=np.tensordot(w,np.array(hist[0]['k']),1)/W; c1=np.tensordot(w,np.array(hist[1]['k']),1)/W
G0=np.tensordot(w,np.array(hist[0]['g']),1)/W; G1=np.tensordot(w,np.array(hist[1]['g']),1)/W
print(f'T={T} NC={NC:.3e}  reduced-cost formula={redcost(c0,Xp,0)+redcost(c1,Yb,1):.3e}  max|G+c|={max(abs(G0+c0).max(),abs(G1+c1).max()):.2e} (T^-1/2={T**-.5:.1e})')
