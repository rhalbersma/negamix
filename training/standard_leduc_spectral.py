"""Exact rank-isomorphic standard Leduc spectral controls. BSL-1.0."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eig as eig_with_left
from scipy.optimize import differential_evolution, linprog
from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.special import logsumexp

from neural_only import Game, chance
from spectral_control import coupled, kuhn_face, mode_radius
from tabular_leduc import best_response, cfr_step, critic, realization, sequence_arrays, tree_arrays, uniform


def standard(rank_count=3):
    if rank_count not in (3, 13):
        raise ValueError("supported Leduc variants are LP3 and LP13")
    game = Game.__new__(Game)
    game.ch, game.owner, game.pub, game.term = [], [], [], []
    game.groups = [[], []]
    game.seq = [rank_count, rank_count]
    entries = []
    ranks = np.arange(rank_count)

    def visit(round_, actor, chips, raises, checked, board, seq, terminal=None):
        h = len(game.ch)
        game.ch.append([])
        game.owner.append(actor)
        game.pub.append(board)
        game.term.append(np.zeros((rank_count, rank_count)))
        if actor == -1:
            if terminal == 'show':
                strength = ranks + rank_count*(ranks == board)
                payoff = chips[0] * np.sign(strength[:,None] - strength[None,:])
            else:
                payoff = np.full((rank_count, rank_count),min(chips)*(1 if terminal==1 else -1))
            values = chance(board, rank_count)*payoff
            game.term[h] = values
            entries.extend((seq[0]+x,seq[1]+y,values[x,y]) for x,y in zip(*np.nonzero(values)))
            return h
        if actor == -2:
            game.ch[h] = [visit(1,0,chips,0,False,b,seq) for b in ranks]
            return h
        other = 1-actor
        owing = chips[other]-chips[actor]
        starts = []
        actions = []
        if owing:
            actions.append((-1,chips,raises,False,actor))
        paid=list(chips)
        paid[actor]+=owing
        if owing or checked:
            actions.append((-2 if round_==0 else -1,tuple(paid),0,False,'show'))
        else:
            actions.append((other,chips,raises,True,None))
        if raises<2:
            paid[actor]+=(2 if round_==0 else 4)
            actions.append((other,tuple(paid),raises+1,False,None))
        for seat,c,k,check,end in actions:
            child_seq=list(seq)
            child_seq[actor]=game.seq[actor]
            starts.append(game.seq[actor])
            game.seq[actor]+=rank_count
            game.ch[h].append(visit(round_,seat,c,k,check,board,child_seq,end))
        game.groups[actor].append((seq[actor],starts,h))
        return h

    visit(0,0,(1,1),0,False,-1,[0,0])
    game.N=len(game.ch)
    game.ids=np.flatnonzero(np.asarray(game.owner)>=0)
    game.term=np.array(game.term)
    i,j,v=zip(*entries)
    game.matrix=coo_matrix((v,(i,j)),shape=game.seq).tocsr()
    game.E,game.b=[],[]
    for seat,groups in enumerate(game.groups):
        rows,cols,values=list(ranks),list(ranks),[1.]*rank_count
        for h,(parent,starts,_) in enumerate(groups,1):
            for r in ranks:
                for index,coeff in [(parent,-1),*[(start,1) for start in starts]]:
                    rows.append(rank_count*h+r);cols.append(index+r);values.append(coeff)
        size=rank_count*(1+len(groups))
        game.E.append(coo_matrix((values,(rows,cols)),shape=(size,game.seq[seat])).tocsr())
        game.b.append(np.r_[np.ones(rank_count),np.zeros(size-rank_count)])
    return game


def solve(game, epsilon=0.):
    A=game.matrix
    E,F=game.E
    b,d=game.b
    def trembles(groups, size):
        row, col, values = [], [], []
        for parent, starts, _ in groups:
            for start in starts:
                for rank in range(3):
                    i=len(row)//2
                    row.extend((i,i))
                    col.extend((start+rank,parent+rank))
                    values.extend((1.,-epsilon))
        return coo_matrix((values,(row,col)),shape=(len(row)//2,size)).tocsr()
    Dx,Dy=[trembles(groups,size) for groups,size in zip(game.groups,game.seq)]
    nx,ny=A.shape
    obj=np.r_[np.zeros(nx),-d,np.zeros(Dy.shape[0])]
    inequality=vstack([hstack([-A.T,F.T,Dy.T]),
                       hstack([-Dx,csr_matrix((Dx.shape[0],len(d)+Dy.shape[0]))])])
    sol=linprog(obj,A_ub=inequality,b_ub=np.zeros(inequality.shape[0]),
                A_eq=hstack([E,csr_matrix((len(b),len(d)+Dy.shape[0]))]),
                b_eq=b,bounds=[(0,None)]*nx+[(None,None)]*len(d)+[(0,None)]*Dy.shape[0],
                method='highs',options={'primal_feasibility_tolerance':1e-10,
                                        'dual_feasibility_tolerance':1e-10})
    if not sol.success:
        raise RuntimeError(sol.message)
    plans=(sol.x[:nx],-sol.ineqlin.marginals[:ny])
    if not epsilon:
        assert abs(game.br(A@plans[1],0)[0]+game.br(-A.T@plans[0],1)[0])<1e-8
    return plans


def behavior(game, plans, neutral):
    p=neutral.copy()
    for s,groups in enumerate(game.groups):
        for a,starts,h in groups:
            reach=plans[s][a:a+3,None]
            values=np.maximum(0,plans[s][np.array(starts)[None,:]+np.arange(3)[:,None]])
            p[h,:,:len(starts)]=np.divide(values,reach,out=p[h,:,:len(starts)].copy(),where=reach>1e-12)
    return p


def cfr_reference(game, steps, output):
    rows=[sequence_arrays(g) for g in game.groups]
    A=game.matrix
    transpose=A.T.tocsr()
    policies=[uniform(s,n) for s,n in zip(rows,game.seq)]
    regrets=[np.zeros(n) for n in game.seq]
    totals=[np.zeros(n) for n in game.seq]
    mass=0.
    realization(rows[0],policies[0],game.seq[0])
    cfr_step(rows[0],policies[0],regrets[0].copy(),np.zeros(game.seq[0]))
    clock=time.perf_counter()
    with (output/'cfr.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['step','traversals','seconds','current_bb','average_bb','current_nashconv_bb','average_nashconv_bb'])
        for t in range(steps+1):
            x,y=[realization(s,p,len(p)) for s,p in zip(rows,policies)]
            weight=t+1
            mass+=weight
            totals[0]+=weight*x
            totals[1]+=weight*y
            if t%100==0 or t==steps:
                ax,ay=[v/mass for v in totals]
                current=(best_response(rows[0],A@y)+best_response(rows[1],-(transpose@x)))/4
                average=(best_response(rows[0],A@ay)+best_response(rows[1],-(transpose@ax)))/4
                writer.writerow([t,2*t,time.perf_counter()-clock,current,average,2*current,2*average])
            if t==steps:break
            first=cfr_step(rows[0],policies[0],regrets[0],A@y)
            x=realization(rows[0],first,len(first))
            policies=[first,cfr_step(rows[1],policies[1],regrets[1],-(transpose@x))]
    np.savez_compressed(output/'cfr-plans.npz',x=x,y=y,average_x=ax,average_y=ay)
    print('CFR+',current,average,flush=True)


def adaptive_trial(game, neutral, legal, q, steps, output):
    """Estimate the fast payoff modes online. Use only global parameters."""
    with (output/'adaptive.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['seed','step','exploit_bb','seconds','estimation_seconds','q_traversals','eta','alpha','gamma'])
        for seed in (0,42,7):
            rng=np.random.default_rng(seed)
            p=neutral.copy()
            if seed:
                p*=rng.uniform(.3,1.7,p.shape)
                p/=p.sum(-1,keepdims=True).clip(1e-30)
            pl=np.where(legal,np.log(p.clip(1e-300)),-1e300)
            ml=np.where(legal,np.log(neutral.clip(1e-300)),-1e300)
            clock=time.perf_counter()
            estimation=0.;calls=0
            eta,alpha,gamma=.1,1.,.08
            for t in range(steps+1):
                if t%100==0 or t==steps:
                    x,y=game.realization(p)
                    e=(game.br(game.matrix@y,0)[0]+game.br(-game.matrix.T@x,1)[0])/4
                    writer.writerow([seed,t,e,time.perf_counter()-clock,estimation,calls,eta,alpha,gamma])
                if t==steps:break
                if t%250==0:
                    start=time.perf_counter()
                    chart=[]
                    for h in game.ids:
                        for r in range(3):
                            legal_actions=np.flatnonzero(legal[h,r] & (p[h,r]>1e-9))
                            if len(legal_actions)>1:
                                base=legal_actions[np.argmax(p[h,r,legal_actions])]
                                chart.extend((h,r,k,base) for k in legal_actions if k!=base)
                    if len(chart)>8:
                        h,r,k,b=np.asarray(chart).T
                        def gradient(displacement):
                            nonlocal calls
                            logp=pl.copy()
                            logp[h,r,k]+=displacement
                            pp=np.where(legal,np.exp(logp-logsumexp(logp,axis=-1,keepdims=True)),0.)
                            adv=q(pp);calls+=1
                            return adv[h,r,k]-adv[h,r,b]
                        def jvp(vector):
                            epsilon=1e-5/max(1.,np.linalg.norm(vector))
                            return (gradient(epsilon*vector)-gradient(-epsilon*vector))/(2*epsilon)
                        try:
                            eig=eigs(LinearOperator((len(chart),)*2,matvec=jvp,dtype=float),
                                     k=4,v0=np.ones(len(chart)),tol=.02,maxiter=60,return_eigenvectors=False)
                            omega=max(.5,float(max(abs(eig))))
                            eta,alpha=.5/omega,.5*omega
                        except ArpackNoConvergence:
                            eta,alpha=.1,1.
                    estimation+=time.perf_counter()-start
                adv=q(p);calls+=1
                lr=eta
                while True:
                    z=np.where(legal,(pl+lr*(alpha*ml+adv))/(1+lr*alpha),-1e300)
                    z-=logsumexp(z,axis=-1,keepdims=True)
                    candidate=np.where(legal,np.exp(z),0.)
                    if .5*abs(p-candidate).sum(-1).max()<=.1 or lr<1e-7:
                        break
                    lr*=.5
                pl,p=z,candidate
                ml=(1-gamma)*ml+gamma*z
                ml-=logsumexp(ml,axis=-1,keepdims=True)
            print('adaptive',seed,e,estimation,calls,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--tremble',type=float,default=1e-4)
    parser.add_argument('--spectrum-only',action='store_true')
    parser.add_argument('--cfr-only',action='store_true')
    parser.add_argument('--adaptive-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    game=standard()
    if args.cfr_only:
        cfr_reference(game,args.steps,args.output)
        return
    nash=solve(game)
    tree=tree_arrays(game)
    deck=np.array([chance(b) for b in game.pub])
    counts=tree[1]
    legal=np.broadcast_to(np.arange(tree[0].shape[1])[None,None,:]<counts[:,None,None],(game.N,3,tree[0].shape[1]))
    neutral=legal/np.maximum(counts[:,None,None],1)
    ids=game.ids
    interior=solve(game,args.tremble)
    eq=behavior(game,interior,neutral)
    def q(p):
        return 2*critic(p,*tree,game.term,deck)
    q(neutral)
    if args.adaptive_only:
        adaptive_trial(game,neutral,legal,q,args.steps,args.output)
        return
    t=time.perf_counter()
    support=[(h,r,np.flatnonzero(eq[h,r]>2*args.tremble)) for h in ids for r in range(3)]
    rows=[(h,r,a[-1],k) for h,r,a in support for k in a[:-1]]
    h,r,base,action=np.asarray(rows).T
    u=np.log(eq[h,r,action]/eq[h,r,base])
    charts=[(h0,r0,a) for h0,r0,a in support if len(a)>1]
    def advantage(z):
        p=eq.copy()
        p[h,r,action]=np.exp(z)
        for h0,r0,a in charts:
            p[h0,r0,a[-1]]=1.
            p[h0,r0,a]*=eq[h0,r0,a].sum()/p[h0,r0,a].sum()
        g=q(p)
        return g[h,r,action]-g[h,r,base]
    residual=np.max(abs(advantage(u)),initial=0.)
    print("active",len(u),"residual",residual,flush=True)
    K=np.column_stack([(advantage(u+d)-advantage(u-d))/(2e-5) for d in np.eye(len(u))*1e-5])
    eig=np.linalg.eigvals(K)
    omega_check=np.random.default_rng(141).normal(size=len(u))
    omega_check/=np.linalg.norm(omega_check)
    check=np.max(abs(K@omega_check-(advantage(u+1e-4*omega_check)-advantage(u-1e-4*omega_check))/2e-4))
    estimate_seconds=time.perf_counter()-t
    relevant=eig[abs(eig)>1e-7]
    frequencies=abs(relevant.imag[abs(relevant.imag)>1e-7])
    omega=float(max(frequencies,default=1.))
    fastest_kuhn=max(abs(np.linalg.eigvals(kuhn_face(b)[4])).max() for b in (.05,.1,.2,.3))
    kuhn=np.array([148.4125557941952,.5257872498450953,.49420627881086054])
    def objective(v):
        a,b,c=np.exp(v[0])/omega,np.exp(v[1])*omega,v[2]
        return float(max(mode_radius(relevant,a,b,c),default=1.))
    opt_clock=time.perf_counter()
    optimum=differential_evolution(objective,[(-4,5),(-5,4),(.005,.995)],seed=42)
    estimate_seconds+=time.perf_counter()-opt_clock
    trials={'published':(.1,1.,.05),'kuhn-raw':kuhn,'kuhn-scaled':kuhn*[fastest_kuhn/omega,omega/fastest_kuhn,1.],
            'face-minimax':(np.exp(optimum.x[0])/omega,np.exp(optimum.x[1])*omega,optimum.x[2])}
    def score(p):
        x,y=game.realization(p)
        return (game.br(game.matrix@y,0)[0]+game.br(-game.matrix.T@x,1)[0])/4
    results={}
    local={}
    for name,(eta,alpha,gamma) in trials.items():
        J=coupled(K,eta,alpha,gamma)
        modes,left,vectors=eig_with_left(J,left=True,right=True)
        eligible=np.flatnonzero(abs(modes-1)>1e-7)
        leading=eligible[np.argmax(abs(modes[eligible]))]
        perturb=vectors[:,leading].real
        perturb=perturb/np.linalg.norm(perturb)*1e-6
        fixed=np.tile(u,2)
        actual=fixed+perturb
        differences=[];norms=[];modal=[]
        for _ in range(201):
            error=actual-fixed
            differences.append(float(np.linalg.norm(error-perturb)))
            norms.append(float(np.linalg.norm(error)))
            modal.append(float(abs(left[:,leading].conj()@error)))
            zs,ms=np.split(actual,2)
            updated=(zs+eta*(advantage(zs)+alpha*ms))/(1+eta*alpha)
            actual=np.r_[updated,(1-gamma)*ms+gamma*updated]
            perturb=J@perturb
            if np.linalg.norm(perturb)>1e-3:break
        period=np.arange(len(norms))
        factor=float(np.exp(np.polyfit(period,np.log(norms),1)[0]))
        local[name]=dict(radius=float(abs(modes[leading])),observed_factor=factor,
                         observed_modal_factor=float(np.exp(np.polyfit(period,np.log(modal),1)[0])),
                         perturbation_max_error=max(differences),updates=len(norms)-1)
    if args.spectrum_only:
        print('spectrum only',flush=True)
    with (args.output/'curves.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['method','seed','step','traversals','seconds','exploit_bb','exploit_chips','nashconv_bb'])
        for name,(eta,alpha,gamma) in ({} if args.spectrum_only else trials).items():
            method=[]
            for seed in (0,42,7):
                rng=np.random.default_rng(seed)
                p=neutral.copy()
                if seed:
                    p*=rng.uniform(.3,1.7,p.shape)
                    p/=p.sum(-1,keepdims=True).clip(1e-30)
                pl=np.where(legal,np.log(np.maximum(p,1e-300)),-1e300)
                ml=np.where(legal,np.log(np.maximum(neutral,1e-300)),-1e300)
                start=time.perf_counter();tail=[];best=np.inf; trajectory=[]
                for step in range(args.steps+1):
                    if step%100==0 or step==args.steps:
                        e=score(p)
                        writer.writerow([name,seed,step,2*step,time.perf_counter()-start,e,2*e,2*e])
                        best=min(best,e)
                        trajectory.append((step,e))
                        if step>=args.steps-1000:tail.append(e)
                    if step==args.steps:break
                    pl=(pl+eta*(alpha*ml+q(p)))/(1+eta*alpha)
                    pl=np.where(legal,pl,-1e300)
                    pl-=logsumexp(pl,axis=-1,keepdims=True)
                    ml=(1-gamma)*ml+gamma*pl
                    ml-=logsumexp(ml,axis=-1,keepdims=True)
                    p=np.where(legal,np.exp(pl),0.)
                ts,es=np.array(trajectory).T
                use=(ts>=args.steps/2)&(es>1e-10)
                fit=np.polyfit(ts[use],np.log(es[use]),1) if use.sum()>2 else None
                method.append(dict(seed=seed,best=best,final=e,trailing_max=max(tail),seconds=time.perf_counter()-start,
                                   tail_log_fit_factor=float(np.exp(fit[0])) if fit is not None else None,
                                   tail_log_fit_r2=float(np.corrcoef(ts[use],np.log(es[use]))[0,1]**2) if fit is not None else None))
                print(name,seed,e,flush=True)
            results[name]=dict(parameters=[eta,alpha,gamma],dimensionless=[eta*omega,alpha/omega,gamma],
                               predicted_radius=objective([np.log(eta*omega),np.log(alpha/omega),gamma]),runs=method)
    data=dict(value_chips=float(nash[0]@(game.matrix@nash[1])),tree_nodes=game.N,
              active_coordinates=len(u),tremble=args.tremble,face_residual=residual,neutral_modes=len(eig)-len(relevant),
              eigenspectrum=[[z.real,z.imag] for z in eig],jvp_error=check,slow_frequency=float(min(frequencies,default=0.)),
              fast_frequency=omega,estimation_seconds=estimate_seconds,trials=results,local=local)
    (args.output/'summary.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
