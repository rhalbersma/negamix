"""Finite exact root-observability and elimination probes. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import root

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy, forward, Node, compile_tree
from pinned_root_oracle import PinnedOracle
from root_security_geometry import RootGeometry
from root_observability import Face, Product, jacobian, observe, schur_study
from run_generic_negamix import assumptions
from run_negamix_implicit import write
from spectral_control import coupled, mode_radius


PARAMS=(.1,1.,.05)
GRID=(0, 1, 4, 16, 64, 256, 1024)


def study(name, game, p, oracle, out, variable=None):
    start = perf_counter()
    face = Face(game, p, oracle.rows, variable=variable)
    if not len(face.z):
        return
    f = face.forces(face.z)
    z = np.r_[face.z, face.z]
    k = jacobian(face.forces, face.z)
    j = coupled(k,*PARAMS)
    validation = jacobian(lambda x: face.transition(x, PARAMS), z)
    observed = observe(j, face.root, GRID)
    write(out, dict(section='face', game=name, coordinates=len(k),
                    root_coordinates=len(face.root), force_residual=float(np.max(abs(f))),
                    linearization_error=float(np.max(abs(validation-j))),
                    inactive=int(np.sum((p==0) & (np.arange(p.shape[1])[None,:]
                                                 <game.counts[:,None]))),
                    schur=schur_study(k, face.root), **observed,
                    seconds=perf_counter()-start))
    if name not in GAMES_ORDER or name in ('pennies', 'perturbed'):
        # Fixed reference magnet solves a regularized game. A nonzero force
        # can balance the entropy term at its self-consistent policy.
        magnet = face.z+np.random.default_rng(42).normal(0., .3, len(face.z))
        q = root(lambda x: face.forces(x)-(x-magnet),face.z)
        if q.success:
            h = jacobian(face.forces,q.x)
            pr = face.unpack(q.x)
            write(out, dict(section='fixed-magnet-qre',game=name,
                            residual=float(np.max(abs(q.fun))),
                            nash_force=float(np.linalg.norm(face.forces(q.x))),
                            loss_micro=oracle.loss(pr)[0]*1e6,
                            radius=float(max(abs(np.linalg.eigvals((np.eye(len(h))+.1*h)/1.1))))))
    # Initial directions chosen using singular vectors of power/projected power.
    # Measure actual root security, not just its coordinate norm.
    m0=j.shape[0]//2
    for direction in ('global-slow', 'root-visible', 'tail-only'):
        if direction=='tail-only':
            tail=np.setdiff1d(np.arange(m0), face.root)
            if not len(tail):
                continue
            d=np.zeros(len(j))
            d[tail]=np.random.default_rng(43).normal(size=len(tail))
        elif direction=='root-visible':
            if not len(face.root):
                continue
            d=np.linalg.svd(np.linalg.matrix_power(j,16)[face.root],full_matrices=False)[2][0]
        else:
            d=np.linalg.svd(np.linalg.matrix_power(j,64),full_matrices=False)[2][0]
        d=d/np.linalg.norm(d)
        for amplitude in (1e-3, .03):
            cur=z+amplitude*d
            linear=amplitude*d
            reference=z.copy()
            for step in range(129):
                if step in (0,1,4,16,64,128):
                    p1=face.unpack(cur[:m0])
                    baseline=face.unpack(reference[:m0])
                    change=cur-reference
                    write(out, dict(section='perturbation',game=name,direction=direction,
                                    amplitude=amplitude,t=step,
                                    root_norm=float(np.linalg.norm(change[face.root])),
                                    global_norm=float(np.linalg.norm(change)),
                                    linear_error=float(np.linalg.norm(change-linear)),
                                    pinned_micro=oracle.loss(p1)[0]*1e6,
                                    reference_micro=oracle.loss(baseline)[0]*1e6,
                                    exploit_micro=float(.5e6*best_responses(p1,game.data).sum())))
                if step<128:
                    cur=face.transition(cur,PARAMS)
                    reference=face.transition(reference,PARAMS)
                    linear=j@linear


def controlled(out):
    for eps in (.3,.03,.003,1e-5):
        for ratio in (0.,.5,1.):
            d=ratio*np.sqrt(eps)
            kernel=np.array([[1.,d],[d,eps]])
            tail=d*d/eps
            # Effective operator multiplier after eliminating descendants.
            # Two independent tail channels can each contribute 1/2.
            write(out,dict(section='analytic',epsilon=eps,coupling=d,
                           eig=np.linalg.eigvalsh(kernel).tolist(),
                           correction=tail,schur=1-tail,
                           uncoupled_tail_radius=float(mode_radius(1j*eps/np.sqrt(3),*PARAMS)),
                           two_channel_schur=1-2*tail))
    for left,right in ((0.,0.),(.6,0.),(0.,.6),(.6,.6)):
        enter=Node(-2,((.5,Node(-1,payoff=-1+2*left)),(.5,Node(-1,payoff=-1+2*right))))
        initial=Node(0,((1.,Node(-1,payoff=0.)),(1.,enter)),info='root',observation=0)
        choice=compile_tree(initial,np.eye(1),1.)
        oracle=PinnedOracle(choice)
        write(out,dict(section='joint',left=left,right=right,
                       root_loss=oracle.loss(np.array([[1.,0.]]))[0]))
    rot=np.array([[0.,-1.],[1.,0.]])
    strengths=np.array([.003,.009,.027,.081])
    for ratio in (.5,1.):
        cv=ratio*np.sqrt(strengths/len(strengths))
        kernel=np.block([[np.ones((1,1)),cv[None,:]],[cv[:,None],np.diag(strengths)]])
        kk=np.kron(kernel,rot)
        write(out,dict(section='quotient-schur',game='multi-tail',ratio=ratio,
                       expected=1-ratio**2,**schur_study(kk, [0,1])))
    controls=[
        ('product-fast',Product(epsilon=.3)),('product-slow',Product(epsilon=.003)),
        ('product-coupled',Product(epsilon=.003,coupling=.5*np.sqrt(.003))),
        ('product-singular',Product(epsilon=.003,coupling=np.sqrt(.003))),
        ('product-root-binary',Product(root_actions=2)),
        ('product-tail-binary',Product(tail_actions=2)),
        ('product-depth',Product(epsilon=.003,delay=3)),
        ('product-types',Product(epsilon=.003,types=3)),
    ]
    for name,control in controls:
        g=control.game()
        p=policy(np.ones((len(g.counts),g.data[-1])),g.counts)
        o=PinnedOracle(g,observation=0,seat=0)
        assert o.loss(p)[0]<1e-9
        study(name,g,p,o,out)
        if name in ('product-fast', 'product-slow'):
            face=Face(g,p,o.rows)
            z=face.z.copy()
            # Same seat-0 tail mix after each own action. Own sequence
            # memory remains in the game but this subspace is invariant.
            tail=(g.groups[face.rows,0]>=2)&(g.seats[face.rows]==0)
            z[tail]+=np.where(face.actions[tail]==0,.4,-.4)
            state=np.r_[z,z]
            for i in range(1025):
                if i in (0,1,16,128,1024):
                    pp=face.unpack(state[:len(z)])
                    br=best_responses(pp,g.data)
                    write(out,dict(section='independent-tail',game=name,t=i,
                                   loss_micro=o.loss(pp)[0]*1e6,
                                   exploit_relative=float(.5*br.sum()/control.epsilon),
                                   root_drift=float(np.linalg.norm(pp[o.rows]-p[o.rows]))))
                state=face.transition(state,PARAMS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg=parser.parse_args()
    with gzip.open(arg.output,'wt') as out:
        for name in GAMES_ORDER:
            g=load_game(name)
            o=PinnedOracle(g)
            p=next(p for _,p in assumptions(g,name))
            study(name,g,p,o,out)
            if name in ('kuhn','leduc'):
                chart=RootGeometry(o)
                neutral=policy(np.ones_like(p),g.counts)
                for region, indices in (('root',o.rows),
                                        ('descendants',np.setdiff1d(np.arange(len(p)),o.rows))):
                    base=chart.at(p).security.ineqlin.marginals < -1e-10
                    for mass in (1e-5,1e-3,.03):
                        q=p.copy()
                        q[indices]=(1-mass)*p[indices]+mass*neutral[indices]
                        current=chart.at(q).security.ineqlin.marginals < -1e-10
                        write(out,dict(section='leave-face',game=name,region=region,
                                       mass=mass,new_actions=int(np.sum((p==0)&(q>0))),
                                       dual_support_changes=int(np.sum(current!=base)),
                                       pinned_micro=o.loss(q)[0]*1e6,
                                       exploit_micro=float(.5e6*best_responses(q,g.data).sum())))
            if name=='leduc':
                reach=forward(p,g.data)
                active=np.zeros(len(g.counts))
                for h,i in enumerate(g.data[2]):
                    if i>=0:
                        active[i]+=g.data[3][h]*np.prod(reach[h])
                study('leduc-reached-face',g,p,o,out,variable=active>1e-12)
            print(name,flush=True)
        controlled(out)


if __name__=='__main__':
    main()
