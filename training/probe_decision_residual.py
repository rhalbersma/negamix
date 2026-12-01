"""Local residual, active-support and transient audit. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from decision_cases import cases
from decision_operators import WitnessContext, strict_replacement
from decision_residual import Residual
from generic_neural_tree import best_responses, policy
from pinned_root_oracle import PinnedOracle
from root_equilibrium_replay import orbit
from run_negamix_implicit import write
from spectral_control import coupled


def measure(name, seed, kind, game, p, stream):
    oracle=PinnedOracle(game,observation=0,seat=0)
    context=WitnessContext(game)
    target=oracle.loss(p)[0]
    neutral=policy(np.ones_like(p),game.counts)
    defect=p.copy()
    i=oracle.rows[-1]
    defect[i]=.97*p[i]+.03*neutral[i]
    for label,initial in (('blueprint',p),('root-support-defect',defect)):
        baseline=oracle.loss(initial)[0]
        for method in ('cfr+','dcfr','mmd','moving-magnet','fixed-magnet',
                       'krylov','schur','adjoint'):
            grid=(1,2,4,8,16) if method in ('cfr+','dcfr','mmd','moving-magnet','fixed-magnet') else (2,4,8)
            for effort in grid:
                begin=perf_counter()
                details={}
                force_count=0
                if method in ('cfr+','dcfr','mmd'):
                    s=list(orbit(game,initial,method,(effort,)))[-1]
                    pp=s.current if method=='mmd' else s.average
                    force_count=effort
                else:
                    r=Residual(game,initial,oracle.rows)
                    z=r.z
                    if not len(z):
                        continue
                    if method in ('moving-magnet','fixed-magnet'):
                        m=z.copy()
                        x=z.copy()
                        for _ in range(effort):
                            x=(x+.1*(r.force(x)+m))/1.1
                            if method=='moving-magnet':
                                m=.95*m+.05*x
                        pp=r.face.unpack(x)
                        details=dict(residual_before=float(np.linalg.norm(r.g)),
                                     residual_after=float(np.linalg.norm(r.force(x))))
                    else:
                        mu=.03
                        if method=='krylov':
                            d,info=r.krylov(effort,mu)
                            details['status']=int(info)
                        elif method=='schur':
                            d,extra=r.schur(effort,mu)
                            details.update(extra)
                        else:
                            g=np.zeros_like(initial)
                            g[oracle.rows]=context.upper(initial).coefficients
                            d,extra=r.weighted(g,mu)
                            details.update(extra)
                        pp,metrics=r.steps(d)
                        details.update(metrics)
                    force_count=r.work.force_evaluations
                # One conservative strict replacement probe with the unmodified
                # opponent. Offline oracle calls below are excluded from time.
                candidate=pp.copy()
                candidate[game.seats==1]=initial[game.seats==1]
                upper=context.upper(initial).value(initial[oracle.rows])
                lower,_=context.loss_reply(candidate)
                deployed=candidate if strict_replacement(lower,upper) else initial
                elapsed=perf_counter()-begin
                root_loss=oracle.loss(pp)[0]
                audit=best_responses(pp,game.data)
                write(stream,dict(game=name,seed=seed,kind=kind,start=label,method=method,
                                  effort=effort,seconds=elapsed,critic_sweeps=2*force_count,
                                  br_passes=3 if method=='adjoint' else 2,
                                  starting_loss=baseline,blueprint_loss=target,
                                  root_loss=root_loss,deployed_loss=oracle.loss(deployed)[0],
                                  exploit=float(.5*audit.sum()),
                                  continuation=float(oracle.solve(pp).value+audit[1]),
                                  bound=float(audit.sum()),accepted=deployed is candidate,
                                  support_entries=int(np.sum((initial==0.)&(pp>0.))),**details))


def transient(name,game,p,stream):
    o=PinnedOracle(game,observation=0,seat=0)
    started=perf_counter()
    r=Residual(game,p,o.rows)
    if not len(r.z) or not len(r.root):
        return
    k=np.column_stack([r.tangent(e) for e in np.eye(len(r.z))])
    j=coupled(k,.1,1.,.05)
    z=np.r_[r.z,r.z]
    best=np.linalg.svd(np.linalg.matrix_power(j,8)[r.root],full_matrices=False)[2][0]
    x=z+1e-4*best
    reference=z.copy()

    def move(z):
        p,m=np.split(z,2)
        next_p=(p+.1*(m+r.force(p)))/1.1
        return np.r_[next_p,.95*m+.05*next_p]

    for t in range(17):
        if t in (0,1,4,8,16):
            power=np.linalg.matrix_power(j,t)
            p0=r.face.unpack(reference[:len(r.z)])
            p1=r.face.unpack(x[:len(r.z)])
            lp1=o.loss(p1)[0]
            lp0=o.loss(p0)[0]
            write(stream,dict(section='transient',game=name,t=t,force_norm=float(np.linalg.norm(r.g)),
                              amplification=float(np.linalg.norm(power,2)),
                              root_amplification=float(np.linalg.norm(power[r.root],2)),
                              observed=float(np.linalg.norm((x-reference)[r.root])/1e-4),
                              linear_error=float(np.linalg.norm((x-reference)-1e-4*power@best)),
                              drift=float(np.linalg.norm(reference-z)),
                              pinned_delta=lp1-lp0,critic_sweeps=2*r.work.force_evaluations,
                              seconds=perf_counter()-started))
        if t<16:
            x,reference=move(x),move(reference)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg=parser.parse_args()
    _,_,_,g,p=next(cases())
    for method in ('cfr+','dcfr','mmd'):
        list(orbit(g,p,method,(2,)))
    Residual(g,p,WitnessContext(g).rows).krylov(2,.03)
    with gzip.open(arg.output,'wt') as out:
        for name,seed,kind,g,p in cases():
            if seed!=42 or (kind!='average' and not name.startswith(('rare-','product-'))):
                continue
            if name in ('rare-1','rare-2','product-binary'):
                continue
            measure(name,seed,kind,g,p,out)
            if name in ('perturbed','kuhn','leduc'):
                transient(name,g,p,out)
            print(name,flush=True)


if __name__=='__main__':
    main()
