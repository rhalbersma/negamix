"""Spectral controls for exact moving-magnet MMD. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import json
from pathlib import Path
import resource
import time

from numba import njit
import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import expit, log_softmax, logit

from kuhn_ladder import EQUILIBRIUM, metric, tree
from matrix_ladder import GAMES, log_normalize, nashconv


def coupled(K, eta, alpha, gamma):
    identity = np.eye(len(K))
    c = 1 / (1 + eta * alpha)
    P, M = c * (identity + eta * K), (1 - c) * identity
    return np.block([[P, M], [gamma * P, (1 - gamma) * identity + gamma * M]])


def mode_radius(lambdas, eta, alpha, gamma):
    c = 1 / (1 + eta * alpha)
    a = c * (1 + eta * np.asarray(lambdas))
    trace = a + 1 - gamma * c
    square = np.sqrt(trace**2 - 4 * (1 - gamma) * a + 0j)
    return np.maximum(abs(trace + square), abs(trace - square)) / 2


def single_mode(omega, dimensionless_step=20.):
    d = dimensionless_step
    c = 2 / (1 + d + np.hypot(1, d))
    eta = d / omega
    return eta, (1/c - 1)/eta, 1 - 1/(2-c)


def matrix_kernel(A, p):
    C = np.column_stack((np.eye(len(p)-1), -np.ones(len(p)-1)))
    D = (np.diag(p) - np.outer(p, p))[:, :-1]
    zero = np.zeros((len(p)-1, len(p)-1))
    return np.block([[zero, C @ A @ D], [-C @ A.T @ D, zero]])


def kuhn_face(bluff):
    p = EQUILIBRIUM.copy()
    p[0, [0, 2]] = [bluff, 3*bluff]
    p[3, 1] = 1/3+bluff
    active = (p > 0) & (p < 1)
    u = logit(p[active])

    def advantages(z):
        policy = p.copy()
        policy[active] = expit(z)
        q, reach = tree(policy)[:2]
        return np.divide(q[..., 1]-q[..., 0], reach, out=np.zeros_like(reach), where=reach>0)

    def derivative(epsilon):
        return np.column_stack([(advantages(u+d)[active]-advantages(u-d)[active])/(2*epsilon)
                                for d in np.eye(len(u))*epsilon])

    K = derivative(1e-5)
    check = float(np.max(abs(K-derivative(1e-4))))
    q, reach = tree(p)[:2]
    tangent = np.array([1/(bluff*(1-bluff)), 3/(3*bluff*(1-3*bluff)), 0., 0.,
                        1/(p[3,1]*(1-p[3,1]))])
    assert len(u) == len(tangent) and np.linalg.norm(K@tangent) < 1e-8
    gaps = (2*p[~active]-1) * advantages(u)[~active]
    return p, active, u, advantages, K, check, gaps, reach


@njit
def kuhn_run(p, rho, eta, alpha, gamma, horizon):
    logp = np.log(np.stack((1-p,p),axis=-1))
    magnet = np.log(np.stack((1-rho,rho),axis=-1))
    scores = np.empty(horizon+1)
    orbit = np.empty((horizon+1,4,3))
    for t in range(horizon+1):
        orbit[t] = p
        scores[t] = metric(p)
        if t == horizon:
            break
        q, reach = tree(p)[:2]
        for h in range(4):
            for r in range(3):
                if reach[h,r]>0:
                    logp[h,r] = log_normalize((logp[h,r]+eta*(alpha*magnet[h,r]+q[h,r]/reach[h,r]))/(1+eta*alpha))
                    magnet[h,r] = log_normalize((1-gamma)*magnet[h,r]+gamma*logp[h,r])
        p = np.exp(logp[...,1])
    return scores, orbit, np.exp(magnet[...,1])


@njit
def matrix_run(A, initial, eta, alpha, gamma, horizon, eg):
    policies = np.log(initial)
    magnets = np.full_like(policies, -np.log(initial.shape[1]))
    scores = np.empty(horizon+1)
    for step in range(horizon+1):
        x, y = np.exp(policies)
        scores[step] = nashconv(A,x,y)/2
        if step == horizon:
            break
        gx, gy = A@y, -(A.T@x)
        if eg:
            mx = np.exp(log_normalize(policies[0]+eta*gx))
            my = np.exp(log_normalize(policies[1]+eta*gy))
            gx, gy = A@my, -(A.T@mx)
        for i, g in enumerate((gx,gy)):
            policies[i] = log_normalize((policies[i]+eta*(g+alpha*magnets[i]))/(1+eta*alpha))
            magnets[i] = log_normalize((1-gamma)*magnets[i]+gamma*policies[i])
    return scores, np.exp(policies)


def summary(scores, elapsed, traversals):
    failures = np.flatnonzero(scores > 1e-6)
    hit = 0 if not len(failures) else int(failures[-1]+1)
    first = next((int(i) for i in np.flatnonzero(scores<=1e-6)),None)
    points = np.flatnonzero((scores<1e-4)&(scores>1e-10))
    return dict(best=float(scores.min()), final=float(scores[-1]), trailing_max=float(scores[-100:].max()),
                first=first, sustained=hit if hit <= len(scores)-101 else None,
                rate=float(np.exp(np.polyfit(points,np.log(scores[points]),1)[0])) if len(points)>10 else None,
                seconds=elapsed, traversals=traversals)


def describe(K, params, neutral=0):
    J = coupled(K,*params)
    eigenvalues = np.linalg.eigvals(J)
    values = sorted(abs(eigenvalues),reverse=True)
    return dict(eigenvalues=[[v.real,v.imag] for v in eigenvalues],
                radius=values[neutral], peak_power_2norm=max(float(np.linalg.norm(
                    np.linalg.matrix_power(J,t),ord=2)) for t in range(1,33)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    result = {}
    published=(.1,1.,.05)
    matrix_run(GAMES['pennies'],np.full((2,2),.5),*published,0,False)
    kuhn_run(np.full((4,3),.5),np.full((4,3),.5),*published,0)
    with (args.output/'curves.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['game','method','start','step','exploitability','nashconv'])
        for name,p in [('pennies',np.ones(2)/2),('rps',np.ones(3)/3),
                       ('perturbed',np.array([1.,3.,3.])/7)]:
            A=GAMES[name]
            K=matrix_kernel(A,p)
            omega=max(abs(np.linalg.eigvals(K)))
            trials={'published':published,'normalized-tuned':single_mode(omega),
                    'raw-transfer':single_mode(1/np.sqrt(28)), 'extragradient':(.5/omega,0.,0.)}
            report={}
            for method,params in trials.items():
                control=method=='extragradient'
                details=dict(params=params,spectrum=(None if control else describe(K,params)),runs={})
                if control:
                    J=np.eye(len(K))+params[0]*K+params[0]**2*K@K
                    details['spectrum']=dict(eigenvalues=[[z.real,z.imag] for z in np.linalg.eigvals(J)],
                                             radius=float(max(abs(np.linalg.eigvals(J)))))
                for seed in (42,7,123):
                    p0 = (np.array([[.9,.1],[.7,.3]]) if name=='pennies' and seed==42
                          else np.random.default_rng(seed).dirichlet(np.ones(len(p)),size=2))
                    horizon=60000 if method=='published' else 600
                    clock=time.perf_counter()
                    scores,policy=matrix_run(A,p0,*params,horizon,control)
                    elapsed=time.perf_counter()-clock
                    details['runs'][str(seed)]=dict(summary(scores,elapsed,horizon*(4 if control else 2)),
                                                     initial=p0.tolist(),final_policy=policy.tolist())
                    for t in np.unique(np.r_[np.arange(min(100,horizon+1)),np.geomspace(1,horizon,200).astype(int)]):
                        writer.writerow([name,method,seed,t,scores[t],2*scores[t]])
                report[method]=details
            result[name]=report
        face=[]
        for bluff in (.05,.1,.2,.3):
            p,active,u,adv,K,check,gaps,reach=kuhn_face(bluff)
            eig=np.linalg.eigvals(K)
            relevant=eig[np.abs(eig)>1e-7]
            face.append(dict(bluff=bluff, frequencies=[[z.real,z.imag] for z in eig],
                             active=np.argwhere(active).tolist(),fd_error=check,gaps=gaps.tolist(),
                             zero_reach=int((reach==0).sum())))
        lambdas=np.concatenate([np.asarray([complex(*z) for z in f['frequencies']
                                           if abs(complex(*z))>1e-7]) for f in face])
        positive_gaps=np.concatenate([np.asarray(f['gaps']) for f in face])
        def objective(v):
            eta,alpha,gamma=np.exp(v[0]),np.exp(v[1]),v[2]
            inactive = np.exp(-gamma*eta*positive_gaps.min()/(gamma+eta*alpha))
            return max(float(max(mode_radius(lambdas,eta,alpha,gamma))),inactive)
        optimum=differential_evolution(objective,[(-4,5),(-5,4),(.005,.995)],
                                       seed=42,tol=1e-8)
        eta,alpha,gamma=np.exp(optimum.x[0]),np.exp(optimum.x[1]),optimum.x[2]
        trials={'published':published,'raw-matrix-transfer':single_mode(1/np.sqrt(28)),
                'scaled-matrix-transfer':single_mode(abs(lambdas).max()),
                'kuhn-minimax':(eta,alpha,gamma)}
        report={}
        for method,params in trials.items():
            details=dict(params=params,radius_by_face=[],runs={})
            for f in face:
                p,active,u,adv,K,_,gaps,_=kuhn_face(f['bluff'])
                details['radius_by_face'].append(dict(bluff=f['bluff'],**describe(K,params,neutral=1),
                    inactive_decay=np.exp(-params[2]*params[0]*gaps/(params[2]+params[0]*params[1])).tolist()))
            for seed in (0,42,7,123):
                init=np.full((4,3),.5) if seed==0 else np.random.default_rng(seed).uniform(.1,.9,(4,3))
                horizon=10000
                clock=time.perf_counter()
                scores,orbit,magnet=kuhn_run(init,np.full_like(init,.5),*params,horizon)
                elapsed=time.perf_counter()-clock
                details['runs'][str(seed)]=dict(summary(scores,elapsed,2*horizon),initial=init.tolist(),
                                                 final_policy=orbit[-1].tolist(),final_magnet=magnet.tolist())
                for t in np.unique(np.r_[np.arange(100),np.geomspace(1,horizon,200).astype(int)]):
                    writer.writerow(['kuhn',method,seed,t,scores[t],2*scores[t]])
            report[method]=details
        result['kuhn']=dict(face=face,trials=report,minimax_bound=optimum.fun)
    result['peak_process_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
