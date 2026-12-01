"""Matrix-free residual corrections around a frozen policy. BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from root_observability import Face


@dataclass
class Work:
    force_evaluations: int = 0


class Residual:
    def __init__(self,game,profile,root):
        self.face=Face(game,profile,root)
        self.z=self.face.z.copy()
        self.work=Work()
        self.g=self.force(self.z)
        self.root=self.face.root
        self.tail=np.setdiff1d(np.arange(len(self.z)),self.root)

    def force(self, z):
        self.work.force_evaluations+=1
        return self.face.forces(z)

    def tangent(self, direction):
        norm=np.linalg.norm(direction)
        if not norm:
            return np.zeros_like(direction)
        e=1e-5/norm
        return (self.force(self.z+e*direction)-self.force(self.z-e*direction))/(2*e)

    def steps(self, direction, radius=.25):
        factor=min(1.,radius/max(np.max(abs(direction),initial=0.),1e-30))
        p=self.face.unpack(self.z+factor*direction)
        predicted=self.g+factor*self.tangent(direction)
        observed=self.force(self.z+factor*direction)
        change=float(np.linalg.norm(observed-predicted))
        return p,dict(direction_norm=float(np.linalg.norm(factor*direction)),
                      linearization_error=change, residual_before=float(np.linalg.norm(self.g)),
                      residual_after=float(np.linalg.norm(observed)))

    @staticmethod
    def solve(action, rhs, steps):
        if not len(rhs) or np.linalg.norm(rhs)<1e-14:
            return np.zeros_like(rhs),0
        op=LinearOperator((len(rhs),len(rhs)),matvec=action,dtype=float)
        return gmres(op,rhs,restart=min(steps,len(rhs)),maxiter=1,rtol=1e-8,atol=1e-12)

    def krylov(self, effort, mu):
        def mv(d):
            return self.tangent(d)-mu*d
        return self.solve(mv,-self.g,effort)

    def schur(self, effort, mu):
        r,w=self.root,self.tail
        n=len(self.z)
        if not len(r):
            return np.zeros(n),dict(descendant_status=[])
        basis=np.zeros(n)
        d_stats=[]

        def lift(x,indices):
            v=basis.copy()
            v[indices]=x
            return v

        def d(x):
            return self.tangent(lift(x,w))[w]-mu*x

        tail_0,status=self.solve(d,-self.g[w],effort)
        d_stats.append(int(status))
        old=self.tangent(lift(tail_0,w))[r]

        # Explicit tiny root block only. Descendant solves are operator-only.
        columns, corrections=[],[]
        for e in np.eye(len(r)):
            f=self.tangent(lift(e,r))
            u,status=self.solve(d,-f[w],effort)
            d_stats.append(int(status))
            corrections.append(u)
            columns.append(f[r]-mu*e+self.tangent(lift(u,w))[r])
        s=np.asarray(columns).T
        x=np.linalg.lstsq(s,-(self.g[r]+old),rcond=1e-8)[0]
        u=tail_0+np.asarray(corrections).T@x
        change=lift(x,r)+lift(u,w)
        return change,dict(descendant_status=d_stats,
                           schur_sigma_min=float(np.linalg.svd(s,compute_uv=False)[-1]),
                           shifted_residual=float(np.linalg.norm(
                               self.g+self.tangent(change)-mu*change)))

    def weighted(self, root_coeff, mu):
        # A paid dense reference adjoint. Every column is an exact-tree JVP.
        mat=np.column_stack([self.tangent(e) for e in np.eye(len(self.z))])
        weights=np.zeros(len(self.z))
        q0=self.face.unpack(self.z)
        for k in self.root:
            i,a=self.face.rows[k],self.face.actions[k]
            weights[k]=q0[i,a]*(root_coeff[i,a]-root_coeff[i]@q0[i])
        z=np.linalg.lstsq((mat-mu*np.eye(len(mat))).T,weights,rcond=1e-8)[0]
        forward=-np.linalg.lstsq(mat-mu*np.eye(len(mat)),self.g,rcond=1e-8)[0]
        return forward,dict(weighted_gain=float(-z@self.g),adjoint_residual=float(
            np.linalg.norm((mat-mu*np.eye(len(mat))).T@z-weights)))
