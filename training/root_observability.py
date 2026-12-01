"""Active-face linearization and Schur experiments. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig, schur, svdvals
from scipy.sparse.linalg import gmres, LinearOperator
from scipy.special import softmax

from generic_neural_tree import Node, compile_tree
from root_equilibrium_replay import conditional
from spectral_control import coupled


class Face:
    def __init__(self, game, p, root, floor=1e-10, variable=None):
        self.game = game
        self.support = p > floor
        self.ref = np.array([np.flatnonzero(row)[-1] for row in self.support])
        variable = np.ones(len(p),dtype=bool) if variable is None else variable
        self.rows, self.actions = np.nonzero(
            self.support & (np.arange(p.shape[1]) != self.ref[:, None]) & variable[:, None])
        self.root = np.flatnonzero(np.isin(self.rows, root))
        self.base = p.copy()
        self.variable = variable
        self.z = np.log(p[self.rows, self.actions]/p[self.rows, self.ref[self.rows]])

    def unpack(self, z):
        x = np.where(self.support, 0., -np.inf)
        x[self.rows, self.actions] = z
        p = softmax(x, axis=1)
        p[~self.variable] = self.base[~self.variable]
        return p

    def forces(self, z):
        q = conditional(self.unpack(z), self.game.data)
        return q[self.rows, self.actions]-q[self.rows, self.ref[self.rows]]

    def transition(self, state, params):
        x, m = np.split(state, 2)
        eta, alpha, gamma = params
        p = (x+eta*(self.forces(x)+alpha*m))/(1+eta*alpha)
        return np.r_[p, (1-gamma)*m+gamma*p]


def jacobian(f, x, step=1e-5):
    return np.column_stack([(f(x+direction)-f(x-direction))/(2*step)
                            for direction in np.eye(len(x))*step])


def observe(j, root, steps):
    lam, left, right = eig(j, left=True, right=True)
    selected = np.argsort(-np.abs(lam))[:min(12, len(lam))]
    modes = [
        dict(real=float(lam[k].real), imag=float(lam[k].imag),
             abs=float(abs(lam[k])), root=float(np.linalg.norm(right[root, k])),
             eigenvector_condition=float(1/max(abs(np.vdot(left[:, k],right[:, k])),1e-300)))
        for k in selected]
    # The first columns of an ordered Schur form span an invariant subspace.
    s, basis, rank = schur(j, output='complex', sort=lambda x: abs(x)<1-1e-8)
    q = basis[:, :rank]
    powers = []
    for t in steps:
        x = np.linalg.matrix_power(j,t)
        stable = q @ np.linalg.matrix_power(s[:rank,:rank], t)
        powers.append(dict(t=t, global_norm=float(svdvals(x)[0]),
                           projected_norm=float(svdvals(x[root])[0]) if len(root) else 0.,
                           stable_norm=float(svdvals(stable)[0]) if rank else 0.,
                           stable_projected=float(svdvals(stable[root])[0])
                           if rank and len(root) else 0.))
    return dict(
        radius=float(np.max(abs(lam))), stable_dimension=rank,
        nonnormal=float(np.linalg.norm(j.T@j-j@j.T,'fro')), modes=modes, powers=powers)


def schur_study(k, root):
    root = np.asarray(root, dtype=int)
    rest = np.setdiff1d(np.arange(len(k)), root)
    a, b = k[np.ix_(root, root)], k[np.ix_(root, rest)]
    c, d = k[np.ix_(rest, root)], k[np.ix_(rest, rest)]
    if not len(rest):
        return dict(rank=0, size=0, norm=float(np.linalg.norm(a)), trials=[])
    u, s, vh = np.linalg.svd(d)
    cut = max(s[0]*1e-8, 1e-9)
    rank = int(np.sum(s>cut))
    inv = (vh[:rank].T/s[:rank])@u[:, :rank].T
    exact = a-b@inv@c
    incompatible = float(np.linalg.norm(c-d@inv@c))
    ambiguity = float(np.linalg.norm(b@vh[rank:].T))
    answer = dict(size=len(d), rank=rank, minimum_sv=float(s[-1]),
                  norm=float(np.linalg.norm(exact)), omitted_norm=float(np.linalg.norm(b@inv@c)),
                  incompatibility=incompatible, null_root_coupling=ambiguity,
                  ordinary_defined=rank==len(d), trials=[])
    # Numerical control on the local operator. Since D is formed densely here,
    # this experiments with a matrix-free interface, not a cheap construction.
    if rank != len(d):
        return answer
    answer['rank_trials'] = []
    for keep in sorted({min(x,rank) for x in (1,2,4,8,len(d))}):
        reduced=(vh[:keep].T/s[:keep])@u[:, :keep].T
        answer['rank_trials'].append(dict(rank=keep, error=float(np.linalg.norm(
            a-b@reduced@c-exact)), residual=float(np.linalg.norm(d@reduced@c-c))))
    dual = np.linalg.solve(d.T, b.T)
    answer['adjoint_error'] = float(np.linalg.norm(dual.T@c-b@inv@c))
    for budget in (1, 2, 4, 8, 16, 32):
        approximation, residuals, passes = [], [], 0
        for column in c.T:
            calls = 0

            def mv(x):
                nonlocal calls
                calls += 1
                return d@x

            sol, _ = gmres(LinearOperator(d.shape, matvec=mv, dtype=d.dtype), column,
                           restart=min(budget, len(d)), maxiter=1, atol=1e-12, rtol=1e-10)
            passes += calls
            approximation.append(sol)
            residuals.append(np.linalg.norm(d@sol-column))
        approx = a-b@np.asarray(approximation).T
        answer['trials'].append(dict(budget=budget, matvecs=passes,
                                     schur_error=float(np.linalg.norm(approx-exact)),
                                     residual=float(max(residuals, default=0.))))
    return answer


@dataclass(frozen=True)
class Product:
    root_actions: int = 3
    tail_actions: int = 3
    epsilon: float = .03
    coupling: float = 0.
    delay: int = 0
    types: int = 1

    def game(self):
        def kernel(n):
            if n==2:
                return np.array([[1.,-1.],[-1.,1.]])
            return np.array([[0.,-1.,1.],[1.,0.,-1.],[-1.,1.,0.]])

        r,t = kernel(self.root_actions), kernel(self.tail_actions)
        if self.coupling and r.shape!=t.shape:
            raise ValueError('coupling control requires equal action sets')
        n,m = len(r),len(t)

        def payoff(x,y,u,v):
            cross = self.coupling*(r[x,v]+r[u,y]) if self.coupling else 0.
            return r[x,y]+self.epsilon*t[u,v]+cross

        # Public forced moves increase spatial depth without adding choices.
        def deal(private):
            def terminal(x,y,u,v):
                return Node(-1,payoff=payoff(x,y,u,v))
            def tail(x,y):
                return Node(0, tuple((1.,Node(1,tuple((1.,terminal(x,y,u,v))
                            for v in range(m)),info=('v',y),observation=2+n+y))
                            for u in range(m)),info=('u',x,private),
                            observation=2+x,channel=private)
            def root():
                return Node(0,tuple((1.,Node(1,tuple((1.,tail(x,y)) for y in range(n)),
                            info='y',observation=1)) for x in range(n)),
                            info=('x',private),observation=0,channel=private)
            state = root()
            for layer in reversed(range(self.delay)):
                state=Node(layer%2,((1.,state),),info=('forced',layer),
                           observation=2+2*n+layer)
            return state
        initial=Node(-2,tuple((1./self.types,deal(k)) for k in range(self.types)))
        return compile_tree(initial,np.eye(2+2*n+self.delay),1.)
