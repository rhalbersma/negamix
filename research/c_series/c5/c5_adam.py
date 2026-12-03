# SPDX-License-Identifier: BSL-1.0
"""Finite-step Adam sensitivity (docs/c5-adam-sensitivity.md). numpy, hand-written gradients.

Two fitting trajectories share parameters and Adam state (m, v, step counter) at the start and see slightly
different supervision. Mechanisms isolated:
 A1 per-coordinate scale invariance: Adam undoes mass weighting on coordinates fed only by low-mass rows
 A2 CReLU + Adam: a saturated unit is trained only by a tiny-mass row; a target flip there moves the unit's
    boundary by O(lr K) and changes the deployed policy on rows that share the unit
 A3 a-priori worst-case bound vs a-posteriori trajectory bound vs first-order tangent (tightness)
 A4 global-norm clipping is nonexpansive
 A5 asymptotic basin switching: finite-step difference grows ~exp(lambda K) then saturates (double well)
 A6 shared heads: policy-target perturbation at a tiny row moves value-head outputs at heavy rows
"""
import numpy as np

class Adam:
    def __init__(self, n, lr, b1=.9, b2=.999, eps=1e-8):
        self.m = np.zeros(n); self.v = np.zeros(n); self.k = 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
    def copy(self):
        o = Adam(len(self.m), self.lr, self.b1, self.b2, self.eps); o.m, o.v, o.k = self.m.copy(), self.v.copy(), self.k; return o
    def step(self, th, g):
        self.k += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g; self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.k); vh = self.v / (1 - self.b2 ** self.k)
        return th - self.lr * mh / (np.sqrt(vh) + self.eps)

class SGD:
    def __init__(self, lr): self.lr = lr
    def copy(self): return SGD(self.lr)
    def step(self, th, g): return th - self.lr * g

sig = lambda z: 1 / (1 + np.exp(-z))

# ---- A1 / A2: one CReLU unit shared by heavy rows (saturated) and a tiny row (linear region) -----------------
def crelu_model(th, X):
    w, b, a, c = th[0:2], th[2], th[3], th[4]
    pre = X @ w + b; h = np.clip(pre, 0, 1); z = a * h + c
    return pre, h, sig(z)

def crelu_grad(th, X, T, M):
    pre, h, p = crelu_model(th, X)
    d = M * (p - T)                                    # dCE/dz, mass weighted
    act = ((pre > 0) & (pre < 1)).astype(float)        # CReLU derivative
    gh = d * th[3] * act
    return np.r_[X.T @ gh, gh.sum(), (d * h).sum(), d.sum()]

def a1_a2():
    X = np.array([[1., 0.], [1., .1], [.3, 0.]])      # rows: heavy1, heavy2, tiny
    th0 = np.array([1., 0., .2, 2., -1.])              # heavy pre-activations 1.2, 1.2 (saturated); tiny 0.5
    _, _, p0 = crelu_model(th0, X)
    Xdep = np.c_[np.linspace(0, 1.2, 25), np.zeros(25)]  # deployment rows sharing the unit (not all trained)
    print('A1/A2: CReLU unit saturated on heavy rows, linear on a tiny row of mass M; tiny target 0.1 vs 0.9; K = 400 steps')
    print('   M        | Adam |d theta|  Adam max d policy (deploy)  | SGD |d theta|  SGD max d policy')
    for M in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        Mw = np.array([1., 1., M]); res = []
        for opt0 in (Adam(5, 1e-3), SGD(.5)):
            # pretrain (carried state) on the shared targets, then branch
            th = th0.copy(); opt = opt0.copy(); T0 = np.r_[p0[:2], .5]
            for _ in range(50): th = opt.step(th, crelu_grad(th, X, T0, Mw))
            outs = []
            for tt in (.1, .9):
                t2, o2 = th.copy(), opt.copy(); T = np.r_[p0[:2], tt]
                for _ in range(400): t2 = o2.step(t2, crelu_grad(t2, X, T, Mw))
                outs.append(t2)
            dth = np.linalg.norm(outs[0] - outs[1])
            dp = np.abs(crelu_model(outs[0], Xdep)[2] - crelu_model(outs[1], Xdep)[2]).max()
            res += [dth, dp]
        print(f'   {M:8.0e} | {res[0]:12.3e}  {res[1]:24.3e}  | {res[2]:12.3e}  {res[3]:12.3e}')

# ---- A3: bound tightness on a smooth model -------------------------------------------------------------------
def soft_grad(th, Phi, N):
    """realization CE: -sum N log softmax(Phi th) per row; Phi: rows x actions x d, N: rows x actions"""
    g = np.zeros_like(th)
    for I in range(len(Phi)):
        z = Phi[I] @ th; q = np.exp(z - z.max()); q /= q.sum()
        g += Phi[I].T @ (N[I].sum() * q - N[I])
    return g

def a3():
    rng = np.random.default_rng(0); nI, k, d = 20, 3, 5
    Phi = rng.normal(0, 1, (nI, k, d)); M = 10 ** rng.uniform(-6, 0, nI); P = rng.dirichlet(np.ones(k), nI)
    N = M[:, None] * P; N2 = N.copy(); N2[0] = M[0] * np.roll(P[0], 1)
    th0 = rng.normal(0, .1, d); K = 200; lr = 1e-2
    opt = Adam(d, lr)
    for _ in range(100): th0 = opt.step(th0, soft_grad(th0, Phi, N))
    def run(Nx, s=None):
        th, o = th0.copy(), opt.copy(); traj = []
        for _ in range(K): th = o.step(th, soft_grad(th, Phi, Nx)); traj.append((th.copy(), o.v.copy(), o.k))
        return th, traj
    thA, trA = run(N); thB, trB = run(N2)
    actual = np.linalg.norm(thA - thB)
    # first-order tangent by a tiny scaled perturbation
    s = 1e-6; Ns = N + s * (N2 - N); thS, _ = run(Ns); tangent = np.linalg.norm(thS - thA) / s
    # a-priori per-step Lipschitz bound: |du| <= c1 |dm|/eps (+ v-term), H from Phi
    H = sum(np.linalg.norm(Phi[I], 2) ** 2 * N[I].sum() for I in range(nI))
    hmax = 2 * max(np.linalg.norm(Phi[I], 2) for I in range(nI)) * np.abs(N2 - N).sum()
    e_apriori = 0.; dm = 0.
    with np.errstate(over='ignore'):
        for kk in range(K):
            dg = hmax + H * e_apriori; dm = .9 * dm + .1 * dg
            e_apriori += lr * dm / 1e-8
    # a-posteriori: same recursion but with the actual sqrt(v_hat) along trajectory A (dominant term only)
    e_post = 0.; dm = np.zeros(d)
    for th_v in trA:
        _, v, kk = th_v; s_ = np.sqrt(v / (1 - .999 ** kk))
        dg = hmax + H * e_post; dm = .9 * dm + .1 * dg
        e_post += lr * np.linalg.norm(dm / (s_ + 1e-8)) / (1 - .9 ** kk)
    print(f'A3: |d theta_K| actual {actual:.3e}; first-order tangent {tangent:.3e}; '
          f'a-posteriori recursion bound {e_post:.3e}; a-priori (1/eps) bound {e_apriori:.3e}')

def a4():
    rng = np.random.default_rng(1); worst = 0.
    clip = lambda g, C: g * min(1., C / max(np.linalg.norm(g), 1e-300))
    for _ in range(10000):
        g, h = rng.normal(0, 3, 8), rng.normal(0, 3, 8); C = rng.uniform(.1, 5)
        worst = max(worst, np.linalg.norm(clip(g, C) - clip(h, C)) / np.linalg.norm(g - h))
    print(f'A4: global-norm clipping, max |clip(g)-clip(h)| / |g-h| over 1e4 pairs = {worst:.4f} (<= 1)')

def a5():
    def grad(th, p): return np.array([4 * th[0] * (th[0] ** 2 - 1) + .1 * (p - .5)])
    for name, mk in (('Adam lr 1e-3', lambda: Adam(1, 1e-3)), ('SGD lr 1e-2', lambda: SGD(1e-2))):
        out = []
        for K in (10, 50, 100, 200, 400, 800, 1600):
            ths = []
            for p in (.5 - 1e-6, .5 + 1e-6):
                th, o = np.zeros(1), mk()
                for _ in range(K): th = o.step(th, grad(th, p))
                ths.append(th[0])
            out.append((K, abs(ths[0] - ths[1])))
        print(f'A5: double well, {name}, targets 0.5 +- 1e-6, |d theta_K|: ' + ', '.join(f'K={K}: {d:.1e}' for K, d in out))

def a6():
    """trunk W (2x3) linear -> tanh; policy head (2 logits) and value head (scalar). Rows: 6 heavy, 1 tiny."""
    rng = np.random.default_rng(3); nR, din, dh = 7, 3, 2
    X = rng.normal(0, 1, (nR, din)); M = np.r_[np.ones(6), 1e-8]
    Tp = rng.dirichlet(np.ones(2), nR); Tv = rng.normal(0, 1, nR)
    def unpack(th): return th[:din * dh].reshape(din, dh), th[din * dh:din * dh + dh * 2].reshape(dh, 2), th[-dh:]
    def fwd(th, X):
        W, Pp, Vv = unpack(th); h = np.tanh(X @ W); z = h @ Pp; q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        return h, q, h @ Vv
    def grad(th, Tpol, wts):
        W, Pp, Vv = unpack(th); h, q, v = fwd(th, X)
        dz = wts[:, None] * (q - Tpol); dv = M * (v - Tv)          # value loss always mass weighted
        gP = h.T @ dz; gV = h.T @ dv
        dh_ = dz @ Pp.T + dv[:, None] * Vv[None, :]
        gW = X.T @ (dh_ * (1 - h * h))
        return np.r_[gW.ravel(), gP.ravel(), gV]
    th0 = rng.normal(0, .5, din * dh + dh * 2 + dh)
    print('A6: shared trunk, policy + value heads; policy target of the tiny row (mass 1e-8) flipped; K = 300')
    for wname in ('uniform', 'mass'):
        wts = np.ones(nR) if wname == 'uniform' else M
        for oname, opt0 in (('Adam', Adam(len(th0), 1e-2)), ('SGD', SGD(.2))):
            res = []
            for flip in (False, True):
                Tpol = Tp.copy()
                if flip: Tpol[-1] = Tpol[-1][::-1]
                th, o = th0.copy(), opt0.copy()
                for _ in range(300): th = o.step(th, grad(th, Tpol, wts))
                res.append(fwd(th, X))
            dv = np.abs(res[0][2][:6] - res[1][2][:6]).max(); dq = np.abs(res[0][1][:6] - res[1][1][:6]).max()
            print(f'   policy weighting {wname:7s} {oname:4s}: heavy rows max |d value| {dv:.2e}, max |d policy| {dq:.2e}')

if __name__ == '__main__':
    a1_a2(); a3(); a4(); a5(); a6()
