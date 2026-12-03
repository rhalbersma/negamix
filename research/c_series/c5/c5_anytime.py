# SPDX-License-Identifier: BSL-1.0
"""Track 2: anytime constrained neural fitting (docs/c5-anytime-fitting.md). Exact game quantities.

Game W6 = W5 (two tied parameter groups, nested entry, competing constraint) + a tiny-mass branch L
(own reach 1e-6, behind a fixed P pre-choice) whose row has its own logit and lives in the linear region
of a shared CReLU unit that is saturated on all heavy rows.
Model:  h(x) = clip(w x + b, 0, 1);  policy logit z_I = theta_{g(I)} + a h(x_I);  value v_I = u_{g(I)} + c h(x_I).
Supervision: realization-mass-weighted CE on policy + mass-weighted squared error on value (head shares h).
Certificates: S_pd (sound, exact on this family), S_str (sound, loose), exact dNC (reference).
Controllers keep an authoritative accepted network that always satisfies S(accepted; current teacher) <= eps,
except when the budget or teacher change makes it infeasible (then flagged and restored or retained).
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game
from c5_constrained import P, R, s_pd, s_str, spans, mass

EPS_L = 1e-6
ROWS = ['A', 'B1', 'E', 'B2', 'C', 'L']
GROUP = {'A': 0, 'B1': 0, 'E': 0, 'B2': 1, 'C': 1, 'L': 2}
XFEAT = {'A': 2., 'B1': 2., 'E': 2., 'B2': 2., 'C': 2., 'L': .5}

def w6(cA=.25, cK=.35, cC=.25, cE=.15, a1=1.5, a2=3., tgtE=0., tgtL=0.):
    g = Game(); s = .9
    A = g.decide(P, 'A', [g.decide(R, 'a', [g.term(1.), g.term(-1.)]), g.decide(R, 'a', [g.term(-1.), g.term(1.)])])
    B2 = g.decide(P, 'B2', [g.term(1.), g.term(-a2)]); K2 = g.decide(R, 'k2', [g.term(-a1), B2])
    K1 = g.decide(R, 'k1', [g.term(0.), g.decide(P, 'B1', [g.term(1.), K2])])
    C = g.decide(P, 'C', [g.decide(R, 'c', [g.term(1.), g.term(-1.)]), g.decide(R, 'c', [g.term(-1.), g.term(1.)])])
    E = g.decide(R, 'e', [g.term(0.), g.decide(P, 'E', [g.term(-1.), g.term(2.)])])
    Lr = g.decide(R, 'l', [g.term(0.), g.decide(P, 'L', [g.term(-2.), g.term(1.)])])
    L0 = g.decide(P, 'L0', [g.term(1.), Lr])
    g.root = g.chance([(s * cA, A), (s * cK, K1), (s * cC, C), (s * cE, E), (.1, L0)])
    tgt = {'A': .5, 'B1': 1., 'B2': 1., 'C': .5, 'E': tgtE, 'L': tgtL}
    sig = {(R, k): np.array([1., 0.]) for k in ('k1', 'k2', 'e', 'l')}
    sig[(R, 'a')] = sig[(R, 'c')] = np.array([.5, .5]); sig[(P, 'L0')] = np.array([1 - EPS_L, EPS_L])
    for r, t in tgt.items(): sig[(P, r)] = np.array([t, 1 - t])
    V = {'A': .0, 'B1': .3, 'E': -.2, 'B2': .5, 'C': .1, 'L': .8}       # value-head targets (fixed)
    return g, sig, tgt, V

def s_pd_grad(g, sig, fit, sp, beta=None):
    """S_pd and its derivative with respect to each binary row's first-action probability q_I,
    for the maximizing rival plan (a subgradient of the max)."""
    from c5_constrained import rival_plans
    tv = {k: .5 * np.abs(np.asarray(sig[(P, k)]) - np.asarray(fit[(P, k)])).sum() for k in g.infosets(P)}
    sg = {k: float(np.sign(fit[(P, k)][0] - sig[(P, k)][0])) for k in g.infosets(P)}
    base, best, bestd = -np.inf, -np.inf, None; vals, ders = [], []
    for tau in rival_plans(g):
        s = dict(sig); s.update(tau); uR = -g.value(s); acc = [0.]; d = {}
        def walk(n, rc, rp, rr, anc):
            nd = g.nodes[n]
            if nd[0] == 't': return
            if nd[0] == 'c':
                for p, c in nd[1]: walk(c, rc * p, rp, rr, anc)
                return
            _, pl, key, ch = nd
            if pl == P:
                vR = np.array([-g.value(s, c) for c in ch])
                dq = fit[(P, key)][0] - sig[(P, key)][0]
                acc[0] += rc * rp * rr * (vR[0] - vR[1]) * dq
                d[key] = d.get(key, 0.) + rc * rp * rr * (vR[0] - vR[1])
                dec = sum(r_ * tv[k_] for k_, r_ in anc)
                acc[0] += rc * rr * sp[n] * tv[key] * dec
                d[key] = d.get(key, 0.) + rc * rr * sp[n] * dec * sg[key]
                for k_, r_ in anc: d[k_] = d.get(k_, 0.) + rc * rr * sp[n] * tv[key] * r_ * sg[k_]
                for a, c in enumerate(ch): walk(c, rc, rp * sig[(P, key)][a], rr, anc + [(key, rp)])
            else:
                for a, c in enumerate(ch): walk(c, rc, rp, rr * tau[(R, key)][a], anc)
        walk(g.root, 1., 1., 1., [])
        base = max(base, uR); vals.append(uR + acc[0]); ders.append(d)
        if uR + acc[0] > best: best, bestd = uR + acc[0], d
    if beta is None: return best - base, bestd
    v = np.array(vals); wts = np.exp(beta * (v - v.max())); wts /= wts.sum()      # softmax over rival plans
    sd = {}
    for wt, d in zip(wts, ders):
        for k, x in d.items(): sd[k] = sd.get(k, 0.) + wt * x
    return best - base, sd

class Task:
    def __init__(self, g, sig, tgt, V):
        self.g, self.sig, self.tgt, self.V = g, sig, tgt, V
        self.sp = spans(g); self.M = mass(g, sig); self.nc0 = g.nashconv(sig); self.evals = 0
        self.S_ref = 0.; self.pen_ref = 0.; self.beta = 200.
    def policy(self, th):
        q = {}
        for r in ROWS:
            h = np.clip(th[4] * XFEAT[r] + th[5], 0, 1)
            q[r] = 1 / (1 + np.exp(-(th[GROUP[r]] + th[3] * h)))
        return q
    def profile(self, th):
        s = dict(self.sig); q = self.policy(th)
        for r in ROWS: s[(P, r)] = np.array([q[r], 1 - q[r]])
        return s
    def cert(self, th, kind='pd'):
        self.evals += 1; f = self.profile(th)
        if kind == 'pd': return s_pd(self.g, self.sig, f, self.sp)
        if kind == 'str': return s_str(self.g, self.sig, f, self.sp)
        return self.g.nashconv(f) - self.nc0
    def dnc(self, th): return self.g.nashconv(self.profile(th)) - self.nc0
    def active(self, th):
        """subgradient of the gate certificate S_pd with respect to each row's q (signed)"""
        _, dq = s_pd_grad(self.g, self.sig, self.profile(th), self.sp, beta=self.beta); return dq
    def loss_grad(self, th, lam=0., coef=None, mu=0., slack=0., lv=1., uniform=False):
        """supervised loss gradient + lam * sum c_I |q_I - t_I| (+ augmented term)"""
        grad = np.zeros_like(th); L = 0.; pen = 0.; dpen = {}
        for r in ROWS:
            x = XFEAT[r]; pre = th[4] * x + th[5]; act = float(0 < pre < 1); h = np.clip(pre, 0, 1)
            q = 1 / (1 + np.exp(-(th[GROUP[r]] + th[3] * h))); t = self.tgt[r]
            m = 1. if uniform else self.M.get(r, 0.)
            L += -m * (t * np.log(q + 1e-12) + (1 - t) * np.log(1 - q + 1e-12))
            dz = m * (q - t)
            if coef is not None and coef.get(r, 0.) != 0:
                c = coef[r]; pen += c * q; dpen[r] = c * q * (1 - q)
            v = th[6 + GROUP[r]] + th[9] * h; Mv = self.M.get(r, 0.)
            L += lv * Mv * (v - self.V[r]) ** 2; dv = 2 * lv * Mv * (v - self.V[r])
            grad[GROUP[r]] += dz; grad[3] += dz * h; dh = dz * th[3]
            grad[6 + GROUP[r]] += dv; grad[9] += dv * h; dh += dv * th[9]
            grad[4] += dh * act * x; grad[5] += dh * act
        if coef is not None:
            scale = lam + (mu * max(0., self.S_ref + pen - self.pen_ref - slack) if mu > 0 else 0.)
            for r, d in dpen.items():
                x = XFEAT[r]; pre = th[4] * x + th[5]; act = float(0 < pre < 1); h = np.clip(pre, 0, 1)
                grad[GROUP[r]] += scale * d; grad[3] += scale * d * h; grad[4] += scale * d * th[3] * act * x; grad[5] += scale * d * th[3] * act
        return L, grad

# ---- optimizers ---------------------------------------------------------------------------------
class Adam:
    def __init__(self, n, lr=2e-2, eps=1e-8, freeze_after=None, idx=None):
        self.m = np.zeros(n); self.v = np.zeros(n); self.k = 0; self.lr, self.eps = lr, eps
        self.freeze_after, self.frozen = freeze_after, False
    def copy(self):
        o = Adam(len(self.m), self.lr, self.eps, self.freeze_after); o.m, o.v, o.k, o.frozen = self.m.copy(), self.v.copy(), self.k, self.frozen; return o
    def delta(self, g):
        self.k += 1; self.m = .9 * self.m + .1 * g
        if not self.frozen: self.v = .999 * self.v + .001 * g * g
        if self.freeze_after is not None and self.k >= self.freeze_after: self.frozen = True
        return -self.lr * (self.m / (1 - .9 ** self.k)) / (np.sqrt(self.v / (1 - .999 ** min(self.k, 10 ** 6))) + self.eps)

class SGD:
    def __init__(self, n, lr=2.): self.lr = lr
    def copy(self): return SGD(0, self.lr)
    def delta(self, g): return -self.lr * g

class Split:
    """separate optimizer states for policy/trunk params (0..5) and value-head params (6..9)"""
    def __init__(self, n): self.a, self.b = Adam(6), Adam(4)
    def copy(self): o = Split(0); o.a, o.b = self.a.copy(), self.b.copy(); return o
    def delta(self, g): return np.r_[self.a.delta(g[:6]), self.b.delta(g[6:])]

OPTS = {'Adam': lambda n: Adam(n), 'SGD': lambda n: SGD(n, lr=.3), 'Adam eps=1e-3': lambda n: Adam(n, eps=1e-3),
        'Adam frozen-v': lambda n: Adam(n, freeze_after=200), 'Adam split states': lambda n: Split(n),
        'Adam + update projection': lambda n: Adam(n)}

# ---- controller ---------------------------------------------------------------------------------
def run(ctrl, optname, gate='pd', K=20, seed=0):
    phases = [(w6(), .10, 20), (w6(cA=.15, cK=.45, cC=.15, cE=.25, a1=1., tgtE=.2, tgtL=1.), .02, 20),
              (w6(), .03, 10), (w6(), .10, 10)]
    th = np.array([0., 0., 0., 1., 1., 0., 0., 0., 0., 0.])          # heavy pre = 2 (saturated), L pre = .5
    opt = OPTS[optname](len(th)); proj = optname == 'Adam + update projection'
    task = Task(*phases[0][0])
    for _ in range(10):                                                # pretraining: carried moments
        _, gr = task.loss_grad(th); th = th + opt.delta(gr)
    acc = th.copy(); acc_opt = opt.copy(); lam = 0.; mu = 5. if ctrl == 'auglag' else 0.
    log = dict(accepted=0, rejected=0, restorations=0, stall_max=0, evals=0, phase_end=[], flagged=0, L_end=[])
    for task_args, eps, n_prop in phases:
        task = Task(*task_args); lam = 0.                                 # duals reset at a phase change
        S_acc = task.cert(acc, gate); log.setdefault('S_start', []).append(round(S_acc, 3))
        if S_acc > eps + 1e-12 and ctrl != 'accept-all':                  # teacher/range/budget change made it infeasible
            log['flagged'] += 1; th_r = acc.copy(); S_r = S_acc
            for _ in range(40):                                            # restoration: backtracking descent on S_pd
                coef = task.active(th_r)
                _, gr = task.loss_grad(th_r, lam=1., coef=coef, lv=0.); gr -= task.loss_grad(th_r, lv=0.)[1]
                if not np.any(gr): break
                moved = False
                for eta in (4., 2., 1., .5, .25, .125, .0625, .03125):
                    log['restorations'] += 1; tn = th_r - eta * gr; Sn = task.cert(tn, gate)
                    if Sn < S_r - 1e-12: th_r, S_r, moved = tn, Sn, True; break
                if not moved or S_r <= eps: break
            if S_r <= eps: acc = th_r; acc_opt = OPTS[optname](len(th))     # fresh moments after restoration
        stall = 0; Kc = K
        for _ in range(n_prop):
            th, o = acc.copy(), acc_opt.copy()
            coef = task.active(acc) if ctrl in ('primal-dual', 'auglag') else None
            S_now = task.cert(acc, gate)
            if coef is not None:
                q0 = task.policy(acc); task.S_ref = S_now; task.pen_ref = sum(coef.get(r, 0.) * q0[r] for r in ROWS)
            for _ in range(Kc):
                _, gr = task.loss_grad(th, lam=lam, coef=coef, mu=mu, slack=eps)
                d = o.delta(gr)
                if proj:                                                   # post-preconditioning update constraint
                    cf = coef if coef is not None else task.active(acc)
                    q0 = task.policy(th); q1 = task.policy(th + d)
                    pred = sum(cf.get(r, 0.) * (q1[r] - q0[r]) for r in ROWS)      # S_pd linearization
                    room = (eps - S_now) / Kc
                    if pred > max(room, 0.): d = d * max(room, 0.) / pred
                th = th + d
            S = task.cert(th, gate)
            if ctrl == 'accept-all' or S <= eps:
                acc, acc_opt = th, o; log['accepted'] += 1; stall = 0; Kc = K
            else:
                ok = False
                if ctrl == 'interp':
                    for beta in (.5, .25, .125):
                        tb = acc + beta * (th - acc)
                        if task.cert(tb, gate) <= eps: acc = tb; ok = True; log['accepted'] += 1; break
                if not ok:
                    log['rejected'] += 1; stall += 1
                    if ctrl != 'reject': Kc = max(1, Kc // 2)                   # shrink the proposal on rejection
                log['stall_max'] = max(log['stall_max'], stall)
            if ctrl in ('primal-dual', 'auglag'):
                    lam = max(0., lam + 20. * (S - eps))
        log['phase_end'].append((task.dnc(acc), task.cert(acc, 'pd'), eps))
        log['L_end'].append(task.loss_grad(acc)[0])
        log['evals'] += task.evals
    return log

def exact_floor(task_args):
    """capacity-limited optimum over the tied class (group logits; L at its target)"""
    task = Task(*task_args); best = (np.inf, None)
    for p0 in np.linspace(.01, .99, 50):
        for p1 in np.linspace(.01, .99, 50):
            th = np.array([np.log(p0 / (1 - p0)) - 1., np.log(p1 / (1 - p1)) - 1., -20., 1., 1., 0., 0, 0, 0, 0])
            best = min(best, (task.dnc(th), (round(p0, 2), round(p1, 2))))
    return best

def adam_vs_weights():
    """Does Adam cancel dual weights? update of theta_0 after 20 steps when the strategic term is scaled by lam,
    and of the exclusive coordinate (CReLU bias b, fed only by row L) when L's weight is scaled by s."""
    task = Task(*w6()); th0 = np.array([0., 0., 0., 1., 1., 0., 0., 0., 0., 0.]); coef = task.active(th0)
    print('2b. Effect of scaling weights on 20-step updates (|delta theta_0| under dual weight lam; |delta b| under L-row scale s)')
    for name in ('Adam', 'SGD', 'Adam eps=1e-3'):
        row = []
        for lam in (0., 1., 10., 100.):
            th, o = th0.copy(), OPTS[name](10)
            for _ in range(20): th = th + o.delta(task.loss_grad(th, lam=lam, coef=coef, lv=0.)[1])
            row.append(f'lam={lam:g}: {abs(th[0] - th0[0]):.3f}')
        row2 = []
        for s in (1., 1e-3, 1e-6):
            th, o = th0.copy(), OPTS[name](10); M0 = dict(task.M); task.M['L'] = M0['L'] * s
            for _ in range(20): th = th + o.delta(task.loss_grad(th, lv=0.)[1])
            task.M = M0; row2.append(f's={s:g}: {abs(th[5] - th0[5]):.2e}')
        print(f'   {name:14s} ' + '  '.join(row) + '   |   ' + '  '.join(row2))

def main():
    print('Exact capacity-limited floors (tied class): r1 ->', exact_floor(w6()), '; r2 ->',
          exact_floor(w6(cA=.15, cK=.45, cC=.15, cE=.25, a1=1., tgtE=.2, tgtL=1.)))
    adam_vs_weights()
    print('2c. Controllers x optimizers (gate S_pd). Phases: r1 eps .10 | r2 (moved teacher/ranges) eps .02 | r1 eps .03 (below floor) | r1 eps .10')
    print('    per phase end: exact dNC of the accepted network (its S_pd <= eps unless flagged); acc/rej/evals/stall; L_sup at end')
    for optname in OPTS:
        for ctrl in ('accept-all', 'reject', 'reject+shrink', 'interp', 'primal-dual', 'auglag'):
            if optname != 'Adam' and ctrl in ('accept-all', 'interp', 'reject'): continue
            lg = run(ctrl, optname)
            pe = ' | '.join(f'{d:.3f}' + ('' if s <= e + 1e-9 else '*') for d, s, e in lg['phase_end'])
            print(f'   {optname:25s} {ctrl:11s} dNC: {pe}   acc {lg["accepted"]:2d} rej {lg["rejected"]:2d} evals {lg["evals"]:3d}'
                  f' stall {lg["stall_max"]:2d} flagged {lg["flagged"]} L_end {lg["L_end"][-1]:.3f}')
    print('    (* = accepted network violates the phase budget: infeasible budget detected and previous network retained)')
    print('2c. Gate choice (Adam, primal-dual): S_str vs S_pd vs exact dNC')
    for gate in ('str', 'pd', 'exact'):
        lg = run('primal-dual', 'Adam', gate=gate)
        pe = ' | '.join(f'{d:.3f}' for d, s, e in lg['phase_end'])
        print(f'   gate {gate:5s}: dNC {pe}   acc {lg["accepted"]} rej {lg["rejected"]} evals {lg["evals"]}')

if __name__ == '__main__':
    main()
