# SPDX-License-Identifier: BSL-1.0
"""C5 S10: regret-based and best-response pruning, and pruning of continuation portfolios
(docs/c5-strategic-pruning.md, #95).

BRP (Brown & Sandholm 2017, eqs. 5-8) on exact full-depth games, for vanilla CFR and RM+ with uniform averaging,
and the compatibility counterexamples for CFR+ clipping, linear averaging, prediction and permanent pruning.
"""
import numpy as np
from c5_efg import EFG, Matrix, Kuhn, Leduc, RPS_STAR
from c5_warm import Core, efg, cf_reach, dpd

class BRP(Core):
    """Core + best-response pruning. 'faced' accumulates the opponent realization each player actually faced,
    so that sum_t v_t(I, a; fixed subtree strategy) = W * psi(I, a; faced average) exactly."""
    def __init__(self, G, algo='cfr', prune=True, permanent_after=None):
        super().__init__(G, algo); self.prune = prune; self.perm = permanent_after
        self.faced = [np.zeros(G.n[1]), np.zeros(G.n[0])]; self.pr = [{}, {}]     # (i, a) -> until
        self.par = [[(G.seq_iset[p][s], G.iset[p][G.seq_iset[p][s]]['parent']) if s else (None, None)
                     for s in range(G.n[p])] for p in (0, 1)]
        L = max(t[3] for t in G.terms) - min(t[3] for t in G.terms)
        self.delta = [L * cf_reach(G, p, np.ones(G.n[1 - p])) for p in (0, 1)]
        self.bwork = 0; self.windows = []
        self.sub = [{s: [i for i in range(len(G.iset[p])) if self.desc(p, G.iset[p][i]['parent'], s)]
                     for s in range(1, G.n[p])} for p in (0, 1)]

    def desc(self, p, s, anc):
        while s:
            if s == anc: return True
            s = self.par[p][s][1]
        return False
    def pruned_seqs(self, p):
        return {self.G.iset[p][i]['seqs'][a] for (i, a) in self.pr[p]}
    def under(self, p, s, pr):
        while s:
            if s in pr: return True
            s = self.par[p][s][1]
        return False

    def step(self):
        G = self.G; T = self.t
        if self.prune and T > 0: self.manage()
        frozen_before = [set(self.frozen[p]) for p in (0, 1)]
        keep = [{(i, a): self.R[p][i][a] for (i, a) in self.pr[p]} for p in (0, 1)]
        bo_r = [G.realization(1, self.beh(1)), None]
        super().step()
        for p in (0, 1):
            for (i, a), v in keep[p].items(): self.R[p][i][a] = v          # the pruned action's regret is frozen
        # faced accumulators (recomputed from the strategies used in this step: seat 0 faced y_t, seat 1 x_{t+1})
        self.faced[0] += bo_r[0]; self.faced[1] += G.realization(0, self.beh(0)) if self.algo != 'pdcfr+' else 0

    def manage(self):
        G = self.G; T = self.t
        for p in (0, 1):
            o = 1 - p; ybar = self.faced[p] / T
            need = [k for k, u in self.pr[p].items() if u <= T]
            cand = [(i, a) for i, R in enumerate(self.R[p]) if i not in self.frozen[p]
                    for a in range(len(R)) if (i, a) not in self.pr[p] and (R[a] < 0 if self.algo == 'cfr' else R[a] <= 0)]
            if not need and not cand: continue
            _, _, q = G.br(p, ybar); V = np.array([q[I['seqs']].max() for I in G.iset[p]])
            for (i, a) in need:                                             # end of pruning: BR catch-up (eqs. 7-8)
                del self.pr[p][(i, a)]; s = G.iset[p][i]['seqs'][a]
                self.R[p][i][a] = T * q[s] - self.S[p][i]
                for j in self.sub[p][s]:
                    I = G.iset[p][j]; self.R[p][j] = T * (q[I['seqs']] - V[j]); self.S[p][j] = T * V[j]
                    self.frozen[p].discard(j)
                if self.algo != 'cfr': self.R[p][i] = np.maximum(self.R[p][i], 0.)
                self.bwork += sum(1 for t in G.terms if self.under(p, t[1] if p == 0 else t[2], {s}))
            for (i, a) in cand:                                             # condition (5): T psi <= sum_t v_t(I)
                s = G.iset[p][i]['seqs'][a]
                if T * q[s] <= self.S[p][i]:
                    dur = int((self.S[p][i] - T * q[s]) // max(self.delta[p][i], 1e-300))
                    if self.perm is not None and T >= self.perm: dur = 10 ** 9
                    if dur >= 1:
                        self.pr[p][(i, a)] = T + dur; self.windows.append(dur)
                        for j in self.sub[p][s]: self.frozen[p].add(j)

def to_work(c, target, max_it):
    hist = []
    for _ in range(max_it):
        c.step(); hist.append((c.work + getattr(c, 'bwork', 0), c.nc_avg()))
    w = next((w for w, nc in hist if nc <= target), None)
    return w, hist[-1]

def partP():
    print('P. Best-response pruning (BRP) on exact full-depth games: work = terminal histories touched (partial pruning'
          ' included in every variant) + BR catch-up work')
    for name, mk, target, its in (('KP13', lambda: Kuhn(13), 3e-3, 400), ('Leduc', Leduc, 3e-2, 300)):
        G = efg(mk())
        for algo in ('cfr', 'rm+', 'cfr+'):
            row = []
            for prune in (False, True):
                c = BRP(G, algo, prune); w, (wf, ncf) = to_work(c, target, its)
                row.append(f'{"BRP" if prune else "no prune"}: work to NC<={target:g} {w}, final NC {ncf:.2e} at work {wf}'
                           + (f', windows {len(c.windows)} (median {int(np.median(c.windows)) if c.windows else 0})' if prune else ''))
            print(f'   {name} {algo:4s}: ' + ' | '.join(row))

def partClip():
    print('\nC. Compatibility counterexamples')
    G = efg(Kuhn(13))
    # direct construction: a two-action infoset with instantaneous regrets r = (-10, 0, ..., +1 on one step)
    seq = [-10.] * 20 + [1.]
    Q = 0.; Sg = 0.; firsts = None
    for k, r in enumerate(seq):
        Q = max(0., Q + r); Sg += r
        if r > 0 and Q > 0 and firsts is None: firsts = (k, Q, Sg)
    print(f'   (a) CFR+ clipping: instantaneous regrets -10 x 20 then +1 -> clipped Q = {firsts[1]:g} > 0 at step {firsts[0]}'
          f' (action played again) while the signed sum is {firsts[2]:g}: the RBP window from Q is 0, and a window from'
          f' the signed sum (|{firsts[2]:g}|/1 = {int(-firsts[2])} steps) would withhold an action CFR+ plays.')
    # (b) prediction: PDCFR+ plays an action with Q = 0 when the prediction r_t > 0
    Qp, r = 0., .5; Z = max(0., dpd(10) * Qp + r)
    Rprev, rr, d = -10., 9., dpd(10)
    Rs = d * Rprev + rr; Zs = d * Rs + rr
    print(f'   (b) prediction with SIGNED regrets (Brown 2015 RBP-style CFR+ variant + #88 prediction): R_(t-1) = {Rprev:g},'
          f' r_t = {rr:g} -> R_t = {Rs:.2f} < 0 but Z_(t+1) = d R_t + r_t = {Zs:.2f} > 0: an action with negative cumulative'
          f' regret is played; the RBP window must be shortened by the prediction (deadline below).')
    # (c) empirical frequency in KP13: PDCFR+ actions with Q = 0 and Z > 0
    e = Core(G, 'pdcfr+'); n = m = 0
    for t in range(200):
        e.step()
        for p in (0, 1):
            for Q, Zv in zip(e.R[p], e.Z[p]):
                n += int(np.sum(Q <= 0)); m += int(np.sum((Q <= 0) & (Zv > 0)))
    print(f'   (c) negative result for the hypothesized clipped-regret failure: with the #88 recurrence, Q_t = 0 implies r_t <= 0'
          f' and hence Z_(t+1) = [d*0 + r_t]_+ = 0. KP13, 200 PDCFR+ iterations: {m} of {n} entries with Q = 0 had Z > 0.'
          f' The clipped failure is (a): Q can turn positive on the very next instantaneous regret, so every window is 0.')
    # (d) DCFR(1.5, 0, 2): negative regrets are halved every iteration -> bounded windows
    print('   (d) DCFR(beta = 0): R_- <- R_-/2 + r, |r| <= Delta  =>  sign stays negative for at most'
          ' k < log2(|R| / (2 Delta)) + 1 iterations (logarithmic windows); DCFR(beta > 0) and vanilla CFR give linear windows.')

class Masked(Core):
    """Core whose actions in `mask` are never played again (permanent pruning)."""
    def __init__(self, G, algo, at):
        super().__init__(G, algo); self.at = at; self.mask = [set(), set()]
    def beh(self, p):
        b = super().beh(p)
        for (i, a) in self.mask[p]:
            v = b[i].copy(); v[a] = 0.; s = v.sum(); b[i] = v / s if s > 0 else np.full(len(v), 1. / len(v))
        return b
    def step(self):
        if self.t == self.at:
            for p in (0, 1):
                for i, R in enumerate(self.R[p]):
                    for a in range(len(R)):
                        if R[a] < 0 and len(R) > 1: self.mask[p].add((i, a))
        super().step()

def partPerm():
    print('\nS. Fairness: pruning without reactivation')
    G = efg(Kuhn(13))
    for perm in (None, 20):
        c = BRP(G, 'cfr', True, permanent_after=perm)
        for _ in range(400): c.step()
        print(f'   KP13, {"BRP with reactivation" if perm is None else "BRP-condition actions pruned forever after t=20":48s}: NC after 400 = {c.nc_avg():.2e}')
    for name, g, at in (('RPS*', Matrix(RPS_STAR), 5), ('KP13', Kuhn(13), 20)):
        G = efg(g); base = Core(G, 'cfr'); c = Masked(G, 'cfr', at)
        for _ in range(400): base.step(); c.step()
        print(f'   {name}, negative-regret actions at t={at} pruned forever (no BR condition, no deadline): NC after 400 = '
              f'{c.nc_avg():.2e} (masked {sum(map(len, c.mask))} actions) vs unpruned {base.nc_avg():.2e}')

def partPortfolio():
    print('\nQ. Portfolio pruning (RPS* matrix): searcher plans = rows, rival witnesses = columns')
    M = np.array(RPS_STAR, float)
    def solve(rows, cols):
        from scipy.optimize import linprog
        n = len(rows); A = np.array([np.r_[-(M[rows][:, c]), 1.] for c in cols])
        res = linprog(np.r_[np.zeros(n), -1.], A_ub=A, b_ub=np.zeros(len(cols)), A_eq=[np.r_[np.ones(n), 0.]],
                      b_eq=[1.], bounds=[(0, None)] * n + [(None, None)], method='highs')
        x = np.zeros(3); x[rows] = res.x[:n]
        # rival mixture: dual of the restricted LP via the column LP
        res2 = linprog(np.r_[np.zeros(len(cols)), 1.], A_ub=np.array([np.r_[M[r][cols], -1.] for r in rows]),
                       b_ub=np.zeros(len(rows)), A_eq=[np.r_[np.ones(len(cols)), 0.]], b_eq=[1.],
                       bounds=[(0, None)] * len(cols) + [(None, None)], method='highs')
        y = np.zeros(3); y[cols] = res2.x[:len(cols)]
        return x, y, -res.fun
    rows, cols = [0, 1], [0]
    x, y, v = solve(rows, cols); price = M @ y - v
    print(f'   witnesses {{R}}: restricted value {v:.3f}; row prices vs rival mixture: R {price[0]:+.3f}, P {price[1]:+.3f}, '
          f'S {price[2]:+.3f} -> S excluded (price < 0)')
    cols = [0, 1]; x, y, v = solve(rows, cols); price = M @ y - v
    print(f'   after adding witness P: value {v:.3f}; prices R {price[0]:+.3f}, P {price[1]:+.3f}, S {price[2]:+.3f}'
          f' -> the exclusion certificate for S is stale (price now {"positive" if price[2] > 0 else "non-positive"})')
    xf, yf, vf = solve([0, 1, 2], [0, 1, 2])
    print(f'   full game equilibrium row mixture {np.round(xf, 3)}: S is essential (weight {xf[2]:.3f}) although it is in no'
          f' pure best response to the rival\'s first witness')

if __name__ == '__main__':
    partP(); partClip(); partPerm(); partPortfolio()
