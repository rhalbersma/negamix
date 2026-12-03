# SPDX-License-Identifier: BSL-1.0
"""C5 procedural multi-valued frontier search (#95): docs/c5-procedural-frontier.md.

The restricted multi-valued game is an ordinary extensive-form game (the *augmented game*):
  prefix of the original game  ->  at a frontier history h:
     searcher chooses a portfolio member k at its frontier infoset  (private: the rival never sees k)
     rival chooses a witness plan j at its frontier infoset          (private: the searcher never sees j)
     terminal payoff v(h; k, j) = value of the original continuation under (pi_k, tau_j), chance enumerated.
It is solved by a procedural depth-first CFR+ / PDCFR+ / R-PDCFR+ traversal of the game spec: no sequence-form
matrix. The LP engine (c5_efg) is used only as an oracle.
"""
import numpy as np
from c5_efg import EFG, Matrix, Kuhn, Leduc, RPS_STAR
from c5_safe import Frontier, noisy_blueprint, choice_beh

ALPHA, GAMMA = 2.3, 5.
def disc(p): return 0. if p <= 0 else p ** ALPHA / (p ** ALPHA + 1.)

def priv(g, p, st):
    if isinstance(g, Matrix): return st[0] if (p == 0 and len(st) > 0) else None
    if isinstance(g, Kuhn): return st[1 + p] if st[0] == 'play' else None
    return st[1 + p] // 2 if st[0] == 'play' else None

# ------------------------------------------------------------------------------- augmented game

class Aug:
    def __init__(self, g, G, F, splans, oplans):
        self.g, self.G, self.F, self.s, self.o = g, G, F, F.s, F.o
        self.splans, self.oplans = splans, oplans               # type key -> list of behaviour dicts (by infoset index)
        self.cache = {}; self.cont_visits = 0
        # type keys (priv, fpub) for both players, mapped to Frontier types (parent seq, fpub)
        self.smap, self.omap = {}, {}
        pk = lambda k: None if (len(k) < 2 or type(g).__name__ == 'ABGame') else k[1]
        for i, J in F.stype.items():
            self.smap[(pk(G.iset[F.s][i]['key']), J[1])] = J
        for i, J in F.type.items():
            self.omap[(pk(G.iset[F.o][i]['key']), J[1])] = J
    def root(self): return ('o', self.g.root())
    def _front(self, st):
        return (not self.g.terminal(st)) and self.g.chance(st) is None and self.F.fpub(self.g.pub(st)) is not None
    def _tkeys(self, st):
        fp = self.F.fpub(self.g.pub(st))
        return (priv(self.g, self.s, st), fp), (priv(self.g, self.o, st), fp)
    def nplans(self, who, key):
        m, plans = (self.smap, self.splans) if who == 's' else (self.omap, self.oplans)
        return len(plans[m[key]]) if key in m else 1
    def terminal(self, x):
        return x[0] == 't' or (x[0] == 'o' and self.g.terminal(x[1]))
    def utility(self, x):
        if x[0] == 'o': return self.g.utility(x[1])
        return self.value(x[1], x[2], x[3])
    def chance(self, x):
        if x[0] != 'o' or self._front(x[1]): return None
        ch = self.g.chance(x[1])
        return None if ch is None else [(p, ('o', t)) for p, t in ch]
    def _kind(self, x): return 'fs' if (x[0] == 'o' and self._front(x[1])) else x[0]
    def player(self, x):
        k = self._kind(x)
        return self.s if k == 'fs' else self.o if k == 'fo' else self.g.player(x[1])
    def infoset(self, x):
        k = self._kind(x)
        if k == 'fs': ks, _ = self._tkeys(x[1]); return ('F', self.s, ks)
        if k == 'fo': _, ko = self._tkeys(x[1]); return ('F', self.o, ko)     # does not contain the searcher's k
        return self.g.infoset(x[1])
    def actions(self, x):
        k = self._kind(x)
        if k == 'fs':
            ks, _ = self._tkeys(x[1]); return [(f'k{i}', ('fo', x[1], i)) for i in range(self.nplans('s', ks))]
        if k == 'fo':
            _, ko = self._tkeys(x[1]); return [(f'j{i}', ('t', x[1], x[2], i)) for i in range(self.nplans('o', ko))]
        return [(a, ('o', t)) for a, t in self.g.actions(x[1])]
    def pub(self, x): return self.g.pub(x[1]) + ('|F' if x[0] in ('fo', 't') or self._kind(x) == 'fs' else '')

    def value(self, st, k, j):
        key = (st, k, j)
        if key in self.cache: return self.cache[key]
        ks, ko = self._tkeys(st)
        bs = self.splans[self.smap[ks]][k] if ks in self.smap else {}
        bo = self.oplans[self.omap[ko]][j] if ko in self.omap else {}
        v = self._eval(st, bs, bo); self.cache[key] = v; return v
    def _eval(self, st, bs, bo):
        g, G = self.g, self.G; self.cont_visits += 1
        if g.terminal(st): return g.utility(st)
        ch = g.chance(st)
        if ch is not None: return sum(p * self._eval(t, bs, bo) for p, t in ch)
        p = g.player(st); i = G.ikey[p][g.infoset(st)]; b = (bs if p == self.s else bo)[i]
        return sum(q * self._eval(t, bs, bo) for q, (_, t) in zip(b, g.actions(st)) if q > 0)

# ------------------------------------------------------------------------------- procedural solvers

class Solver:
    """Alternating CFR+ / PDCFR+ / R-PDCFR+ on a game spec (depth-first, tabular, per-infoset state)."""
    def __init__(self, spec, algo='pdcfr+'):
        self.spec, self.algo = spec, algo
        self.R, self.Z, self.avg = {}, {}, {}
        self.t = 0; self.visits = 0; self.rows = 0; self.budget = 0.; self.fallbacks = 0; self.evals = 0
        self.stat = {}                                           # sufficient statistics for new-action regrets

    def strat(self, I, n):
        R = self.R.get(I)
        if R is None or len(R) < n: self._extend(I, n)
        z = self.Z[I] if self.algo != 'cfr+' else self.R[I]
        s = z.sum(); return z / s if s > 0 else np.full(n, 1. / n)

    def _extend(self, I, n, init=None):
        for d in (self.R, self.Z, self.avg):
            old = d.get(I, np.zeros(0)); d[I] = np.r_[old, np.zeros(n - len(old))]
        if init is not None: self.R[I][-1] = self.Z[I][-1] = init

    def _walk(self, x, upd, pi, inst, acc, frozen=None):
        sp = self.spec; self.visits += 1
        if sp.terminal(x): return sp.utility(x)
        ch = sp.chance(x)
        if ch is not None: return sum(p * self._walk(t, upd, (pi[0], pi[1], pi[2] * p), inst, acc, frozen) for p, t in ch)
        p = sp.player(x); I = sp.infoset(x); acts = sp.actions(x); n = len(acts)
        sig = frozen[I] if (frozen is not None and I in frozen and p != upd) else self.strat(I, n)
        if len(sig) < n: sig = np.r_[sig, np.zeros(n - len(sig))]
        if acc is not None and p in acc[0]:
            a = self.avg[I]; a[:n] += acc[1] * pi[p] * sig
        if p == upd:
            v = np.array([self._walk(t, upd, tuple(pi[k] * sig[a] if k == p else pi[k] for k in range(3)), inst, acc, frozen)
                          for a, (_, t) in enumerate(acts)])
            val = sig @ v; sign = 1. if p == 0 else -1.; cf = pi[1 - p] * pi[2]
            r = inst.setdefault(I, np.zeros(n))
            if len(r) < n: r = inst[I] = np.r_[r, np.zeros(n - len(r))]
            r += cf * sign * (v - val)
            if I[0] == 'F' and I[1] == upd:                        # sufficient statistic at frontier choices
                st = self.stat.setdefault(I, {'w': {}, 'v': 0.})
                key = (x[1], x[2]) if x[0] == 'fo' else (x[1], None)
                st['w'][key] = st['w'].get(key, 0.) + cf * sign; st['v'] += cf * sign * val
            return val
        val = 0.
        for a, (_, t) in enumerate(acts):
            if sig[a] > 0: val += sig[a] * self._walk(t, upd, tuple(pi[k] * sig[a] if k == p else pi[k] for k in range(3)), inst, acc, frozen)
        return val

    def _update(self, inst, t):
        for I, r in inst.items():
            self.rows += 1
            if len(self.R[I]) < len(r): self._extend(I, len(r))
            if self.algo == 'cfr+':
                self.R[I] = np.maximum(0., self.R[I] + r)
            else:
                self.R[I] = np.maximum(0., disc(t - 1) * self.R[I] + r)
                self.Z[I] = np.maximum(0., disc(t) * self.R[I] + r)
        if self.algo != 'cfr+':
            for st in self.stat.values():                      # discount the statistic like the regrets
                for k in st['w']: st['w'][k] *= disc(t)
                st['v'] *= disc(t)

    def snapshot(self, player):
        return {I: self.strat(I, len(self.R[I])).copy() for I in self.R}

    def iterate(self, n=1):
        sp = self.spec
        for _ in range(n):
            self.t += 1; t = self.t; w = float(t) if self.algo == 'cfr+' else float(t) ** GAMMA
            x_t = self.snapshot(0)
            acc0 = (set(), 0.) if self.algo == 'rpdcfr+' else ({0}, w)
            inst = {}; v0 = self._walk(sp.root(), 0, (1., 1., 1.), inst, acc0); self._update(inst, t)
            # seat 0's average: CFR+/PDCFR+ accumulate its own iterate x_t; R-PDCFR+ the iterate seat 1 faced
            frozen = None
            if self.algo == 'rpdcfr+':
                self.evals += 1
                v_new = self._walk(sp.root(), -1, (1., 1., 1.), {}, None)          # u(x_{t+1}, y_t)
                r = v_new - v0
                if self.budget + w * r >= 0: self.budget += w * r
                else: frozen = x_t; self.fallbacks += 1                         # simultaneous round
                inst = {}; self._walk(sp.root(), 1, (1., 1., 1.), inst, ({0, 1}, w), frozen)
            else:
                inst = {}; self._walk(sp.root(), 1, (1., 1., 1.), inst, ({1}, w))
            self._update(inst, t)

    def behaviour(self, kind='avg'):
        out = {}
        for I in self.R:
            z = self.avg[I] if kind == 'avg' else self.strat(I, len(self.R[I]))
            s = z.sum(); out[I] = z / s if s > 0 else np.full(len(z), 1. / len(z))
        return out

# ------------------------------------------------------------------------------- oracles and deployment

class Oracle:
    def __init__(self, aug):
        self.aug = aug; self.A = EFG(aug)
    def real(self, p, beh):
        A = self.A; b = {i: beh[I['key']] for i, I in enumerate(A.iset[p]) if I['key'] in beh}
        return A.realization(p, b)
    def R(self, beh):                                          # rival BR in the restricted (augmented) game
        return self.A.br(self.aug.o, self.real(self.aug.s, beh))[0]
    def LB(self, beh):                                         # -searcher BR value vs rival average: lower bound on V_R*
        return -self.A.br(self.aug.s, self.real(self.aug.o, beh))[0]
    def VR(self):
        return self.A.br(self.aug.o, self.A.equilibrium(self.aug.s))[0]

def deploy(aug, beh, p=None):
    """Original-game realization of player p from augmented behaviour: prefix as is, continuation by
    realization-weighted mixture of the chosen plans."""
    G, F = aug.G, aug.F; p = aug.s if p is None else p
    cont = F.cont[p]; r = np.zeros(G.n[p]); r[0] = 1.
    for i, I in enumerate(G.iset[p]):
        if cont[i]: continue
        b = beh.get(I['key']); k = len(I['seqs'])
        r[I['seqs']] = r[I['parent']] * (np.full(k, 1. / k) if b is None else b)
    types, plans, m, mk = ((F.stypes, aug.splans, aug.smap, F.splan) if p == aug.s else
                           (F.types, aug.oplans, aug.omap, F.plan))
    inv = {J: key for key, J in m.items()}
    for J in types:
        lam = beh.get(('F', p, inv[J]))
        lam = np.full(len(plans[J]), 1. / len(plans[J])) if lam is None else lam[:len(plans[J])]
        mix = sum(l * mk(pl, J) for l, pl in zip(lam, plans[J]))
        seqs = [sq for i2, J2 in (F.stype if p == aug.s else F.type).items() if J2 == J for sq in G.iset[p][i2]['seqs']]
        r[seqs] = r[J[0]] * mix[seqs]
    return r

def full_plans(F, beh, who):
    return ({J: [beh] for J in F.stypes} if who == 's' else {J: [beh] for J in F.types})

GAMES = {'RPS*': (lambda: Matrix(RPS_STAR), {0: lambda p: p[:1] or None}),
         'KP3': (lambda: Kuhn(3), {0: lambda p: p[:1] or None, 1: lambda p: p[:2] if len(p) >= 2 else None}),
         'KP13': (lambda: Kuhn(13), {0: lambda p: p[:1] or None, 1: lambda p: p[:2] if len(p) >= 2 else None}),
         'Leduc': (Leduc, {0: lambda p: p[:p.index(']') + 1] if ']' in p else None})}

def setup(name, s, eps, seed):
    mk, fps = GAMES[name]; g = mk(); G = EFG(g); F = Frontier(G, s, fps[s]); o = 1 - s
    eq = [G.equilibrium(0), G.equilibrium(1)]; rng = np.random.default_rng(100 + seed)
    bp = [noisy_blueprint(G, 0, eq[0], eps, rng), noisy_blueprint(G, 1, eq[1], eps, rng)]
    bs, bo = G.behaviour(s, bp[s]), G.behaviour(o, bp[o])
    E = lambda x: G.br(o, x)[0]
    return dict(g=g, G=G, F=F, s=s, o=o, eq=eq, bp=bp, bs=bs, bo=bo, E=E, Estar=E(eq[s]), Ebp=E(bp[s]))

def bias_beh(G, p, beh, idx, factor=5.):
    """Biased variants of a behaviour (generic: one per action label group, as in Pluribus)."""
    labels = sorted({a for I in G.iset[p] for a in I['acts']})
    groups = [[a] for a in labels if a not in ('b', 'r')] + [[a for a in labels if a in ('b', 'r')]]
    out = []
    for grp in groups:
        bb = {}
        for i in idx:
            acts = G.iset[p][i]['acts']; w = np.array([factor if a in grp else 1. for a in acts])
            q = np.asarray(beh[i]) * w; bb[i] = q / q.sum()
        out.append(bb)
    return out

def rival_br_plans(c, F, x):
    """Exact rival best response to the deployed x: one pure plan per rival type (the opponent oracle)."""
    G = c['G']; val, _, q = G.br(c['o'], x); ch = choice_beh(G, c['o'], q)
    return val, ch

def searcher_pricing(c, F, aug, r_o, beh_aug):
    """Searcher oracle: best-response continuation per own type against the rival realization r_o and the
    reduced cost rho_J = v_J(BR plan) - v_J(current mixture) >= 0 (searcher's counterfactual payoff)."""
    G, s = c['G'], c['s']; g_s = G.payoff_vec(s, r_o); _, _, q = G.br(s, r_o); ch = choice_beh(G, s, q)
    inv = {J: key for key, J in aug.smap.items()}; out = {}
    for J in F.stypes:
        seqs = [sq for i, J2 in F.stype.items() if J2 == J for sq in G.iset[s][i]['seqs']]
        new = F.splan(ch, J); lam = beh_aug.get(('F', s, inv[J]))
        lam = np.full(len(aug.splans[J]), 1. / len(aug.splans[J])) if lam is None else lam[:len(aug.splans[J])]
        cur = sum(l * F.splan(pl, J) for l, pl in zip(lam, aug.splans[J]))
        out[J] = (float(new[seqs] @ g_s[seqs] - cur[seqs] @ g_s[seqs]), ch)
    return out

# ------------------------------------------------------------------------------- small helpers

class ABGame:
    """Rival P1 picks region A or B (public); the searcher P0 then picks x or y. Rival payoff: A: x 1, y 0;
    B: x 0.9, y 0. Blueprint: x everywhere. Static relevance counterexample (Track 5b)."""
    def root(self): return ''
    def terminal(self, s): return len(s) == 2
    def utility(self, s): return -{('A', 'x'): 1., ('A', 'y'): 0., ('B', 'x'): .9, ('B', 'y'): 0.}[(s[0], s[1])]
    def chance(self, s): return None
    def player(self, s): return 1 if s == '' else 0
    def infoset(self, s): return (1,) if s == '' else (0, s)
    def actions(self, s): return [(a, s + a) for a in ('AB' if s == '' else 'xy')]
    def pub(self, s): return s

_priv0 = priv
def priv(g, p, st):
    if isinstance(g, ABGame): return None
    return _priv0(g, p, st)
GAMES['AB'] = (ABGame, {0: lambda p: p[:1] or None})

def tree_size(g):
    n = 0; stack = [g.root()]
    while stack:
        st = stack.pop(); n += 1
        if g.terminal(st): continue
        ch = g.chance(st)
        stack.extend(t for _, t in ch) if ch is not None else stack.extend(t for _, t in g.actions(st))
    return n

def pure_plans(G, p, idx, limit=64):
    """All pure behaviours over the infosets idx (for complete witness sets in tiny types)."""
    idx = list(idx); combos = [[]]
    for i in idx:
        combos = [c + [a] for c in combos for a in range(len(G.iset[p][i]['seqs']))]
        if len(combos) > limit: return None
    return [{i: np.eye(len(G.iset[p][i]['seqs']))[a] for i, a in zip(idx, c)} for c in combos]

def same_plan(F, who, a, b, J):
    f = F.splan if who == 's' else F.plan
    return np.allclose(f(a, J), f(b, J))

# ------------------------------------------------------------------------------- incremental loop

def run_loop(c, budget, schedule='decomp', warm='carry', sgen='none', algo='pdcfr+', check=10, sbias=False,
             static_types=None, log=None):
    """Interleaved restricted optimization and continuation generation, with transaction acceptance.

    schedule: 'solve' | 'fixed' | 'stall' | 'decomp' | 'every';  warm: 'cold' | 'carry' | 'reset_avg' | 'partial' | 'recon'
    sgen: searcher-side generation 'none' | 'all' | 'pricing' | 'static'."""
    G, F, g, s, o = c['G'], c['F'], c['g'], c['s'], c['o']
    N = tree_size(g); scont = list(F.stype)
    splans = {J: [c['bs']] + (bias_beh(G, s, c['bs'], scont) if sbias else []) for J in F.stypes}
    oplans = {J: [c['bo']] for J in F.types}
    aug = Aug(g, G, F, splans, oplans); S = Solver(aug, algo)
    inc, Einc = c['bp'][s], c['Ebp']; work = 0; rounds = 0; cand = []; last_R = None; since = 0; cert = 0
    nonfront = 0
    def cost(): return S.visits + aug.cont_visits + work
    while cost() < budget:
        it = 1 if schedule == 'every' else check
        S.iterate(it); since += it
        b = S.behaviour('avg'); x = deploy(aug, b); Ex, ch = rival_br_plans(c, F, x); work += N; cert += N
        cand.append(Ex)
        if Ex <= Einc + 1e-15: inc, Einc = x, Ex
        O = Oracle(aug); Rx = O.R(b); LBx = O.LB(b); work += 2 * (S.visits // max(S.t, 1)) // 2
        miss, opt = Ex - Rx, Rx - LBx
        pricing = {}
        if sgen != 'none':
            r_o = deploy(aug, b, p=o); work += N
            pricing = searcher_pricing(c, F, aug, r_o, b)
        rho = sum(max(v[0], 0.) for J, v in pricing.items()
                  if sgen != 'static' or J in static_types)
        sched = {'solve': opt < 1e-6 * max(1., abs(Rx)) or since >= 2000, 'fixed': True, 'every': True,
                 'stall': last_R is not None and abs(last_R - Rx) < 1e-4 * max(abs(Rx), 1e-3)}
        gen_o = sched.get(schedule, miss > opt)                 # 'decomp': the larger error term decides
        gen_s = sched.get(schedule, rho > opt)
        last_R = Rx
        if log is not None: log.append((S.t, cost(), Ex, Rx, LBx, sum(map(len, oplans.values())), sum(map(len, splans.values()))))
        if not (gen_o or gen_s): continue
        since = 0; added = []
        if gen_o:
            for J in F.types:
                if not any(same_plan(F, 'o', ch, w, J) for w in oplans[J]): oplans[J].append(ch); added.append(('F', o))
        if gen_s:
            for J, (rr, chs) in pricing.items():
                if sgen == 'pricing' and rr <= 1e-9: continue
                if sgen == 'static' and J not in static_types: continue
                if not any(same_plan(F, 's', chs, w, J) for w in splans[J]): splans[J].append(chs); added.append(('F', s))
        if not added:
            if miss <= 1e-12 and opt <= 1e-9 and rho <= 1e-12: break
            continue
        rounds += 1; aug.cache.clear() if False else None
        if warm == 'cold':
            v, cv = S.visits, aug.cont_visits; S = Solver(aug, algo); S.visits = v
        elif warm == 'reset_avg':
            for I in S.avg: S.avg[I][:] = 0.
        elif warm in ('partial', 'recon'):
            for I in list(S.R):
                if I[0] == 'F':
                    n = len(aug.actions(next(iter([None]))) if False else S.R[I])
                    if warm == 'partial': S.R[I][:] = 0.; S.Z[I][:] = 0.; S.avg[I][:] = 0.
            if warm == 'recon':
                for I, st in S.stat.items():
                    J = aug.omap.get(I[2]) if I[1] == o else aug.smap.get(I[2])
                    if J is None: continue
                    nplan = len(oplans[J]) if I[1] == o else len(splans[J])
                    old = len(S.R[I])
                    for k in range(old, nplan):
                        tot = 0.
                        for (stt, kk), wgt in st['w'].items():
                            tot += wgt * (aug.value(stt, kk, k) if I[1] == o else aug.value(stt, k, kk if kk is not None else 0))
                        S._extend(I, k + 1, init=max(0., tot - st['v']))
    return dict(E_inc=Einc, E_last=cand[-1], rounds=rounds, wit=sum(map(len, oplans.values())) - len(F.types),
                splans_added=sum(map(len, splans.values())) - len(F.stypes) * (4 if sbias else 1), work=cost(),
                iters=S.t, rows=S.rows, cert=cert, cont=aug.cont_visits, cand=cand)

# ------------------------------------------------------------------------------- experiments

def fmt(v): return f'{v:+.2e}' if abs(v) < 1e-3 and v != 0 else f'{v:+.4f}'

def partA(T=(10, 100, 1000)):
    print('A. Parity: augmented-game CFR+ / PDCFR+ / R-PDCFR+ against the exact restricted LP optimum V_R*.')
    print('   Ledger at the PDCFR+ average after the last T: E - V* = [E - R] missing + [R - V_R*] optimization'
          ' - [V_P* - V_R*] rival optimism + [V_P* - V*] portfolio')
    for name, s, eps, Tmax in (('RPS*', 0, .3, 1000), ('KP3', 0, .03, 1000), ('KP3', 0, .3, 1000), ('KP3', 1, .03, 1000),
                               ('KP13', 0, .03, 300), ('KP13', 1, .3, 300)):
        c = setup(name, s, eps, 0); G, F = c['G'], c['F']; scont = list(F.stype)
        splans = {J: [c['bs']] + bias_beh(G, s, c['bs'], scont) for J in F.stypes}
        VP = c['E'](F.own_portfolio({J: [F.splan(b, J) for b in v] for J, v in splans.items()})) if F.stypes else c['E'](F.deploy(F.solve(c['bs']), c['bs']))
        for wname in ('{bp}', 'complete'):
            if wname == '{bp}': oplans = {J: [c['bo']] for J in F.types}
            else:
                oplans = {}
                for J in F.types:
                    idx = [i for i, J2 in F.type.items() if J2 == J]; pp = pure_plans(G, c['o'], idx)
                    oplans[J] = [{**c['bo'], **p} for p in pp]
            aug = Aug(c['g'], G, F, splans, oplans); O = Oracle(aug); VR = O.VR(); out = []
            for algo in ('cfr+', 'pdcfr+', 'rpdcfr+'):
                S = Solver(aug, algo); res = []
                for t in [t for t in T if t <= Tmax]:
                    S.iterate(t - S.t); b, bc = S.behaviour('avg'), S.behaviour('cur')
                    res.append(f'{t}:{O.R(b) - VR:.1e}/{O.R(bc) - VR:.1e}')
                out.append(f'{algo} ' + ' '.join(res) + (f' (fallbacks {S.fallbacks})' if algo == 'rpdcfr+' else ''))
                if algo == 'pdcfr+':
                    E = c['E'](deploy(aug, b)); R = O.R(b)
                    led = (E - R, R - VR, VP - VR, VP - c['Estar'])
            print(f'   {name} s={s} eps={eps} witnesses {wname}: V_R* {VR:.4f}, V_P* {VP:.4f}, V* {c["Estar"]:.4f}, E_bp {c["Ebp"]:.4f}')
            print('      R - V_R* (avg/cur): ' + ' | '.join(out))
            print(f'      ledger: E {E:.4f} - V* = {fmt(led[0])} + {fmt(led[1])} - {fmt(led[2])} + {fmt(led[3])} '
                  f'(check {E - c["Estar"] - (led[0] + led[1] - led[2] + led[3]):.1e}); augmented-game NC is not '
                  f'a full-game bound: missing gap {fmt(led[0])}')

def partB():
    print('\nB. Continuation mixtures: realization weighting vs naive per-infoset averaging')
    # minimal counterexample: I1 {a, b}; after a, I2 {c, d}; searcher payoffs (a,c) 1, (a,d) 0, b 0.5
    pay = {('a', 'c'): 1., ('a', 'd'): 0., 'b': .5}
    def val(pa, pc): return pa * (pc * 1. + (1 - pc) * 0.) + (1 - pa) * .5
    for name, p1, p2 in (('disjoint support', (1., 1.), (0., 0.)), ('shared support', (.9, 1.), (.1, 0.))):
        lam = .5; target = lam * val(*p1) + (1 - lam) * val(*p2)
        pa = lam * p1[0] + (1 - lam) * p2[0]
        rw = (lam * p1[0] * p1[1] + (1 - lam) * p2[0] * p2[1]) / pa
        naive = lam * p1[1] + (1 - lam) * p2[1]
        print(f'   {name}: plan1 P(a)={p1[0]}, P(c|a)={p1[1]}; plan2 P(a)={p2[0]}, P(c|a)={p2[1]}; mixture value {target:.3f};'
              f' realization-weighted P(c|a) {rw:.2f} -> {val(pa, rw):.3f}; naive {naive:.2f} -> {val(pa, naive):.3f}')
    c = setup('Leduc', 0, .03, 0); G, F = c['G'], c['F']; scont = list(F.stype)
    plans = [c['bs']] + bias_beh(G, 0, c['bs'], scont)
    splans = {J: plans for J in F.stypes}; oplans = {J: [c['bo']] for J in F.types}
    aug = Aug(c['g'], G, F, splans, oplans)
    beh = {('F', 0, k): np.full(4, .25) for k in aug.smap}
    beh.update({I['key']: c['bs'][i] for i, I in enumerate(G.iset[0]) if not F.cont[0][i]})
    x_rw = deploy(aug, beh)
    nb = dict(c['bs'])
    for i in scont: nb[i] = sum(p[i] for p in plans) / 4
    x_nv = G.realization(0, nb)
    rng = np.random.default_rng(0); worst = 0.
    for _ in range(20):
        y = G.realization(1, {i: rng.dirichlet(np.ones(len(I['seqs']))) for i, I in enumerate(G.iset[1])})
        mix = np.mean([G.value(G.realization(0, {**c['bs'], **p}), y) for p in plans])
        worst = max(worst, abs(G.value(x_rw, y) - mix))
        nv_err = abs(G.value(x_nv, y) - mix)
    print(f'   Leduc, uniform mixture of {{blueprint, 3 biased}}: |value(realization-weighted) - mixture value| <= {worst:.1e}'
          f' on 20 random rivals; naive averaging error {nv_err:.1e}; exploitability rw {c["E"](x_rw):.4f}, naive {c["E"](x_nv):.4f}')

def partC(budget_k=400_000, budget_l=3_000_000):
    print('\nC. Incremental opponent-witness generation with PDCFR+ (searcher continuation fixed at the blueprint)')
    for name, eps, budget in (('KP13', .03, budget_k), ('Leduc', .03, budget_l)):
        c = setup(name, 0, eps, 0); F = c['F']
        Efix = c['E'](F.deploy(F.solve(c['bs']), c['bs'])); den = c['Ebp'] - Efix
        print(f'   {name} strong: E_bp {c["Ebp"]:.4f}, exact fixed-continuation optimum {Efix:.4f}; budget {budget} work units')
        for sch in ('solve', 'fixed', 'stall', 'decomp', 'every'):
            r = run_loop(c, budget, schedule=sch)
            print(f'      schedule {sch:6s}: E_inc {r["E_inc"]:.5f} ({(c["Ebp"] - r["E_inc"]) / den:.0%} of gain), last candidate '
                  f'{r["E_last"]:.5f}, rounds {r["rounds"]}, witnesses {r["wit"]}, iterations {r["iters"]}, '
                  f'certificate work {r["cert"]}, continuation evals {r["cont"]}')
        for warm in ('cold', 'carry', 'reset_avg', 'partial', 'recon'):
            r = run_loop(c, budget, schedule='decomp', warm=warm)
            print(f'      warm start {warm:9s}: E_inc {r["E_inc"]:.5f} ({(c["Ebp"] - r["E_inc"]) / den:.0%}), iterations {r["iters"]}, '
                  f'rounds {r["rounds"]}, candidates worse than blueprint {sum(e > c["Ebp"] + 1e-12 for e in r["cand"])}/{len(r["cand"])}')

def partD(budget_k=600_000, budget_l=6_000_000):
    print('\nD. Both-player continuation generation (searcher oracle priced against the restricted rival average)')
    for name, eps, budget in (('KP13', .3, budget_k), ('KP13', .03, budget_k), ('Leduc', .03, budget_l)):
        c = setup(name, 0, eps, 0); G, F = c['G'], c['F']; den = c['Ebp'] - c['Estar']
        assert den > 1e-6, 'full-depth gain too small for a relative measure'
        x0 = c['bp'][0]; _, ch = rival_br_plans(c, F, x0)
        y0 = G.realization(1, {**c['bo'], **ch})
        reach = G.realization(0, c['bs'])
        static = {J for J in F.stypes if reach[J[0]] > 1e-9 and
                  any(y0[sq] > 1e-9 for i, J2 in F.type.items() for sq in G.iset[1][i]['seqs'] if J2[1] == J[1])}
        pf = c['E'](F.own_portfolio({J: [F.splan(b, J) for b in [c['bs']] + bias_beh(G, 0, c['bs'], list(F.stype))] for J in F.stypes}))
        print(f'   {name} eps={eps}: E_bp {c["Ebp"]:.4f}, E* {c["Estar"]:.4f}; LP reference with the Pluribus-style portfolio '
              f'{pf:.4f} ({(c["Ebp"] - pf) / den:.0%})')
        for sgen, sb in (('none', False), ('none', True), ('all', False), ('pricing', False), ('static', False)):
            r = run_loop(c, budget, schedule='decomp', sgen=sgen, sbias=sb, static_types=static)
            print(f'      searcher generation {sgen + ("+bias" if sb else ""):12s}: E_inc {r["E_inc"]:.5f} '
                  f'({(c["Ebp"] - r["E_inc"]) / den:.0%} of full-depth gain), searcher plans added {r["splans_added"]}, '
                  f'witnesses {r["wit"]}, rounds {r["rounds"]}, iterations {r["iters"]}, work {r["work"]}')

def partE():
    print('\nE. Static relevance counterexample (AB game): blueprint x everywhere, rival 0.99 A')
    g = ABGame(); G = EFG(g); F = Frontier(G, 0, lambda p: p[:1] or None)
    bs = {i: np.array([1., 0.]) for i in range(len(G.iset[0]))}; bo = {0: np.array([.99, .01])}
    bp = [G.realization(0, bs), G.realization(1, bo)]; E = lambda x: G.br(1, x)[0]
    c = dict(g=g, G=G, F=F, s=0, o=1, bp=bp, bs=bs, bo=bo, E=E, Ebp=E(bp[0]), Estar=E(G.equilibrium(0)))
    static = {J for J in F.stypes if J[1] == 'A'}
    for sgen in ('static', 'pricing', 'all'):
        r = run_loop(c, 50_000, schedule='decomp', sgen=sgen, static_types=static)
        print(f'   {sgen:8s}: E_inc {r["E_inc"]:.3f} (E_bp {c["Ebp"]:.2f}, E* {c["Estar"]:.2f}), searcher plans added {r["splans_added"]}')

if __name__ == '__main__':
    partA(); partB(); partC(); partD(); partE()
