# SPDX-License-Identifier: BSL-1.0
"""C5 safe blueprint improvement: exact fixtures for docs/c5-safe-blueprint-improvement.md (#95).

1. RPS+ (Brown et al. 2018) and Negamix RPS*: single-valued leaves vs multi-valued frontiers;
   constraint generation.
2. Kuhn (KP3, KP13): Unsafe, Resolve, Maxmargin and the absolute joint objective,
   for blueprints of three qualities.
3. Gift splitting: Reach-Maxmargin with split and unsplit gifts vs the joint trunk constraint.
4. Depth-limited search with a fixed own continuation (KP3, KP13, Leduc): single-valued, biased
   portfolio, constraint generation, exact multi-valued, equilibrium continuation, full depth.
5. Anytime acceptance: U(candidate) <= U(incumbent) vs U(candidate) <= L(incumbent).
"""
import numpy as np
from c5_efg import EFG, Matrix, Kuhn, Leduc, RPS_PLUS, RPS_STAR, root_row, lp_min_opponent_br
from scipy.optimize import linprog

# ------------------------------------------------------------------------------- helpers

def noisy_blueprint(G, p, eq, eps, rng):
    """Behavioural mix (1 - eps) * equilibrium + eps * Dirichlet noise; eps = 1 gives pure noise."""
    beq = G.behaviour(p, eq); beh = {}
    for i, b in beq.items():
        beh[i] = (1 - eps) * b + eps * rng.dirichlet(np.ones(len(b)))
    return G.realization(p, beh)

def uniform(G, p): return G.realization(p, {})

def choice_beh(G, p, q):
    return {i: np.eye(len(I['seqs']))[int(np.argmax(q[I['seqs']]))] for i, I in enumerate(G.iset[p])}

# ------------------------------------------------------------------------------- part 1

def restricted_matrix(M, plans):
    """max_x min_{tau in plans} x M tau (P0 maximizes)."""
    n = M.shape[0]; c = np.zeros(n + 1); c[-1] = -1
    A = np.array([np.r_[-(M @ t), 1.] for t in plans]); b = np.zeros(len(plans))
    res = linprog(c, A_ub=A, b_ub=b, A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                  bounds=[(0, None)] * n + [(None, None)], method='highs')
    return res.x[:n], -res.fun

def part1():
    print('1. RPS+ (Brown, Sandholm, Amos 2018, Section 2) and Negamix RPS* (games/matrix.hpp "perturbed")')
    for name, M in (('RPS+', np.array(RPS_PLUS, float)), ('RPS*', np.array(RPS_STAR, float))):
        G = EFG(Matrix(M)); x = G.equilibrium(0)[1:]; y = G.equilibrium(1)[1:]; v = x @ M @ y
        expl = lambda z: v - min(z @ M)
        leaf = M @ y                                            # single-valued leaf values (all equal)
        vert, _ = restricted_matrix(M, [y])                     # an LP vertex of the single-valued solve
        pure = [expl(np.eye(3)[k]) for k in range(3)]
        print(f'   {name}: equilibrium P0 {np.round(x, 4)}, value {v:.4f}; single-valued leaves {np.round(leaf, 4)} '
              f'(every P0 mixture solves the leaf game)')
        print(f'      exploitability of single-valued solutions: vertex {np.round(vert, 3)} -> {expl(vert):.4f};'
              f' pure rows {np.round(pure, 4)}')
        full, _ = restricted_matrix(M, list(np.eye(3)))
        print(f'      multi-valued (P1 chooses among its 3 pure continuations): {np.round(full, 4)}, exploitability {expl(full):.1e}')
        plans = [np.full(3, 1 / 3)]; log = []
        for it in range(6):
            xk, Lk = restricted_matrix(M, plans); col = int(np.argmin(xk @ M)); Uk = min(xk @ M)
            log.append((it, len(plans), Lk - Uk, expl(xk)))
            if Lk - Uk < 1e-12: break
            plans.append(np.eye(3)[col])
        print('      constraint generation from {uniform}: ' + '; '.join(
            f'it {i}: |T|={k} gap {g:.3g} expl {e:.3g}' for i, k, g, e in log))
    print('   Note: both games are antisymmetric 3x3 with a hidden first move; RPS* has a different matrix, '
          'equilibrium (1/7, 3/7, 3/7) and value 1/2 in [0,1] units.')

# ------------------------------------------------------------------------------- part 2

def kuhn_subgames(G, s):
    """Searcher P1; regions after P0's first action ('c' and 'b'); P0 root sequences into each."""
    o = 1 - s; subs = {}
    for K in ('c', 'b'):
        pred = (lambda K: lambda pub: pub.startswith(K))(K)
        free = {sq for i, I in enumerate(G.iset[s]) if pred(G.iset_pub[s][i]) for sq in I['seqs']}
        roots = []
        for i, I in enumerate(G.iset[o]):
            if I['parent'] == 0:
                sg = I['seqs'][I['acts'].index(K)]; roots.append(sg)
        subs[K] = dict(pred=pred, free=free, roots=roots)
    return subs

def solve_method(G, s, y_bp, x_bp, subs, keys, method):
    o = 1 - s; nv = G.n[s] + len(G.iset[o]) + 1
    qbp = G.br(o, y_bp)[2]; ncard = len([I for I in G.iset[o] if I['parent'] == 0])
    if method == 'joint':
        free = set().union(*[subs[K]['free'] for K in keys])
        return lp_min_opponent_br(G, s, free, y_bp, 'br')
    y = y_bp.copy(); info = {}
    for K in keys:
        sub = subs[K]
        roots = [dict(row=root_row(G, s, sg, sub['pred'], nv), cap=qbp[sg], norm=1. / ncard, xbp=x_bp[sg])
                 for sg in sub['roots']]
        if method == 'unsafe':
            for rt in roots: rt['cap'] = None
            sol = lp_min_opponent_br(G, s, sub['free'], y_bp, 'unsafe', roots)
        elif method == 'resolve':
            sol = lp_min_opponent_br(G, s, sub['free'], y_bp, 'none', roots)
        elif method == 'maxmargin':
            sol = lp_min_opponent_br(G, s, sub['free'], y_bp, 'margin', roots); info[K] = sol['t']
        elif method == 'resolve+best':                   # best point inside the Resolve-feasible set
            sol = lp_min_opponent_br(G, s, sub['free'], y_bp, 'br', roots)
        for sq in sub['free']: y[sq] = sol['r'][sq]
    return dict(r=y, info=info)

def part2(seeds=20):
    print('\n2. Safe re-solving in Kuhn: searcher P1, regions after P0\'s first action; E = P0\'s BR value '
          'against P1 (P1\'s exploitability term)')
    methods = ('unsafe', 'resolve', 'maxmargin', 'resolve+best', 'joint')
    for gname, g in (('KP3', Kuhn(3)), ('KP13', Kuhn(13))):
        G = EFG(g); s = 1; o = 0; subs = kuhn_subgames(G, s)
        xe, ye = G.equilibrium(0), G.equilibrium(1); Estar = G.br(o, ye)[0]
        for qual, eps in (('weak (uniform)', None), ('moderate (eps 0.3)', 0.3), ('strong (eps 0.03)', 0.03)):
            for keys in (('c',), ('c', 'b')):
                stats = {m: [] for m in methods}; mm_local = []; ebps = []
                for seed in range(seeds):
                    rng = np.random.default_rng(seed)
                    if eps is None: x_bp, y_bp = uniform(G, 0), uniform(G, 1)
                    else: x_bp, y_bp = noisy_blueprint(G, 0, xe, eps, rng), noisy_blueprint(G, 1, ye, eps, rng)
                    Ebp = G.br(o, y_bp)[0]; ebps.append(Ebp)
                    for m in methods:
                        out = solve_method(G, s, y_bp, x_bp, subs, keys, m)
                        stats[m].append(G.br(o, out['r'])[0] - Ebp)
                        if m == 'maxmargin': mm_local.append((min(out['info'].values()), stats[m][-1]))
                    if eps is None: break
                line = ', '.join(f'{m} {np.mean(v):+.4f}/{max(v):+.4f}' for m, v in stats.items())
                degen = sum(1 for t, d in mm_local if t <= 1e-9)
                print(f'   {gname} {qual}, regions {"+".join(keys)}: mean/worst dE: {line}; '
                      f'Maxmargin optimum t* = 0 (pinned by an unimprovable root) in {degen}/{len(mm_local)}; '
                      f'E_bp {np.mean(ebps):.4f}, full-depth E* {Estar:.4f}')

# ------------------------------------------------------------------------------- part 3

class GiftGame:
    """P0 type t (chance 1/2) chooses 'g' (terminal G[t]) or 'e'; public chance A/B; P1 (blind to t) picks 0/1."""
    def __init__(self, G, U): self.G, self.U = G, U
    def root(self): return ('d',)
    def terminal(self, s): return (len(s) == 3 and s[2] == 'g') or len(s) == 5
    def utility(self, s): return self.G[s[1]] if s[2] == 'g' else self.U[s[1], s[3], s[4]]
    def chance(self, s):
        if s == ('d',): return [(.5, ('p', 0)), (.5, ('p', 1))]
        if len(s) == 3: return [(.5, s + (0,)), (.5, s + (1,))]
        return None
    def player(self, s): return 0 if len(s) == 2 else 1
    def infoset(self, s): return (0, s[1]) if len(s) == 2 else (1, s[3])
    def actions(self, s):
        if len(s) == 2: return [('g', s + ('g',)), ('e', s + ('e',))]
        return [(str(a), s + (a,)) for a in (0, 1)]
    def pub(self, s): return '' if len(s) <= 2 else ('g' if s[2] == 'g' else 'e' + ('AB'[s[3]] if len(s) > 3 else ''))

def part3(trials=300):
    print('\n3. Gift splitting (Brown & Sandholm 2017, Section 5): P0 alternative "g" is terminal; regions A, B after chance')
    rng = np.random.default_rng(1); viol = {'split': 0, 'unsplit': 0, 'joint': 0}; gain = {k: [] for k in viol}
    for _ in range(trials):
        g = GiftGame(rng.uniform(-.5, 1, 2), rng.uniform(-1, 1, (2, 2, 2))); G = EFG(g); s, o = 1, 0
        y_bp = uniform(G, 1); E0 = G.br(o, y_bp)[0]; q = G.br(o, y_bp)[2]
        nv = G.n[s] + len(G.iset[o]) + 1; y = {k: y_bp.copy() for k in ('split', 'unsplit')}
        for K in 'AB':
            pred = (lambda K: lambda pub: pub == 'e' + K)(K)
            free = {sq for i, I in enumerate(G.iset[s]) if pred(G.iset_pub[s][i]) for sq in I['seqs']}
            for mode in ('split', 'unsplit'):
                roots = []
                for I in G.iset[o]:
                    se, sgf = I['seqs'][1], I['seqs'][0]
                    row = root_row(G, s, se, pred, nv); cap = row[:G.n[s]] @ y_bp + 0.   # z: P1 has no later o-infosets
                    gift = max(q[sgf], q[se]) - q[se]                                    # unnormalized, terminal alternative
                    cap += gift * (0.5 if mode == 'split' else 1.0)
                    roots.append(dict(row=row, cap=cap, norm=0.25, xbp=0.))
                sol = lp_min_opponent_br(G, s, free, y_bp, 'margin', roots)
                for sq in free: y[mode][sq] = sol['r'][sq]
        y['joint'] = lp_min_opponent_br(G, s, set(range(1, G.n[s])), y_bp, 'br')['r']
        for k in viol:
            d = G.br(o, y[k])[0] - E0; gain[k].append(d); viol[k] += d > 1e-9
    for k in viol:
        print(f'   {k:8s}: safety violations {viol[k]}/{trials}, mean dE {np.mean(gain[k]):+.4f}, best {min(gain[k]):+.4f}')

# ------------------------------------------------------------------------------- part 4

class Frontier:
    """Depth-limited search for searcher s: prefix above fpub, own continuation fixed below it."""
    def __init__(self, G, s, fpub):
        self.G, self.s, self.o, self.fpub = G, s, 1 - s, fpub
        o = self.o
        self.cont = [[fpub(G.iset_pub[p][i]) is not None for i in range(len(G.iset[p]))] for p in range(2)]
        self.type = {}                                              # rival continuation infoset -> type
        for i, I in enumerate(G.iset[o]):
            if not self.cont[o][i]: continue
            par = I['parent']; pi = G.seq_iset[o][par]
            k = I['key']; pv = k[1] if len(k) > 1 else None             # private state: types never merge cards
            if par == 0 or not self.cont[o][pi]: self.type[i] = (par, fpub(G.iset_pub[o][i]), pv)
            else: self.type[i] = self.type[pi]
        self.types = sorted(set(self.type.values()))
        self.tseqs = {J: [sq for i, J2 in self.type.items() if J2 == J for sq in G.iset[o][i]['seqs']]
                      for J in self.types}
        self.stype = {}                                             # searcher continuation infoset -> type
        for i, I in enumerate(G.iset[s]):
            if not self.cont[s][i]: continue
            par = I['parent']; pi = G.seq_iset[s][par]
            k = I['key']; pv = k[1] if len(k) > 1 else None
            if par == 0 or not self.cont[s][pi]: self.stype[i] = (par, fpub(G.iset_pub[s][i]), pv)
            else: self.stype[i] = self.stype[pi]
        self.stypes = sorted(set(self.stype.values()))

    def splan(self, beh, J):
        G, s = self.G, self.s; pi = np.zeros(G.n[s])
        for i, J2 in self.stype.items():
            if J2 != J: continue
            I = G.iset[s][i]; base = 1. if I['parent'] == J[0] else pi[I['parent']]
            pi[I['seqs']] = base * np.asarray(beh[i])
        return pi

    def own_portfolio(self, plans):
        """Searcher mixes, per own continuation type, over a portfolio of continuation plans; rival exact."""
        G, s, o = self.G, self.s, self.o; ns, nz = G.n[s], len(G.iset[o])
        lam = [(J, k) for J in self.stypes for k in range(len(plans[J]))]; nl = len(lam); nv = ns + nz + nl
        M = G.A.T.toarray() if o == 1 else G.A.toarray(); sign = -1. if o == 1 else 1.
        def qrow(sg):
            row = np.zeros(nv); row[:ns] = sign * M[sg]
            for j in G.children[o][sg]: row[ns + j] += 1.
            return row
        rows, rhs = [], []
        for sg in range(1, G.n[o]):
            row = qrow(sg); row[ns + G.seq_iset[o][sg]] -= 1.; rows.append(row); rhs.append(0.)
        Aeq, beq = [np.r_[1., np.zeros(nv - 1)]], [1.]
        for i, I in enumerate(G.iset[s]):
            if not self.cont[s][i]:
                row = np.zeros(nv); row[I['parent']] = -1.; row[I['seqs']] = 1.; Aeq.append(row); beq.append(0.)
            else:
                J = self.stype[i]
                for sq in I['seqs']:
                    row = np.zeros(nv); row[sq] = 1.
                    for k, (J2, kk) in enumerate(lam):
                        if J2 == J: row[ns + nz + k] = -plans[J][kk][sq]
                    Aeq.append(row); beq.append(0.)
        for J in self.stypes:
            row = np.zeros(nv); row[J[0]] = -1.
            for k, (J2, _) in enumerate(lam):
                if J2 == J: row[ns + nz + k] = 1.
            Aeq.append(row); beq.append(0.)
        bounds = [(0, None)] * ns + [(None, None)] * nz + [(0, None)] * nl
        res = linprog(qrow(0), A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=bounds, method='highs')
        assert res.status == 0, res.message
        return np.maximum(res.x[:ns], 0.)

    def own_bias_plans(self, beh_s, factor=5.):
        plans = {J: [self.splan(beh_s, J)] for J in self.stypes}
        labels = sorted({a for i in self.stype for a in self.G.iset[self.s][i]['acts']})
        groups = [[a] for a in labels if a not in ('b', 'r')] + [[a for a in labels if a in ('b', 'r')]]
        for grp in groups:
            bb = {}
            for i in self.stype:
                acts = self.G.iset[self.s][i]['acts']; w = np.array([factor if a in grp else 1. for a in acts])
                p = np.asarray(beh_s[i]) * w; bb[i] = p / p.sum()
            for J in self.stypes: plans[J].append(self.splan(bb, J))
        return plans

    def plan(self, beh, J):
        """Conditional rival realization on type J's continuation from a behaviour dict."""
        G, o = self.G, self.o; tau = np.zeros(G.n[o])
        for i, J2 in self.type.items():                             # creation order: parents first
            if J2 != J: continue
            I = G.iset[o][i]; base = 1. if (I['parent'] == J[0]) else tau[I['parent']]
            tau[I['seqs']] = base * np.asarray(beh[i])
        return tau

    def solve(self, cont_beh, portfolio=None):
        """min over the searcher prefix of the rival's BR; rival continuation restricted to `portfolio`
        (dict type -> list of plans) or exact (None). Searcher continuation = cont_beh."""
        G, s, o = self.G, self.s, self.o
        def extra(rows, rhs, Aeq, beq, bounds, c, ns, nz, nv):
            for i, I in enumerate(G.iset[s]):
                if not self.cont[s][i]: continue
                for sq, b in zip(I['seqs'], cont_beh[i]):
                    row = np.zeros(nv); row[sq] = 1.; row[I['parent']] = -b; Aeq.append(row); beq.append(0.)
        if portfolio is None:
            return lp_min_opponent_br(G, s, set(range(1, G.n[s])), None, 'br', extra=extra)['r']
        # restricted: dual over prefix rival infosets plus one leaf variable per type
        ns = G.n[s]; pre = [i for i in range(len(G.iset[o])) if not self.cont[o][i]]
        zi = {i: k for k, i in enumerate(pre)}; tj = {J: k for k, J in enumerate(self.types)}
        nv = ns + len(pre) + len(self.types)
        M = G.A.T.toarray() if o == 1 else G.A.toarray(); sign = -1. if o == 1 else 1.
        rows, rhs = [], []
        def qrow(sg):
            row = np.zeros(nv); row[:ns] = sign * M[sg]
            for j in G.children[o][sg]:
                if not self.cont[o][j]: row[ns + zi[j]] += 1.
            for J in self.types:
                if J[0] == sg: row[ns + len(pre) + tj[J]] += 1.
            return row
        for i in pre:
            for sg in G.iset[o][i]['seqs']:
                row = qrow(sg); row[ns + zi[i]] -= 1.; rows.append(row); rhs.append(0.)
        for J in self.types:
            for tau in portfolio[J]:
                row = np.zeros(nv); row[:ns] = sign * (tau[self.tseqs[J]] @ M[self.tseqs[J]])
                row[ns + len(pre) + tj[J]] -= 1.; rows.append(row); rhs.append(0.)
        Aeq, beq = [np.r_[1., np.zeros(nv - 1)]], [1.]
        for I in G.iset[s]:
            row = np.zeros(nv); row[I['parent']] = -1.; row[I['seqs']] = 1.; Aeq.append(row); beq.append(0.)
        extra(rows, rhs, Aeq, beq, None, None, ns, None, nv)
        bounds = [(0, None)] * ns + [(None, None)] * (nv - ns)
        res = linprog(qrow(0), A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=bounds, method='highs')
        assert res.status == 0, res.message
        return np.maximum(res.x[:ns], 0.), res.fun

    def deploy(self, r_prefix, cont_beh):
        G, s = self.G, self.s; beh = G.behaviour(s, r_prefix)
        for i in range(len(G.iset[s])):
            if self.cont[s][i]: beh[i] = cont_beh[i]
        return G.realization(s, beh)

    def bias_plans(self, beh_o, factor=5.):
        plans = {J: [self.plan(beh_o, J)] for J in self.types}
        labels = sorted({a for i in self.type for a in self.G.iset[self.o][i]['acts']})
        groups = [[a] for a in labels if a not in ('b', 'r')] + [[a for a in labels if a in ('b', 'r')]]
        for grp in groups:
            bb = {}
            for i in self.type:
                acts = self.G.iset[self.o][i]['acts']; w = np.array([factor if a in grp else 1. for a in acts])
                p = np.asarray(beh_o[i]) * w; bb[i] = p / p.sum()
            for J in self.types: plans[J].append(self.plan(bb, J))
        return plans

    def generate(self, cont_beh, start, max_iter=50):
        """Constraint generation: add the rival's best-response continuation plans until none is violated."""
        G, o = self.G, self.o; plans = {J: list(v) for J, v in start.items()}; log = []
        for it in range(max_iter):
            r, L = self.solve(cont_beh, plans); x = self.deploy(r, cont_beh)
            U, _, q = G.br(o, x); log.append((it, sum(len(v) for v in plans.values()), L, U))
            if U - L < 1e-10: break
            ch = choice_beh(G, o, q); added = 0
            for J in self.types:
                tau = self.plan(ch, J)
                if not any(np.allclose(tau, t) for t in plans[J]): plans[J].append(tau); added += 1
            if not added: break
        return x, log, plans

GAMES4 = (('KP3', lambda: Kuhn(3), {0: lambda p: p[:1] or None, 1: lambda p: p[:2] if len(p) >= 2 else None}),
          ('KP13', lambda: Kuhn(13), {0: lambda p: p[:1] or None, 1: lambda p: p[:2] if len(p) >= 2 else None}),
          ('Leduc', Leduc, {0: lambda p: p[:p.index(']') + 1] if ']' in p else None,
                            1: lambda p: p[:p.index(']') + 1] if ']' in p else None}))

def part4(seeds=(0, 1, 2)):
    print('\n4. Depth-limited search with the searcher\'s own continuation fixed (frontier: KP after the searcher\'s '
          'first action, Leduc after round 1).')
    print('   E = rival BR value against the searcher (its exploitability term); dE vs blueprint; NC = E_0 + E_1')
    summary = {}
    for gname, mk, fps in GAMES4:
        G = EFG(mk()); eq = [G.equilibrium(0), G.equilibrium(1)]; Estar = [G.br(1, eq[0])[0], G.br(0, eq[1])[0]]
        for qual, eps in (('weak', 1.0), ('moderate', 0.3), ('strong', 0.03)):
            rows = {}; ncg = []; rej_single = 0; tot = 0
            for seed in seeds:
                rng = np.random.default_rng(100 + seed)
                bp = [noisy_blueprint(G, 0, eq[0], eps, rng), noisy_blueprint(G, 1, eq[1], eps, rng)]
                res = {}
                for s in (0, 1):
                    o = 1 - s; F = Frontier(G, s, fps[s]); bs = G.behaviour(s, bp[s]); bo = G.behaviour(o, bp[o])
                    beq_s = G.behaviour(s, eq[s]); beq_o = G.behaviour(o, eq[o])
                    E = lambda x: G.br(o, x)[0]
                    single = {J: [F.plan(bo, J)] for J in F.types}
                    r, _ = F.solve(bs, single); xs = F.deploy(r, bs)
                    r, _ = F.solve(beq_s, {J: [F.plan(beq_o, J)] for J in F.types}); xse = F.deploy(r, beq_s)
                    r, _ = F.solve(bs, F.bias_plans(bo)); xb = F.deploy(r, bs)
                    xg, log, _ = F.generate(bs, single); ncg.append((len(log), log[-1][1] - len(F.types)))
                    xe = F.deploy(F.solve(bs), bs)
                    xee = F.deploy(F.solve(beq_s), beq_s)
                    xp = F.own_portfolio(F.own_bias_plans(bs)) if F.stypes else xe
                    res[s] = dict(bp=E(bp[s]), single=E(xs), single_eq=E(xse), bias=E(xb), cg=E(xg), exact=E(xe), own_portfolio=E(xp),
                                  exact_eq=E(xee), full=Estar[s])
                    tot += 1; rej_single += E(xs) > E(bp[s]) + 1e-12
                for m in res[0]:
                    rows.setdefault(m, []).append(res[0][m] + res[1][m])
            nc_bp = np.array(rows['bp'])
            line = '; '.join(f'{m} {np.mean(np.array(v) - nc_bp):+.4f}' for m, v in rows.items() if m != 'bp')
            print(f'   {gname} {qual}: NC_bp {np.mean(nc_bp):.4f}; mean dNC: {line}')
            print(f'      single-valued candidate worse than blueprint (would be rejected): {rej_single}/{tot}; '
                  f'constraint generation iterations / witnesses added: {ncg}')
            summary[(gname, qual)] = rows
    return summary

# ------------------------------------------------------------------------------- part 5

def part5(seeds=range(6)):
    print('\n5. Anytime acceptance (Leduc, searcher P0): incumbent = blueprint certified with trivial caps on half the '
          'rival types; lower bound from the blueprint witness plans')
    G = EFG(Leduc()); s, o = 0, 1; F = Frontier(G, s, GAMES4[2][2][0]); eq = [G.equilibrium(0), G.equilibrium(1)]
    Umax = max(abs(t[3]) for t in G.terms)
    def bound(x, capped, plans=None):
        """Rival BR with leaves: exact (None), witness max (plans) or trivial caps for `capped` types."""
        g = G.payoff_vec(o, x); q = g.copy(); V = np.zeros(len(G.iset[o]))
        leaf = {}
        for J in F.types:
            ex = None
            if plans is not None: ex = max(t[F.tseqs[J]] @ g[F.tseqs[J]] for t in plans[J])
            leaf[J] = ex
        # simpler sound cap: sum over J's terminals of cp * searcher reach * Umax (>= any plan's value)
        capv = {J: 0. for J in F.types}; tset = {J: set(F.tseqs[J]) for J in F.types}
        for cp, s0, s1, u, pub in G.terms:
            so, ss = (s1, s0) if o == 1 else (s0, s1)
            for J in F.types:
                if so in tset[J]: capv[J] += cp * x[ss] * Umax
        for i in range(len(G.iset[o]) - 1, -1, -1):
            I = G.iset[o][i]
            for sq in I['seqs']:
                q[sq] = g[sq] + sum(V[j] for j in G.children[o][sq] if not (F.cont[o][j] and F.type[j][0] == sq))
                for J in F.types:
                    if J[0] != sq: continue
                    if J in capped: q[sq] += capv[J]
                    elif leaf[J] is not None: q[sq] += leaf[J]
                    else: q[sq] += sum(V[j] for j in G.children[o][sq] if F.cont[o][j] and F.type[j] == J)
            V[i] = q[I['seqs']].max()
        top = g[0] + sum(V[j] for j in G.children[o][0] if not F.cont[o][j])
        for J in F.types:
            if J[0] == 0: top += capv[J] if J in capped else (leaf[J] if leaf[J] is not None else
                                                              sum(V[j] for j in G.children[o][0] if F.cont[o][j] and F.type[j] == J))
        return top
    acc1 = worse1 = acc2 = worse2 = missed2 = n = 0; acc2r = worse2r = 0
    for seed in seeds:
        rng = np.random.default_rng(200 + seed)
        bp = [noisy_blueprint(G, 0, eq[0], 0.3, rng), noisy_blueprint(G, 1, eq[1], 0.3, rng)]
        bs, bo = G.behaviour(s, bp[0]), G.behaviour(o, bp[1])
        capped = {J for J in F.types if rng.random() < .5}
        witness = {J: [F.plan(bo, J)] for J in F.types}
        x_inc = bp[0]; E_inc = G.br(o, x_inc)[0]
        assert abs(bound(x_inc, set()) - E_inc) < 1e-9
        U_inc, L_inc = bound(x_inc, capped), bound(x_inc, set(), witness)
        r, _ = F.solve(bs, witness); cands = [F.deploy(r, bs)]
        r, _ = F.solve(bs, F.bias_plans(bo)); cands.append(F.deploy(r, bs))
        cands.append(F.deploy(F.solve(bs), bs))
        _, log, plans = F.generate(bs, witness, max_iter=2)
        for x in cands:
            n += 1; Uc = bound(x, set()); Ec = G.br(o, x)[0]
            if Uc <= U_inc + 1e-12: acc1 += 1; worse1 += Ec > E_inc + 1e-12
            if Uc <= L_inc + 1e-12: acc2 += 1; worse2 += Ec > E_inc + 1e-12
            elif Ec < E_inc - 1e-12: missed2 += 1
            Lr = bound(x_inc, set(), plans)                       # refined incumbent lower bound
            if Uc <= Lr + 1e-12: acc2r += 1; worse2r += Ec > E_inc + 1e-12
    print(f'   candidates {n}: rule U_c <= U_inc accepts {acc1}, of which {worse1} are truly worse;'
          f' rule U_c <= L_inc accepts {acc2} (worse: {worse2}), misses {missed2} true improvements;'
          f' with the lower bound refined by generated witnesses it accepts {acc2r} (worse: {worse2r})')

# ------------------------------------------------------------------------------- part 6

def part6(seeds=range(8)):
    print('\n6. Nested safe re-solving along a trajectory (Leduc, searcher P1): step 1 re-solves the region after P0 checks;'
          ' step 2 re-solves the nested round-2 region after check-check with a range-fitting (unsafe) objective'
          ' under Resolve caps from the incumbent or from the blueprint')
    G = EFG(Leduc()); s, o = 1, 0; eq = [G.equilibrium(0), G.equilibrium(1)]
    nv = G.n[s] + len(G.iset[o]) + 1
    def region(pred):
        return {sq for i, I in enumerate(G.iset[s]) if pred(G.iset_pub[s][i]) for sq in I['seqs']}
    p1 = lambda pub: pub.startswith('c'); p2 = lambda pub: pub.startswith('cc/')
    roots_seq = [I['seqs'][I['acts'].index('c')] for I in G.iset[o] if I['parent'] == 0]
    out = {'current': [], 'stale': []}
    for seed in seeds:
        rng = np.random.default_rng(300 + seed)
        x_bp, y_bp = noisy_blueprint(G, 0, eq[0], 0.3, rng), noisy_blueprint(G, 1, eq[1], 0.3, rng)
        E_bp = G.br(o, y_bp)[0]
        y1 = lp_min_opponent_br(G, s, region(p1), y_bp, 'br')['r']; E1 = G.br(o, y1)[0]
        for mode, ref in (('current', y1), ('stale', y_bp)):
            q = G.br(o, ref)[2]
            roots = [dict(row=root_row(G, s, sg, p2, nv), cap=None, norm=1., xbp=x_bp[sg]) for sg in roots_seq]
            V = np.array([q[I['seqs']].max() for I in G.iset[o]])          # exact counterfactual BR values
            for rt in roots: rt['cap'] = rt['row'] @ np.r_[ref, V, 0.]
            sol = lp_min_opponent_br(G, s, region(p2), y1, 'unsafe', roots)
            out[mode].append((E_bp, E1, G.br(o, sol['r'])[0]))
    for mode, v in out.items():
        v = np.array(v)
        print(f'   caps from the {mode:7s} profile: E_bp {v[:, 0].mean():.4f} -> E_1 {v[:, 1].mean():.4f} -> E_2 '
              f'{v[:, 2].mean():.4f}; E_2 > E_1 in {(v[:, 2] > v[:, 1] + 1e-9).sum()}/{len(v)}, '
              f'E_2 > E_bp in {(v[:, 2] > v[:, 0] + 1e-9).sum()}/{len(v)}')

if __name__ == '__main__':
    part1(); part2(); part3(); part4(); part5(); part6()
