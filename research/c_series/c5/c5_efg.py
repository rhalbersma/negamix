# SPDX-License-Identifier: BSL-1.0
"""Small exact sequence-form engine for the C5 safe-improvement fixtures (#95).

Games: sequential matrix games (RPS+, RPS*), Kuhn with n cards (KP3, KP13), Leduc.
Exact best responses by infoset recursion; LPs (scipy HiGHS) for gadgets and frontiers.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix

# ----------------------------------------------------------------------------------- games

class Matrix:
    """P0 picks a hidden row, P1 picks a column; P0 receives M[row, col]."""
    def __init__(self, M, names=None):
        self.M = np.asarray(M, float); self.n = self.M.shape[0]
        self.names = names or [str(i) for i in range(self.n)]
    def root(self): return ()
    def terminal(self, s): return len(s) == 2
    def utility(self, s): return self.M[s[0], s[1]]
    def chance(self, s): return None
    def player(self, s): return len(s)
    def infoset(self, s): return ('row',) if len(s) == 0 else ('col',)
    def actions(self, s): return [(self.names[a], s + (a,)) for a in range(self.n)]
    def pub(self, s): return 'x' * len(s)                     # P0's row is hidden

RPS_PLUS = [[0, -1, 2], [1, 0, -2], [-2, 2, 0]]               # Brown et al. 2018, Section 2
RPS_STAR = (np.array([[0, -3, 3], [3, 0, -1], [-3, 1, 0]]) + 3) / 6   # Negamix "perturbed" (matrix.hpp)

class Kuhn:
    def __init__(self, n=3): self.n = n
    def root(self): return ('deal',)
    def terminal(self, s):
        return s[0] == 'play' and s[3] in ('cc', 'bc', 'bf', 'cbc', 'cbf')
    def utility(self, s):
        _, c0, c1, h = s
        if h == 'bf': return 1.
        if h == 'cbf': return -1.
        stake = 1. if h == 'cc' else 2.
        return stake if c0 > c1 else -stake
    def chance(self, s):
        if s[0] != 'deal': return None
        p = 1. / (self.n * (self.n - 1))
        return [(p, ('play', a, b, '')) for a in range(self.n) for b in range(self.n) if a != b]
    def player(self, s): return len(s[3]) % 2
    def infoset(self, s): return (self.player(s), s[1 + self.player(s)], s[3])
    def actions(self, s):
        h = s[3]
        acts = ['c', 'b'] if h in ('', 'c') else ['f', 'c']
        return [(a, s[:3] + (h + a,)) for a in acts]
    def pub(self, s): return s[3] if s[0] == 'play' else ''

class Leduc:
    """Standard Leduc: J,J,Q,Q,K,K; ante 1; raises 2 then 4; at most two bets per round."""
    def root(self): return ('deal',)
    def _rounds(self, h): return h.split('/')
    def _done(self, r):
        return r in ('cc', 'bc', 'cbc', 'brc', 'cbrc') or r.endswith('f')
    def terminal(self, s):
        if s[0] != 'play': return False
        r = self._rounds(s[4])
        return r[-1].endswith('f') or (len(r) == 2 and self._done(r[1]))
    def _contrib(self, h):
        c = [1., 1.]
        for k, r in enumerate(self._rounds(h)):
            size = 2. if k == 0 else 4.; p = 0; bets = 0
            for a in r:
                if a == 'b' or a == 'r':
                    bets += 1; c[p] = c[1 - p] + size
                elif a == 'c' and bets > 0: c[p] = c[1 - p]
                p = 1 - p
        return c
    def utility(self, s):
        _, c0, c1, b, h = s; con = self._contrib(h); r = self._rounds(h)[-1]
        if r.endswith('f'):
            folder = (len(r) - 1) % 2
            return -con[0] if folder == 0 else con[1]
        rank = lambda c: (100 if c // 2 == b // 2 else 0) + c // 2
        if rank(c0) == rank(c1): return 0.
        return con[1] if rank(c0) > rank(c1) else -con[0]
    def chance(self, s):
        if s[0] == 'deal':
            return [(1. / 30, ('play', a, b, -1, '')) for a in range(6) for b in range(6) if a != b]
        r = self._rounds(s[4])
        if len(r) == 1 and self._done(r[0]) and s[3] < 0:
            rest = [c for c in range(6) if c not in (s[1], s[2])]
            return [(0.25, (s[0], s[1], s[2], c, s[4] + '/')) for c in rest]
        return None
    def player(self, s): return len(self._rounds(s[4])[-1]) % 2
    def infoset(self, s):
        p = self.player(s); return (p, s[1 + p] // 2, s[3] // 2 if s[3] >= 0 else -1, s[4])
    def actions(self, s):
        r = self._rounds(s[4])[-1]; bets = r.count('b') + r.count('r')
        if r == '' or r == 'c': acts = ['c', 'b']
        elif bets < 2: acts = ['f', 'c', 'r']
        else: acts = ['f', 'c']
        return [(a, s[:4] + (s[4] + a,)) for a in acts]
    def pub(self, s):
        if s[0] != 'play': return ''
        r = self._rounds(s[4])
        return r[0] if len(r) == 1 else f'{r[0]}/[{s[3] // 2}]{r[1]}'

# ----------------------------------------------------------------------------------- engine

class EFG:
    def __init__(self, g):
        self.g = g
        self.iset = [[], []]; self.ikey = [{}, {}]
        self.seq_iset = [[-1], [-1]]; self.seq_act = [[None], [None]]
        self.terms = []                                   # (chance prob, s0, s1, u0, pub)
        self.iset_pub = [[], []]
        self._walk(g.root(), 1., [0, 0])
        n0, n1 = len(self.seq_iset[0]), len(self.seq_iset[1])
        self.n = (n0, n1)
        A = lil_matrix((n0, n1))
        for cp, s0, s1, u, _ in self.terms: A[s0, s1] += cp * u
        self.A = csr_matrix(A); self.AT = csr_matrix(self.A.T)
        self.children = [[[] for _ in range(self.n[p])] for p in range(2)]
        for p in range(2):
            for i, I in enumerate(self.iset[p]): self.children[p][I['parent']].append(i)

    def _walk(self, s, cp, seq):
        g = self.g
        if g.terminal(s):
            self.terms.append((cp, seq[0], seq[1], g.utility(s), g.pub(s))); return
        ch = g.chance(s)
        if ch is not None:
            for p, t in ch: self._walk(t, cp * p, seq)
            return
        p = g.player(s); key = g.infoset(s); acts = g.actions(s)
        if key not in self.ikey[p]:
            idx = len(self.iset[p]); self.ikey[p][key] = idx
            seqs = []
            for a, _ in acts:
                seqs.append(len(self.seq_iset[p])); self.seq_iset[p].append(idx); self.seq_act[p].append(a)
            self.iset[p].append(dict(key=key, parent=seq[p], seqs=seqs, acts=[a for a, _ in acts]))
            self.iset_pub[p].append(g.pub(s))
        I = self.iset[p][self.ikey[p][key]]
        assert I['parent'] == seq[p], 'perfect recall violated'
        for k, (a, t) in enumerate(acts):
            nseq = list(seq); nseq[p] = I['seqs'][k]; self._walk(t, cp, nseq)

    # ---- strategies
    def realization(self, p, beh):
        """beh: dict infoset index -> probability vector (missing = uniform)."""
        r = np.zeros(self.n[p]); r[0] = 1.
        for i, I in enumerate(self.iset[p]):
            b = beh.get(i); k = len(I['seqs'])
            b = np.full(k, 1. / k) if b is None else np.asarray(b, float)
            for s, q in zip(I['seqs'], b): r[s] = r[I['parent']] * q
        return r

    def behaviour(self, p, r):
        beh = {}
        for i, I in enumerate(self.iset[p]):
            tot = r[I['parent']]; k = len(I['seqs'])
            beh[i] = np.full(k, 1. / k) if tot <= 1e-14 else np.maximum(r[I['seqs']], 0) / tot
        return beh

    def payoff_vec(self, p, r_other):
        """p's payoff per own sequence, linear in the other player's realization."""
        return self.A @ r_other if p == 0 else -(self.AT @ r_other)

    def br(self, p, r_other):
        """(best-response value, pure BR realization, per-sequence counterfactual values q)."""
        g = self.payoff_vec(p, r_other); V = np.zeros(len(self.iset[p])); q = g.copy()
        choice = {}
        for i in range(len(self.iset[p]) - 1, -1, -1):
            I = self.iset[p][i]
            for s in I['seqs']: q[s] = g[s] + sum(V[j] for j in self.children[p][s])
            k = int(np.argmax(q[I['seqs']])); V[i] = q[I['seqs'][k]]; choice[i] = k
        val = g[0] + sum(V[j] for j in self.children[p][0])
        beh = {i: np.eye(len(self.iset[p][i]['seqs']))[k] for i, k in choice.items()}
        return val, self.realization(p, beh), q

    def value(self, r0, r1): return float(r0 @ (self.A @ r1))
    def nashconv(self, r0, r1): return self.br(0, r1)[0] + self.br(1, r0)[0]

    def equilibrium(self, p):
        """p's minimax realization: minimizes the opponent's best-response value (LP)."""
        sol = lp_min_opponent_br(self, p, free=set(range(1, self.n[p])), fixed=None)
        return sol['r']

# ----------------------------------------------------------------------------------- LPs

def root_row(G, s, sg, pred, nv):
    """q_{sigma,K}: the opponent's counterfactual value of sequence sg restricted to region K = {pub: pred(pub)}.

    Linear in (r_s, z): payoffs of K's terminals ending on sg, plus z of sg's child infosets inside K."""
    o = 1 - s; row = np.zeros(nv); ns = G.n[s]; sign = -1. if o == 1 else 1.
    for cp, s0, s1, u, pub in G.terms:
        so, ss = (s1, s0) if o == 1 else (s0, s1)
        if so == sg and pred(pub): row[ss] += sign * cp * u
    for j in G.children[o][sg]:
        if pred(G.iset_pub[o][j]): row[ns + j] += 1.
    return row

def lp_min_opponent_br(G, s, free, fixed, objective='br', roots=(), extra=None):
    """Optimize searcher s's realization on sequences `free` (others = `fixed`).

    The opponent o's counterfactual values are dual variables: z_I >= q_sigma = g_sigma + sum child z.
    objective 'br'    : minimize o's full best-response value (absolute, joint).
              'none'  : feasibility (Resolve: an arbitrary feasible point).
              'unsafe': minimize sum_roots x_o_bp * q_root (root ranges frozen at the blueprint).
              'margin': maximize t subject to q_root <= cap - t * norm (Maxmargin).
    roots: list of dicts(row=root_row(...), cap=float|None, norm=float, xbp=float).
    """
    o = 1 - s; ns, no = G.n[s], G.n[o]; nz = len(G.iset[o])
    nv = ns + nz + 1                                          # r_s, z, t
    M = G.A.T.toarray() if o == 1 else G.A.toarray()
    sign = -1. if o == 1 else 1.
    def qrow(sg):
        row = np.zeros(nv); row[:ns] = sign * M[sg]
        for j in G.children[o][sg]: row[ns + j] += 1.
        return row
    rows, rhs = [], []
    for sg in range(1, no):
        row = qrow(sg); row[ns + G.seq_iset[o][sg]] -= 1.; rows.append(row); rhs.append(0.)
    for rt in roots:
        if rt['cap'] is None: continue
        row = rt['row'].copy()
        if objective == 'margin': row[-1] = rt['norm']
        rows.append(row); rhs.append(rt['cap'])
    Aeq, beq = [], []
    e0 = np.zeros(nv); e0[0] = 1.; Aeq.append(e0); beq.append(1.)
    for I in G.iset[s]:
        row = np.zeros(nv); row[I['parent']] = -1.; row[I['seqs']] = 1.; Aeq.append(row); beq.append(0.)
    bounds = [(0, None)] * ns + [(None, None)] * nz + [(None, None) if objective == 'margin' else (0, 0)]
    if fixed is not None:
        for k in range(ns):
            if k not in free: bounds[k] = (fixed[k], fixed[k])
    c = np.zeros(nv)
    if objective == 'br': c = qrow(0)
    elif objective == 'unsafe':
        for rt in roots: c += rt['xbp'] * rt['row']
    elif objective == 'margin': c[-1] = -1.
    if extra is not None: extra(rows, rhs, Aeq, beq, bounds, c, ns, nz, nv)
    res = linprog(c, A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
                  A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=bounds, method='highs')
    assert res.status == 0, res.message
    r = np.maximum(res.x[:ns], 0.)
    return dict(r=r, z=res.x[ns:ns + nz], t=res.x[-1], fun=res.fun, nv=nv)
