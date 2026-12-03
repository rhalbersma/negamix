# SPDX-License-Identifier: BSL-1.0
"""C5 cross accumulation on the native search reference (experimental).

Spec: PR #95 (research/c-series d6465c6), docs/c5-followups.md section 1: the round (1.2), shared-cross (1.3), the
exact mismatch diagnostic Delta (1.4), Theorem 1.1 and Identity 1.3 (1.5); section 4 fixture F1. This module is an
independent implementation on the native engine; it does not import or copy the spec's reference script (that script
is only run, read-only, as a cross-check in the tests: c5_g2_reference.py).

The native search reference:
  * trunk: the native depth-limited alternating PDCFR+ (alpha 2.3, gamma 5, seat 0 first) of `Search(..., 'external')`
    driven through prepare/finish, so the trunk update is the engine's own (S1 boundary contract: conditional typed
    values per boundary type); the trunk average is the engine's realization-weighted PDCFR+ average (weights t^5);
  * continuation solves: exact equilibria of each boundary state's continuation game at the entry ranges, by a
    sequence-form LP built from the engine's terminals (`ContinuationLP`, HiGHS), or any other solver with the same
    interface (e.g. the spec's G2 LP, for the cross-check);
  * boundary values: typed best-response CFVs of each seat against the rival's continuation (`Local.check`, exact).

Modes (section 1.2/1.3 and the table in 1.4):
  own           two solves per round: A_t at (x0^t, x1^t) for seat 0, B_t at (x0^{t+1}, x1^t) for seat 1; each seat
                accumulates its own part of the solve its update used;
  cross         two solves; seat 1 accumulates z^{A_t} with p1^t (weight w_t); seat 0 accumulates at round t the
                y^{B_{t-1}} (y^{A_1} at t = 1) with p0^t (weight w_t): the one-round shift of the pairing rule;
  shared        one solve A_t; seat 1's values are typed BRs against y^{A_t} at x0^{t+1}; own parts accumulated;
  shared-cross  one solve A_t; seat 1's values as in shared; seat 0 accumulates y^{A_{t-1}} (y^{A_1} at t = 1),
                seat 1 accumulates z^{A_t}.
Certificate (Theorem 1.1): W NC <= R0 + R1 + Omega + sum_t w_t Delta_0^t + sum_{t<T} w_{t+1} Delta_1^t + U w_1, with
seat 1's round-t quantities at the weight w_{t+1} of the profile they faced and seat 1's last update dropped.
Identity 1.3 (own, cross): Omega = w_1 v(A_1) - sum_{t<T} w_{t+1} [v(B_t) - v(A_{t+1})].
"""

from dataclasses import dataclass, field
import os
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

GAMMA = 5
MODES = ('own', 'cross', 'shared', 'shared-cross')


def weight(t):
    return float(t)**GAMMA


# --------------------------------------------------------------------------------------------- fixture structure
class Fixture:
    """A native game cut at a horizon: trunk rows, boundary states, continuation rows, entry sequences, terminals."""

    def __init__(self, module, game, horizon):
        self.module, self.game, self.horizon = module, game, horizon
        info = module.game_info(game)
        self.counts = np.asarray(info['counts'])
        self.seats = np.asarray(info['seats'])
        self.parents = np.asarray(info['parents'])
        self.groups = np.asarray(info['groups'])
        self.paths = [tuple(p) for p in info['paths']]
        self.width = int(info['width'])
        self.n = len(self.counts)
        probe = module.Search(game, 'procedural', horizon, 'external')
        pinfo = probe.info()
        self.trunk = np.asarray(pinfo['active'], bool)
        self.boundary = pinfo['boundary']
        self.local = module.Local(game, horizon)
        self.rows = [np.asarray(r['rows']) for r in self.local.rows()]
        self.obs = [int(b['observation']) for b in self.boundary]
        assert self.obs == [int(r['observation']) for r in self.local.rows()]
        self.index = {p: o for o, p in enumerate(self.paths)}
        self.row_of = {(int(o), int(c)): i for i, (o, c) in enumerate(self.groups)}
        term = module.terminals(game)
        self.t_chance, self.t_payoff, self.t_seq = (np.asarray(term['chance']), np.asarray(term['payoff']),
                                                    np.asarray(term['seq']))
        self.U = float(np.abs(self.t_payoff).max())
        self.entries = [self.entry_sequences(k) for k in range(len(self.boundary))]
        self.lp = [ContinuationLP(self, k) for k in range(len(self.boundary))]
        # terminals reached inside the trunk (no continuation row on their sequences): their value enters the trunk
        # game's value v alongside the boundary values (Identity 1.3 with trunk terminals)
        rows_below = set(int(r) for rows in self.rows for r in rows)
        self.trunk_terminals = []
        for h in range(len(self.t_chance)):
            chains = []
            for s in (0, 1):
                row, a = int(self.t_seq[h, s, 0]), int(self.t_seq[h, s, 1])
                chain = []
                while row >= 0:
                    chain.append((row, a))
                    row, a = int(self.parents[row, 0]), int(self.parents[row, 1])
                chains.append(chain)
            if not any(r in rows_below for chain in chains for r, _ in chain):
                self.trunk_terminals.append((self.t_chance[h]*self.t_payoff[h], chains[0] + chains[1]))

    def trunk_terminal_value(self, current):
        """Seat-0 value of the terminals inside the trunk under the trunk profile `current`."""
        return sum(cu*np.prod([current[r, a] for r, a in chain]) for cu, chain in self.trunk_terminals)

    def entry_sequences(self, k):
        """Per seat and boundary type: the seat's last own trunk sequence (row, action) on the public path, or None.
        Private channels are constant along a path in the fixtures used (G2, Kuhn, Leduc)."""
        b = self.boundary[k]
        path = self.paths[self.obs[k]]
        out = []
        for s in (0, 1):
            seqs = []
            for ch in b[f'channels{s}']:
                last = None
                for cut in range(len(path)):
                    a = self.index.get(path[:cut])
                    if a is None:
                        continue
                    row = self.row_of.get((a, int(ch)))
                    if row is not None and self.seats[row] == s:
                        last = (row, path[cut])
                out_seq = last
                seqs.append(out_seq)
            out.append(seqs)
        return out

    def raw_mass(self, k, x0, x1):
        """Counterfactual masses M_s(t) = sum_h c(h) x_{1-s}(t_{1-s}(h)) at raw ranges."""
        b = self.boundary[k]
        c, t0, t1 = np.asarray(b['chance']), np.asarray(b['type0']), np.asarray(b['type1'])
        return (np.bincount(t0, c*x1[t1], minlength=len(x0)), np.bincount(t1, c*x0[t0], minlength=len(x1)))

    def typed(self, k, x0, x1, policy):
        """Typed best-response CFVs (counterfactual, raw ranges) of both seats against the policy's rival parts, and
        the conditional values the engine's boundary contract takes."""
        chk = self.local.check(self.obs[k], np.ascontiguousarray(x0), np.ascontiguousarray(x1),
                               np.ascontiguousarray(policy))
        m0, m1 = self.raw_mass(k, x0, x1)
        v0, v1 = np.asarray(chk['values0']), np.asarray(chk['values1'])
        return (v0*m0, v1*m1), (v0, v1)

    def max_sum(self, seat, leaf):
        """max over seat's deterministic trunk plans of sum of leaf[(row, action)] over the plan's sequences (leaf
        includes values attached at boundary entry sequences and per-sequence trunk terms)."""
        rows = [i for i in np.flatnonzero(self.trunk) if self.seats[i] == seat]
        children = {}
        for i in rows:
            p = tuple(self.parents[i])
            if p[0] >= 0 and self.trunk[p[0]]:
                children.setdefault(p, []).append(i)
        memo = {}

        def value(i):
            if i not in memo:
                memo[i] = max(leaf.get((i, a), 0.) + sum(value(c) for c in children.get((i, a), ()))
                              for a in range(self.counts[i]))
            return memo[i]
        roots = [i for i in rows if not (self.parents[i][0] >= 0 and self.trunk[self.parents[i][0]])]
        return sum(value(i) for i in roots)


# --------------------------------------------------------------------------------------------- exact LP
class ContinuationLP:
    """Exact equilibrium of one boundary state's continuation at entry ranges: the sequence-form LP of each seat
    (HiGHS), built from the engine's terminals below the state. Returns a local behavioural policy (both seats)."""

    def __init__(self, fx, k, method='highs', options=None):
        self.method = method     # HiGHS algorithm and options: the selected equilibrium can differ (all are exact)
        self.options = options or {}
        rows = fx.rows[k]
        self.fx, self.k, self.rows = fx, k, rows
        local = {int(r): j for j, r in enumerate(rows)}
        self.local = local
        inside = np.isin(fx.t_seq[:, :, 0], rows).any(1)
        self.H = np.flatnonzero(inside)
        b = fx.boundary[k]
        ch2t = [{int(c): t for t, c in enumerate(b[f'channels{s}'])} for s in (0, 1)]
        self.seq_index = []      # per seat: {(local row, action): column}, column 0 = empty sequence
        for s in (0, 1):
            idx = {None: 0}
            for j, r in enumerate(rows):
                if fx.seats[r] == s:
                    for a in range(fx.counts[r]):
                        idx[(j, a)] = len(idx)
            self.seq_index.append(idx)
        self.last = np.zeros((len(self.H), 2), int)
        self.types = np.zeros((len(self.H), 2), int)
        for n, h in enumerate(self.H):
            for s in (0, 1):
                row, a = int(fx.t_seq[h, s, 0]), int(fx.t_seq[h, s, 1])
                self.last[n, s] = self.seq_index[s][(local[row], a)] if row in local else 0
                ch = fx.groups[row, 1] if row >= 0 else None
                self.types[n, s] = ch2t[s][int(ch)]
        self.constraints = []
        for s in (0, 1):     # E r = e: empty sequence = 1; per seat-s row: sum_a r(j, a) - r(parent) = 0
            idx = self.seq_index[s]
            data, ii, jj = [1.], [0], [0]
            row_count = 1
            for j, r in enumerate(rows):
                if fx.seats[r] != s:
                    continue
                for a in range(fx.counts[r]):
                    data.append(1.), ii.append(row_count), jj.append(idx[(j, a)])
                p = int(fx.parents[r][0])
                parent = idx[(local[p], int(fx.parents[r][1]))] if p in local else 0
                data.append(-1.), ii.append(row_count), jj.append(parent)
                row_count += 1
            self.constraints.append(coo_matrix((data, (ii, jj)), shape=(row_count, len(idx))).tocsr())

    def payoff_matrix(self, x0, x1):
        fx = self.fx
        w = fx.t_chance[self.H]*x0[self.types[:, 0]]*x1[self.types[:, 1]]*fx.t_payoff[self.H]
        n0, n1 = len(self.seq_index[0]), len(self.seq_index[1])
        return coo_matrix((w, (self.last[:, 0], self.last[:, 1])), shape=(n0, n1)).tocsr()

    def solve(self, x0, x1):
        A = self.payoff_matrix(np.asarray(x0, float), np.asarray(x1, float))
        E, F = self.constraints
        opts = {'dual_feasibility_tolerance': 1e-10, 'primal_feasibility_tolerance': 1e-10, **self.options}
        # seat 0: max f^T v  s.t. E r0 = e, F^T v - A^T r0 <= 0, r0 >= 0, v free
        n0, m1 = E.shape[1], F.shape[0]
        from scipy.sparse import hstack
        c = np.r_[np.zeros(n0), -np.eye(1, m1, 0).ravel()]
        res0 = linprog(c, A_ub=hstack([-A.T, F.T]).tocsr(), b_ub=np.zeros(A.shape[1]),
                       A_eq=hstack([E, coo_matrix((E.shape[0], m1))]).tocsr(), b_eq=np.eye(1, E.shape[0], 0).ravel(),
                       bounds=[(0, None)]*n0 + [(None, None)]*m1, method=self.method, options=opts)
        # seat 1: min e^T u  s.t. F r1 = f, A r1 - E^T u <= 0, r1 >= 0, u free
        n1, m0 = F.shape[1], E.shape[0]
        c = np.r_[np.zeros(n1), np.eye(1, m0, 0).ravel()]
        res1 = linprog(c, A_ub=hstack([A, -E.T]).tocsr(), b_ub=np.zeros(A.shape[0]),
                       A_eq=hstack([F, coo_matrix((F.shape[0], m0))]).tocsr(), b_eq=np.eye(1, F.shape[0], 0).ravel(),
                       bounds=[(0, None)]*n1 + [(None, None)]*m0, method=self.method, options=opts)
        if not (res0.success and res1.success):
            raise RuntimeError('continuation LP failed')
        return self.behavioural(np.maximum(res0.x[:n0], 0.), np.maximum(res1.x[:n1], 0.))

    def behavioural(self, r0, r1):
        fx = self.fx
        p = np.zeros((len(self.rows), fx.width))
        r = (r0, r1)
        for j, row in enumerate(self.rows):
            s = fx.seats[row]
            idx = self.seq_index[s]
            v = np.array([r[s][idx[(j, a)]] for a in range(fx.counts[row])])
            p[j, :fx.counts[row]] = v/v.sum() if v.sum() > 0 else 1./fx.counts[row]
        return p


# --------------------------------------------------------------------------------------------- the reference run
def seat_part(fx, k, policy, seat):
    """Rows of `policy` (local) that belong to seat."""
    return fx.seats[fx.rows[k]] == seat


def combine(fx, k, y_source, z_source):
    """A continuation with seat 0's rows from y_source and seat 1's rows from z_source."""
    out = np.array(z_source, copy=True)
    m = seat_part(fx, k, out, 0)
    out[m] = y_source[m]
    return out


def realization(fx, k, policy, seat, x):
    """Realization-weighted numerator increment of seat's continuation rows: entry range of the row's type times own
    reach inside the continuation times the policy."""
    rows = fx.rows[k]
    local = {int(r): j for j, r in enumerate(rows)}
    b = fx.boundary[k]
    ch2t = {int(c): t for t, c in enumerate(b[f'channels{seat}'])}
    reach = np.zeros(len(rows))
    out = np.zeros_like(policy)
    for j, r in enumerate(rows):          # rows are in depth-first first-visit order: parents first
        if fx.seats[r] != seat:
            continue
        p = int(fx.parents[r][0])
        own = reach[local[p]]*policy[local[p], int(fx.parents[r][1])] if p in local else x[ch2t[int(fx.groups[r, 1])]]
        reach[j] = own
        out[j] = own*policy[j]
    return out


@dataclass
class Result:
    mode: str
    T: int
    nc: float = 0.
    certificate: float = 0.
    mismatch: float = 0.          # (sum_t w_t Delta_0^t + sum_{t<T} w_{t+1} Delta_1^t) / W
    omega: float = 0.             # Omega / W
    regret: float = 0.            # (R0 + R1) / W
    identity_error: float = None  # |Omega - identity| / W (own, cross)
    solves: int = 0
    seconds: float = 0.
    W: float = 0.
    trunk: list = field(default_factory=list)       # per round: trunk current policy after both updates (bytes)
    delta_rounds: list = field(default_factory=list)


def run(fx, T, mode, solver=None, record_trunk=False, observer=None):
    """One run of T rounds in `mode`; solver(k, x0, x1) -> local policy (both seats); default: the exact LP.
    observer(seat, round, leaves, used, accumulated, ranges), if given, sees every mismatch diagnostic: the per-state
    leaf contributions [B(accumulated) - v(used)]_+ at entry sequences and the two continuations compared."""
    if mode not in MODES:
        raise ValueError(mode)
    solve = solver or (lambda k, x0, x1: fx.lp[k].solve(x0, x1))
    t0 = time.perf_counter()
    search = fx.module.Search(fx.game, 'materialized', fx.horizon, 'external')
    nb = len(fx.boundary)
    trunk_rows = [np.flatnonzero(fx.trunk & (fx.seats == s)) for s in (0, 1)]
    L = [{}, {}]                                    # weighted cumulative trunk regrets per sequence
    numer = [[np.zeros((len(fx.rows[k]), fx.width)) for k in range(nb)] for _ in (0, 1)]
    omega = mismatch = 0.
    solves = 0
    vA, vB = [], []
    prev_A = prev_B = None
    pending = None                                  # seat 1's round-(t-1) values and the continuation it was given
    res = Result(mode, T)
    for t in range(1, T + 1):
        w, wn = weight(t), weight(t + 1)
        search.begin_round()
        current_t = search.state()['current']
        req0 = search.prepare(0)
        x0 = [np.asarray(r['range0']) for r in req0]
        x1 = [np.asarray(r['range1']) for r in req0]
        A = [solve(k, x0[k], x1[k]) for k in range(nb)]
        solves += nb
        cf_A = [fx.typed(k, x0[k], x1[k], A[k]) for k in range(nb)]
        vA.append(sum(float(x0[k] @ cf_A[k][0][0]) for k in range(nb)) + fx.trunk_terminal_value(current_t))
        # seat-0 continuation accumulated with p0^t (weight w_t)
        if mode in ('own', 'shared'):
            y_acc = A
        elif mode == 'cross':
            y_acc = prev_B if prev_B is not None else A
        else:
            y_acc = prev_A if prev_A is not None else A
        for k in range(nb):
            numer[0][k] += w*realization(fx, k, y_acc[k], 0, x0[k])
        # seat-1 diagnostic of round t-1: it faced (p0^t, y_acc^t); its values were B_1 against the y it was given
        if pending is not None:
            v1_used, y_used = pending
            leaf, leaves = {}, []
            for k in range(nb):
                cf, _ = fx.typed(k, x0[k], x1[k], combine(fx, k, y_acc[k], A[k]))
                leaves.append({})
                for t1, seq in enumerate(fx.entries[k][1]):
                    if seq is not None:
                        v = max(0., cf[1][t1] - v1_used[k][t1])
                        leaf[seq] = leaf.get(seq, 0.) + v
                        leaves[k][seq] = v
            d1 = fx.max_sum(1, leaf)
            if observer is not None:
                observer(1, t - 1, leaves, y_used, y_acc, x0)
            mismatch += w*d1
            res.delta_rounds.append(('1', t - 1, d1))
        # seat 0 update against z^{A_t}
        root0 = search.finish(0, [(cf_A[k][1][0], cf_A[k][1][1]) for k in range(nb)])
        st = search.state()
        g0 = st['innovation']
        for i in trunk_rows[0]:
            for a in range(fx.counts[i]):
                L[0][(i, a)] = L[0].get((i, a), 0.) + w*g0[i, a]
        omega += w*on_policy(fx, 0, cf_A, x0, x1, st_before=None, root=root0)
        # seat 1 update: values against y^{B_t} (own, cross) or y^{A_t} re-evaluated (shared modes) at x0^{t+1}
        req1 = search.prepare(1)
        current_half = search.state()['current']
        x0n = [np.asarray(r['range0']) for r in req1]
        if mode in ('own', 'cross'):
            B = [solve(k, x0n[k], x1[k]) for k in range(nb)]
            solves += nb
            cf_B = [fx.typed(k, x0n[k], x1[k], B[k]) for k in range(nb)]
            vB.append(sum(float(x0n[k] @ cf_B[k][0][0]) for k in range(nb)) + fx.trunk_terminal_value(current_half))
            y_given = B
        else:
            B = None
            cf_B = [fx.typed(k, x0n[k], x1[k], A[k]) for k in range(nb)]
            y_given = A
        root1 = search.finish(1, [(cf_B[k][1][0], cf_B[k][1][1]) for k in range(nb)])
        st = search.state()
        if t < T:
            g1 = st['innovation']
            for i in trunk_rows[1]:
                for a in range(fx.counts[i]):
                    L[1][(i, a)] = L[1].get((i, a), 0.) + wn*g1[i, a]
            omega += wn*on_policy(fx, 1, cf_B, x0n, x1, st_before=None, root=root1)
        # seat-1 continuation accumulated with p1^t (weight w_t)
        z_acc = B if mode == 'own' else A
        for k in range(nb):
            numer[1][k] += w*realization(fx, k, z_acc[k], 1, x1[k])
        # seat-0 diagnostic of round t: it faced (p1^t, z_acc^t); its values were B_0 against z^{A_t}
        leaf, leaves = {}, []
        for k in range(nb):
            cf, _ = fx.typed(k, x0[k], x1[k], combine(fx, k, A[k], z_acc[k]))
            leaves.append({})
            for t0_, seq in enumerate(fx.entries[k][0]):
                if seq is not None:
                    v = max(0., cf[0][t0_] - cf_A[k][0][0][t0_])
                    leaf[seq] = leaf.get(seq, 0.) + v
                    leaves[k][seq] = v
        d0 = fx.max_sum(0, leaf)
        if observer is not None:
            observer(0, t, leaves, A, z_acc, x1)
        mismatch += w*d0
        res.delta_rounds.append(('0', t, d0))
        pending = ([cf_B[k][0][1] for k in range(nb)], y_given) if t < T else None
        prev_A, prev_B = A, B
        if record_trunk:
            res.trunk.append(st['current'][fx.trunk].tobytes())
    W = sum(weight(s) for s in range(1, T + 1))
    regret = fx.max_sum(0, L[0]) + fx.max_sum(1, L[1])
    profile = deployed(fx, search, numer)
    br = fx.module.best_responses(fx.game, profile)
    res.nc = float(br[0] + br[1])
    res.W = W
    res.regret = regret/W
    res.omega = omega/W
    res.mismatch = mismatch/W
    res.certificate = (regret + omega + mismatch + fx.U*weight(1))/W
    if mode in ('own', 'cross'):
        ident = vA[0]*weight(1) - sum(weight(s + 1)*(vB[s - 1] - vA[s]) for s in range(1, T))
        res.identity_error = abs(ident - omega)/W
    res.solves = solves
    res.seconds = time.perf_counter() - t0
    res.profile = profile
    return res


def on_policy(fx, seat, cf, x0, x1, st_before, root):
    """<p_seat, Q_seat>: the seat's on-policy trunk value with the values used, in its own perspective: the root value
    the engine's seat backup returns (seat-0 units for both seats), signed for seat 1."""
    return root if seat == 0 else -root


def deployed(fx, search, numer):
    """Trunk: the engine's PDCFR+ average; continuation rows: the accumulated numerators, normalized per row."""
    st = search.state()
    profile = np.zeros((fx.n, fx.width))
    for i in range(fx.n):
        c = fx.counts[i]
        a = st['average'][i, :c] if fx.trunk[i] else None
        profile[i, :c] = a/a.sum() if a is not None and a.sum() > 0 else 1./c
    for k in range(len(fx.boundary)):
        for j, r in enumerate(fx.rows[k]):
            v = numer[fx.seats[r]][k][j, :fx.counts[r]]
            profile[r, :fx.counts[r]] = v/v.sum() if v.sum() > 0 else 1./fx.counts[r]
    return profile


def load_g2():
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, 'cpp-ext', 'build'))
    import negamix_search_ext
    return Fixture(negamix_search_ext, 'g2', 'd2')


def lp_solver(fx, method='highs', options=None):
    """The native sequence-form LP with another HiGHS algorithm or options: exact (vertex) equilibria, possibly a
    different selection. On F1, 'highs-ds' and 'highs-ipm' (with crossover) select as the default; presolve off with
    Dantzig pricing ('dantzig' in c5_selection) selects differently."""
    lps = [ContinuationLP(fx, k, method, options) for k in range(len(fx.boundary))]
    return lambda k, x0, x1: lps[k].solve(x0, x1)


def g2_solver(fx, reference):
    """Adapter: the spec's G2 LP (reference.solve(b, x0, x1) -> y[X, c1], z[Y, c1, c2]) as a local policy of the
    native boundary state (b = its public path (a1, a2); seat-0 row of type X at the state; seat-1 rows after c1)."""
    def solve(k, x0, x1):
        b = tuple(fx.paths[fx.obs[k]])
        y, z = reference.solve(b, np.asarray(x0), np.asarray(x1))
        p = np.zeros((len(fx.rows[k]), fx.width))
        for j, r in enumerate(fx.rows[k]):
            o, ch = int(fx.groups[r, 0]), int(fx.groups[r, 1])
            if fx.seats[r] == 0:
                p[j, :2] = y[ch]
            else:
                p[j, :2] = z[ch, fx.paths[o][-1]]
        return p
    return solve
