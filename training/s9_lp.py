# SPDX-License-Identifier: BSL-1.0
"""S9a: independent LP oracles over `s9_sequence.SequenceForm` (scipy HiGHS).

Every program optimizes the searcher s's realization plan r (sequence form: r[0] = 1, sum of an information set's
sequences = its parent sequence, r >= 0) against the opponent o's best response, which enters through its LP dual:
one value variable z_k per opponent information set k with

    z_k >= g_sigma(r) + sum_{j child infoset of sigma} z_j      for every sigma in k,   g_o(r) = M_o r,

M_o = A (o = 0) or -A^T (o = 1). BR_o(r) = min over feasible z of g_empty(r) + sum_{root j} z_j, so minimizing it
jointly with r is an LP. Formulations (docs/s9-reference.md section 2):

  minimax(p)                         min_r BR_o(r) over the whole plan
  min_br(free, fixed)                the joint / absolute objective: r free on `free`, equal to `fixed` elsewhere
  resolve(region, mode)              caps q^K_sigma(r) <= cap_sigma at the region's opponent root sequences,
                                     cap = exact incumbent CBV restricted to K; mode 'feasible' (zero objective,
                                     an arbitrary feasible point), 'best' (min BR_o inside the Resolve set),
                                     'maxmargin' (max t, q <= cap - t * norm), 'unsafe' (no caps; minimize the
                                     opponent's root values weighted by its blueprint root realization)
  gifts(...)                         Reach-Maxmargin lower-bound gifts (terminal alternatives; split or unsplit)
  Frontier                           the restricted multi-valued frontier: prefix free, own continuation fixed or a
                                     portfolio mixture, rival choosing among plan sets per frontier type (or exact)
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

LP_TOL = 1e-9          # HiGHS primal/dual feasibility scale; LP agreement tolerance


class Program:
    """A tiny LP builder: named variable blocks, dense rows (programs here have at most a few hundred columns)."""

    def __init__(self):
        self.blocks, self.nv, self.lb, self.ub = {}, 0, [], []
        self.A_ub, self.b_ub, self.A_eq, self.b_eq = [], [], [], []

    def var(self, name, n, lo=0., hi=None):
        self.blocks[name] = slice(self.nv, self.nv + n)
        self.nv += n
        self.lb += [lo] * n
        self.ub += [hi] * n
        return self.blocks[name]

    def row(self):
        return np.zeros(self.nv)

    def le(self, row, rhs=0.):
        self.A_ub.append(row)
        self.b_ub.append(rhs)

    def eq(self, row, rhs=0.):
        self.A_eq.append(row)
        self.b_eq.append(rhs)

    def fix(self, index, value):
        self.lb[index] = self.ub[index] = float(value)

    def solve(self, c):
        A_ub = np.array([np.pad(r, (0, self.nv - len(r))) for r in self.A_ub]) if self.A_ub else None
        A_eq = np.array([np.pad(r, (0, self.nv - len(r))) for r in self.A_eq]) if self.A_eq else None
        c = np.pad(c, (0, self.nv - len(c)))
        res = linprog(c, A_ub=A_ub, b_ub=np.array(self.b_ub) if self.A_ub else None, A_eq=A_eq,
                      b_eq=np.array(self.b_eq) if self.A_eq else None,
                      bounds=list(zip(self.lb, self.ub)), method='highs')
        if res.status != 0:
            raise RuntimeError(f'LP failed: {res.message}')
        return res


# ------------------------------------------------------------------------------------------------- building blocks
def searcher_plan(prog, sf, s, free=None, fixed=None, tied=None):
    """Variables r (searcher s's realization) with the treeplex equalities. Sequences outside `free` (when given)
    are fixed to `fixed`. `tied`: {local infoset: behaviour vector} imposes r[sigma] = b * r[parent] there."""
    R = prog.var('r', sf.n[s])
    row = prog.row(); row[R.start] = 1.; prog.eq(row, 1.)
    for k, seqs in enumerate(sf.iset_seqs[s]):
        if tied is not None and k in tied:
            for sq, b in zip(seqs, tied[k]):
                row = prog.row(); row[R.start + sq] = 1.; row[R.start + sf.parent_seq[s][k]] -= b; prog.eq(row)
        else:
            row = prog.row(); row[R.start + sf.parent_seq[s][k]] = -1.
            for sq in seqs:
                row[R.start + sq] = 1.
            prog.eq(row)
    if free is not None:
        for sq in range(sf.n[s]):
            if sq not in free:
                prog.fix(R.start + sq, fixed[sq])
    return R


def opponent_dual(prog, sf, s, R, scope=None, leaves=None, name='z'):
    """Dual values of the opponent's best response over infosets `scope` (default all). `leaves` maps an opponent
    sequence to a list of extra variable indices added to its value (frontier leaves). Returns (Z, zindex, top)
    where top(row) adds the BR value's linear form to `row`."""
    o = 1 - s
    M = sf.payoff_map(o)
    scope = list(range(len(sf.isets[o]))) if scope is None else list(scope)
    Z = prog.var(name, len(scope), lo=None)
    zi = {k: Z.start + n for n, k in enumerate(scope)}
    leaves = leaves or {}

    def value_row(sq, row):
        row[R] += M[sq]
        for j in sf.child_isets[o][sq]:
            if j in zi:
                row[zi[j]] += 1.
        for v in leaves.get(sq, ()):
            row[v] += 1.
        return row

    for k in scope:
        for sq in sf.iset_seqs[o][k]:
            row = value_row(sq, prog.row())
            row[zi[k]] -= 1.
            prog.le(row)

    def top(row):
        return value_row(0, row)
    return Z, zi, top


@dataclass
class Solution:
    r: np.ndarray
    fun: float
    t: float = 0.
    extra: dict = field(default_factory=dict)


def _clean(x):
    return np.maximum(x, 0.)


# ------------------------------------------------------------------------------------------------- programs
def minimax(sf, p):
    """Player p's minimax realization: min_r BR_o(r). Returns Solution(r, BR_o value)."""
    return min_br(sf, p)


def min_br(sf, s, free=None, fixed=None, tied=None):
    """min over r (free sequences; others fixed) of the opponent's full best-response value (joint objective)."""
    prog = Program()
    R = searcher_plan(prog, sf, s, free, fixed, tied)
    Z, _, top = opponent_dual(prog, sf, s, R)
    res = prog.solve(top(prog.row()))
    return Solution(_clean(res.x[R]), float(res.fun))


def _dense(prog):
    A_ub = np.array([np.pad(r, (0, prog.nv - len(r))) for r in prog.A_ub])
    A_eq = np.array([np.pad(r, (0, prog.nv - len(r))) for r in prog.A_eq])
    return A_ub, np.array(prog.b_ub, float), A_eq, np.array(prog.b_eq, float)


def maximin_lp(sf, p, v=None):
    """The minimax LP of player p on (r, z) as dense arrays (A_ub, b_ub, A_eq, b_eq, R, Z, top); with `v`, the
    optimal-face cut top(r, z) <= v is the LAST inequality row."""
    prog = Program()
    R = searcher_plan(prog, sf, p)
    Z, _, top = opponent_dual(prog, sf, p, R)
    t = top(prog.row())
    if v is not None:
        prog.le(t, v)
    A_ub, b_ub, A_eq, b_eq = _dense(prog)
    return A_ub, b_ub, A_eq, b_eq, R, Z, t


def lp_vertex_rank(sf, p, r, v=None, tol=1e-9):
    """Is (r, z = V(r)) a basic solution of p's minimax LP (or, with v, of its optimal face)? Active constraints at
    the point (equalities, r_i = 0, tight inequalities within tol); returns dict(rank, nvars, active, basic)."""
    A_ub, b_ub, A_eq, b_eq, R, Z, _ = maximin_lp(sf, p, v)
    w = np.r_[r, sf.best_response(1 - p, r).V]
    tight = A_ub[np.abs(A_ub @ w - b_ub) <= tol]
    bounds = np.eye(len(w))[R][r <= tol]
    act = np.vstack([A_eq, tight, bounds])
    rank = int(np.linalg.matrix_rank(act, tol=1e-9))
    return dict(rank=rank, nvars=len(w), active=len(act), basic=rank == len(w),
                max_violation=float(max((A_ub @ w - b_ub).max(), np.abs(A_eq @ w - b_eq).max(), -r.min())))


def maximin_face(sf, p, r, v, slack=1e-12, tol=1e-7, seed=0):
    """Dimension of the minimal face of Q_p = {r : treeplex, BR_o(r) <= v} that contains r (0: r is an extreme
    point of the maximin set). Probes the symmetric set S = {d : r + d, r - d in Q_p} with random objectives in the
    orthogonal complement of the directions found; returns (dim, directions)."""
    A_ub, b_ub, A_eq, b_eq, R, Z, _ = maximin_lp(sf, p, v + slack)
    n, nz = sf.n[p], Z.stop - Z.start
    Ar, Az = A_ub[:, R], A_ub[:, Z]
    rhs = b_ub - Ar @ r
    zero = np.zeros_like(Az)
    G = np.vstack([np.hstack([Ar, Az, zero]), np.hstack([-Ar, zero, Az])])
    h = np.r_[rhs, rhs]
    E = np.hstack([A_eq[:, R], np.zeros((len(A_eq), 2 * nz))])
    bounds = [(-min(1., max(x, 0.)), min(1., max(x, 0.))) for x in r] + [(None, None)] * (2 * nz)
    rng = np.random.default_rng(seed)
    basis = []
    for _ in range(n + 1):
        c = rng.standard_normal(n)
        for b in basis:
            c -= (c @ b) * b
        res = linprog(-np.r_[c, np.zeros(2 * nz)], A_ub=G, b_ub=h, A_eq=E, b_eq=np.zeros(len(E)), bounds=bounds,
                      method='highs')
        if res.status != 0:
            raise RuntimeError(res.message)
        d = res.x[:n]
        if -res.fun <= tol:
            break
        for b in basis:
            d = d - (d @ b) * b
        basis.append(d / np.linalg.norm(d))
    return len(basis), basis


def maximin_vertices(sf, p, v, n_random=200, slack=1e-12, seed=0, digits=9):
    """Distinct basic optimal points of min c.r over Q_p for +-coordinate and random objectives c (a sample of the
    extreme points of the maximin set, complete only when the face is small)."""
    A_ub, b_ub, A_eq, b_eq, R, Z, _ = maximin_lp(sf, p, v + slack)
    n, nv = sf.n[p], A_ub.shape[1]
    bounds = [(0., None)] * n + [(None, None)] * (nv - n)
    rng = np.random.default_rng(seed)
    objs = [s * np.eye(n)[k] for k in range(1, n) for s in (1., -1.)] + \
        [rng.standard_normal(n) for _ in range(n_random)]
    out = {}
    for c in objs:
        res = linprog(np.r_[c, np.zeros(nv - n)], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                      method='highs')
        if res.status != 0:
            raise RuntimeError(res.message)
        x = _clean(res.x[R])
        out.setdefault(tuple(np.round(x, digits)), x)
    return list(out.values())


@dataclass
class Root:
    sigma: int            # opponent root sequence
    row: np.ndarray       # linear form of q^K_sigma over (r_s, z) (SequenceForm.region_q_row)
    cap: float            # exact incumbent value q^K_sigma(r_inc) (+ gift)
    norm: float           # pi_{-o}(sigma) at the region entry (Maxmargin normalization)
    weight: float = 0.    # the opponent's blueprint realization of sigma (Unsafe objective)


def region_roots(sf, s, mask, r_inc, x_o=None, gifts=None):
    """Resolve roots of region K for searcher s: caps from the incumbent's exact restricted CBVs."""
    o = 1 - s
    V = sf.best_response(o, r_inc).V
    roots = []
    for sigma in sf.root_sequences(mask, o):
        row = sf.region_q_row(mask, o, sigma)
        cap = float(row @ np.r_[r_inc, V]) + (0. if gifts is None else gifts.get(sigma, 0.))
        roots.append(Root(sigma, row, cap, sf.entry_reach(mask, o, sigma, r_inc),
                          0. if x_o is None else float(x_o[sigma])))
    return roots


def resolve(sf, s, mask, r_inc, mode='feasible', x_o=None, gifts=None, roots=None):
    """Re-solve region K (a mask, or a list of masks solved simultaneously) for searcher s, other sequences at
    the incumbent r_inc.

    mode: 'feasible' (Resolve; zero objective), 'best' (min BR_o inside the Resolve set), 'maxmargin',
          'unsafe' (no caps, min sum_sigma x_o[sigma] q^K_sigma)."""
    o = 1 - s
    masks = mask if isinstance(mask, list) else [mask]
    if roots is None:
        roots = [rt for m in masks for rt in region_roots(sf, s, m, r_inc, x_o, gifts)]
    free = set().union(*[set(sf.region_sequences(m, s)) for m in masks])
    prog = Program()
    R = searcher_plan(prog, sf, s, free, r_inc)
    Z, zi, top = opponent_dual(prog, sf, s, R)
    T = prog.var('t', 1, lo=None) if mode == 'maxmargin' else None

    def lift(row):        # region rows are over (r_s, z_all) with z in local-infoset order
        out = prog.row()
        out[R] = row[:sf.n[s]]
        for k in range(len(sf.isets[o])):
            out[zi[k]] += row[sf.n[s] + k]
        return out

    if mode != 'unsafe':
        for rt in roots:
            row = lift(rt.row)
            if mode == 'maxmargin':
                row[T.start] = rt.norm
            prog.le(row, rt.cap)
    c = prog.row()
    if mode == 'best':
        c = top(c)
    elif mode == 'maxmargin':
        c[T.start] = -1.
    elif mode == 'unsafe':
        for rt in roots:
            c += rt.weight * lift(rt.row)
    elif mode != 'feasible':
        raise ValueError(mode)
    res = prog.solve(c)
    return Solution(_clean(res.x[R]), float(res.fun), float(res.x[T.start]) if T is not None else 0.,
                    dict(roots=roots))


def resolve_regions(sf, s, masks, r_inc, mode, x_o=None, gifts=None):
    """Independent per-region solves against the incumbent, combined (regions have disjoint free sequences).
    mode 'joint' solves all regions at once with min_br; 'best_joint' minimizes BR_o over the product of the
    regions' Resolve sets at once (the best point inside Resolve, regions coordinated)."""
    if mode == 'best_joint':
        return resolve(sf, s, list(masks), r_inc, 'best', x_o), {}
    if mode == 'joint':
        free = set().union(*[set(sf.region_sequences(m, s)) for m in masks])
        return min_br(sf, s, free, r_inc), {}
    r = np.array(r_inc, float, copy=True)
    info = {}
    for n, m in enumerate(masks):
        sol = resolve(sf, s, m, r_inc, mode, x_o, None if gifts is None else gifts[n])
        for sq in sf.region_sequences(m, s):
            r[sq] = sol.r[sq]
        info[n] = sol
    return Solution(r, float('nan')), info


def gifts(sf, s, mask, masks, r_inc, split=True):
    """Reach-Maxmargin lower-bound gifts for region `mask` (Brown & Sandholm 2017, section 5), unnormalized.

    For each opponent root sequence sigma of K and each opponent ancestor (I', a') on sigma's path (including
    sigma's own infoset), gift(I', a') = max(0, max_{a in A_z(I')} CBV(I', a) - CBV(I', a')) where A_z(I') are the
    actions whose subtrees contain no history of any region being re-solved (`masks`): their values cannot change.
    Split: the gift is shared among the re-solved regions below (I', a') in proportion to their chance x searcher
    entry mass (each receives its share); unsplit: each region receives the whole gift."""
    o = 1 - s
    q = sf.best_response(o, r_inc).q
    nh = len(sf.path)
    anyreg = np.zeros(nh, bool)
    for m in masks:
        anyreg |= m
    # subtree contains a re-solved history (for opponent sequences): seq -> bool
    touched = np.zeros(sf.n[o], bool)
    for h in range(nh):
        if anyreg[h]:
            # every opponent sequence on the path of h leads into a re-solved region
            g = h
            while g >= 0:
                touched[sf.h_seq[o, g]] = True
                g = sf.h_parent[g]

    def mass(m, sq):
        """Entry mass of region m below opponent sequence sq (sq on the path of the entry history)."""
        tot = 0.
        for h in sf.entry_histories(m):
            g = h
            hit = False
            while g >= 0:
                if sf.h_seq[o, g] == sq:
                    hit = True
                    break
                g = sf.h_parent[g]
            if hit:
                tot += sf.chance[h] * r_inc[sf.h_seq[s, h]]
        return tot

    out = {}
    for sigma in sf.root_sequences(mask, o):
        total, sq = 0., sigma
        while sq != 0:
            k = sf.local[o][sf.seq_info[o][sq]]
            alts = [a for a in sf.iset_seqs[o][k] if not touched[a]]
            g = max(0., max(q[a] for a in alts) - q[sq]) if alts else 0.
            if g > 0. and split:
                below = [mass(m, sq) for m in masks]
                tot = sum(below)
                share = mass(mask, sq) / tot if tot > 0 else 0.
                g *= share
            total += g
            sq = sf.parent_seq[o][k]
        out[sigma] = total
    return out


# ------------------------------------------------------------------------------------------------- frontier
class Frontier:
    """Depth-limited problem for searcher s with frontier keys key(p, global_info) -> hashable or None (prefix).

    Types: a top continuation infoset k (prefix parent) defines type (parent sequence, key, private channel);
    descendants inherit
    their parent infoset's type. A rival plan of type J is a conditional realization over J's sequences (1 at the
    type's parent sequence). The searcher's continuation is fixed (behaviour rows) or a portfolio mixture."""

    def __init__(self, sf, s, key, labels=None):
        self.sf, self.s, self.o = sf, s, 1 - s
        self.labels = labels
        self.cont = [[key(p, i) is not None for i in sf.isets[p]] for p in (0, 1)]
        self.type = [{}, {}]
        for p in (0, 1):
            for k, i in enumerate(sf.isets[p]):
                if not self.cont[p][k]:
                    continue
                par = sf.parent_seq[p][k]
                pk = sf.local[p][sf.seq_info[p][par]] if par else -1
                if par == 0 or not self.cont[p][pk]:
                    # erratum (c5-procedural-frontier.md 1a): a type includes the owner's private state (channel)
                    self.type[p][k] = (par, key(p, i), int(sf.groups[i, 1]))
                else:
                    self.type[p][k] = self.type[p][pk]
        self.types = sorted(set(self.type[self.o].values()), key=repr)
        self.stypes = sorted(set(self.type[self.s].values()), key=repr)
        self.tseqs = {J: [sq for k, J2 in self.type[self.o].items() if J2 == J for sq in sf.iset_seqs[self.o][k]]
                      for J in self.types}

    # ---- plans
    def plan(self, p, policy, J):
        sf = self.sf
        tau = np.zeros(sf.n[p])
        for k in sorted(self.type[p]):
            if self.type[p][k] != J:
                continue
            par = sf.parent_seq[p][k]
            base = 1. if par == J[0] else tau[par]
            i = sf.isets[p][k]
            for a, sq in enumerate(sf.iset_seqs[p][k]):
                tau[sq] = base * policy[i, a]
        return tau

    def biased(self, p, policy, factor=5.):
        """Blueprint plus biased variants: one per non-aggressive action label and one for the aggressive group
        ('b', 'r'); the group's actions are multiplied by `factor` and renormalized (Brown et al. 2018)."""
        sf = self.sf
        labels = sorted({a for k in self.type[p] for a in self.labels(sf.isets[p][k])})
        groups = [[a] for a in labels if a not in ('b', 'r')] + [[a for a in labels if a in ('b', 'r')]]
        out = [policy]
        for grp in groups:
            pol = np.array(policy, copy=True)
            for k in self.type[p]:
                i = sf.isets[p][k]
                w = np.array([factor if a in grp else 1. for a in self.labels(i)])
                v = policy[i, :len(w)] * w
                pol[i, :len(w)] = v / v.sum()
            out.append(pol)
        return out

    def plan_sets(self, p, policies):
        Js = self.types if p == self.o else self.stypes
        return {J: [self.plan(p, pol, J) for pol in policies] for J in Js}

    # ---- programs
    def _program(self, cont, portfolio, own):
        """Build: searcher plan (prefix free; continuation tied to `cont` rows or mixed over `own` plans) and the
        rival's value: restricted (portfolio: {type: [plans]}) or exact (None). Returns (prog, R, top)."""
        sf, s, o = self.sf, self.s, self.o
        prog = Program()
        if own is None:
            tied = {k: cont[sf.isets[s][k]][:sf.counts[sf.isets[s][k]]] for k in self.type[s]}
            R = searcher_plan(prog, sf, s, tied=tied)
        else:
            R = prog.var('r', sf.n[s])
            row = prog.row(); row[R.start] = 1.; prog.eq(row, 1.)
            for k, seqs in enumerate(sf.iset_seqs[s]):
                if k in self.type[s]:
                    continue
                row = prog.row(); row[R.start + sf.parent_seq[s][k]] = -1.
                for sq in seqs:
                    row[R.start + sq] = 1.
                prog.eq(row)
            lam = {J: prog.var(('lam', J), len(own[J])) for J in self.stypes}
            for J in self.stypes:
                row = prog.row(); row[R.start + J[0]] = -1.; row[lam[J]] = 1.; prog.eq(row)
                for k, J2 in self.type[s].items():
                    if J2 != J:
                        continue
                    for sq in sf.iset_seqs[s][k]:
                        row = prog.row(); row[R.start + sq] = 1.
                        row[lam[J]] = -np.array([pl[sq] for pl in own[J]])
                        prog.eq(row)
        if portfolio is None:
            Z, zi, top = opponent_dual(prog, sf, s, R)
            return prog, R, top
        M = sf.payoff_map(o)
        L = prog.var('leaf', len(self.types), lo=None)
        li = {J: L.start + n for n, J in enumerate(self.types)}
        leaves = {}
        for J in self.types:
            leaves.setdefault(J[0], []).append(li[J])
        pre = [k for k in range(len(sf.isets[o])) if not self.cont[o][k]]
        Z, zi, top = opponent_dual(prog, sf, s, R, scope=pre, leaves=leaves)
        for J in self.types:
            ts = self.tseqs[J]
            for tau in portfolio[J]:
                row = prog.row()
                row[R] = tau[ts] @ M[ts]
                row[li[J]] = -1.
                prog.le(row)
        return prog, R, top

    def solve(self, cont, portfolio=None, own=None):
        """min over the prefix (and own mixture) of the rival's value; returns Solution(r, objective)."""
        prog, R, top = self._program(cont, portfolio, own)
        res = prog.solve(top(prog.row()))
        return Solution(_clean(res.x[R]), float(res.fun))

    def best_in_face(self, cont, portfolio, opt, slack=LP_TOL, own=None):
        """Selection-independent control: min of the TRUE rival BR over the restricted problem's optimal face
        {r : restricted value(r) <= opt + slack} (own continuation fixed, or the own portfolio `own`).
        Returns Solution(r, true BR value)."""
        sf, s = self.sf, self.s
        prog, R, top_r = self._program(cont, portfolio, own)
        prog.le(top_r(prog.row()), opt + slack)
        Z, zi, top = opponent_dual(prog, sf, s, R, name='zexact')
        res = prog.solve(top(prog.row()))
        return Solution(_clean(res.x[R]), float(res.fun))

    def deploy(self, r, cont):
        """Full behaviour of the searcher: prefix from r, continuation rows from `cont`."""
        sf, s = self.sf, self.s
        pol = sf.behaviour(s, r, fallback=cont)
        rows = [sf.isets[s][k] for k in self.type[s]]
        pol[rows] = cont[rows]
        return pol

    def generate(self, cont, start, max_iter=50, tol=1e-10):
        """Constraint generation: add each type's rival best-response plan until U - L < tol."""
        sf, o = self.sf, self.o
        plans = {J: list(v) for J, v in start.items()}
        log = []
        self.cg_ties = []          # per iteration: rival infosets whose best response is tied (top two q within 1e-12)
        self.cg_br_err = 0.        # max |value of the plan the witnesses come from - BR value| (witnesses are BRs)
        for it in range(max_iter):
            sol = self.solve(cont, plans)
            pol = self.deploy(sol.r, cont)
            x = sf.realization(self.s, pol)
            br = sf.best_response(o, x)
            self.cg_ties.append(sum(1 for seqs in sf.iset_seqs[o] if len(seqs) > 1 and
                                    np.diff(np.sort(br.q[seqs]))[-1] <= 1e-12))
            self.cg_br_err = max(self.cg_br_err,
                                 abs(float(sf.realization(o, br.policy) @ sf.payoff_vec(o, x)) - br.value))
            log.append((it, sum(len(v) for v in plans.values()), sol.fun, br.value))
            if br.value - sol.fun < tol:
                break
            added = 0
            for J in self.types:
                tau = self.plan(o, br.policy, J)
                if not any(np.allclose(tau, t, atol=1e-12, rtol=0) for t in plans[J]):
                    plans[J].append(tau)
                    added += 1
            if not added:
                break
        return pol, log, plans
