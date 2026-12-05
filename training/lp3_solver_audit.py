# SPDX-License-Identifier: BSL-1.0
"""Frozen-network PDCFR+ solver audit for LP3 (docs/lp3-solver-audit.md).

Question: does spending more PDCFR+ iterations k make the deployed LP3 re-solving policy stronger, or does it only
solve an inaccurate neural local game more precisely?

Everything is held fixed except k: the network (saved experiment-E checkpoint, frozen), the search (the unchanged
`pvb_rl_search.Search`, depth 'round', cold start, the C++ retained PDCFR+ kernel), the selected public belief states
and the evaluation (exact best responses). Per checkpoint x k this records

* three output policies of every search: the post-update current iterate (`target='last'`), the PDCFR+
  realization-weighted average (`target='avg'`, the deployed experiment-E policy) and the sampled-iteration policy
  (ReBeL-style: one iterate pi^T with Pr(T=t) proportional to t^5, the PDCFR+ averaging weight);
* LOCAL convergence in a FIXED reference game: frontier beliefs of the final iteration are frozen, leaf values are
  the evaluator's values at those frozen beliefs, and each policy's NashConv/2 (per unit PBS mass) is measured in
  that fixed game; frontier-belief and frontier-value drift over the iterations quantify how far the true moving
  local game is from this reference;
* GLOBAL exploitability of the complete deployed re-solving policy (every public step re-solved, ranges from the
  deployed rows; `pvb_rl_loop.search_policy` semantics) via the exact best-response observer;
* frontier-value errors of the NNUE against exact continuation values, binned by frontier reach;
* cost: search node visits, evaluator rows, wall time.

ORACLE DIAGNOSTIC arms (offline only, never a training teacher, never RL) replace the frontier evaluator:
(a) `EquilibriumContinuation`: values of the remaining game under an exactly solved continuation of the frontier PBS
    (sequence-form LP equilibrium of the subgame below the frontier public state at the frontier beliefs; each
    type's value is its best-response value against the opponent's equilibrium strategy, which equals the
    equilibrium value for types in the support);
(b) `PolicyContinuation(p_head)`: exact values of the remaining game when the network's own zero-ply P-head policy
    plays the continuation.

Units: global exploitability is NashConv/2 in tree payoff units (as #156); local exploitability is NashConv/2 in tree
payoff units per unit of root PBS mass (sum over root histories of chance x both range factors).
"""

from argparse import ArgumentParser
import gzip
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import torch

from belief_bootstrap_game import values as history_values
from four_quadrant_cfr import exploit
from generic_neural_tree import policy as normalize_rows
from pvb_rl_loop import FrozenEvaluator, NNUEModel, zero_ply_policy
from pvb_rl_search import PublicGame, Search

KS = (8, 32, 128, 256, 512, 1024)
REACH_BINS = (('on-path', 1e-2, np.inf), ('low-reach', 1e-5, 1e-2), ('off-path', -np.inf, 1e-5))
QUANTILES = 64              # sampled-iteration policy: expectation over T by 64 deterministic quantiles of Pr(T)


# ---------------------------------------------------------------- vectorized local tree (fixed leaf values)
class LocalTree:
    """Vectorized view of a Search's local tree for exact evaluation with FIXED frontier values U[f, seat, type]
    (tree payoff units): forward reach, policy value and exact infoset best response, level by level."""

    def __init__(self, s):
        self.s = s
        g = s.g
        M = len(s.hist)
        self.kind = s.kind
        self.actor = np.where(s.kind == 0, g.owners[s.hist], -1)
        self.payoff = g.payoff[s.hist]
        self.wchance = s.wchance
        self.types = s.ntypes
        self.linfo = s.linfo
        self.fidx = np.array([s.findex.get(int(o), -1) if k == 1 else -1 for o, k in zip(s.nobs, s.kind)])
        self.child = np.full((M, g.width), -1, dtype=np.int64)
        self.depth = np.zeros(M, dtype=np.int64)
        for n in range(M):
            for a, c in enumerate(s.children[n]):
                self.child[n, a] = c
            if s.parent[n] >= 0:
                self.depth[n] = self.depth[s.parent[n]] + 1
        self.levels = [np.flatnonzero(self.depth == d) for d in range(self.depth.max() + 1)]
        self.roots = s.roots
        self.counts = s.counts
        self.seats = s.seats
        self.width = g.width
        self.nI = len(s.glob)
        self.legal = np.arange(g.width)[None, :] < s.counts[:, None]

    def forward(self, p, ranges):
        M = len(self.kind)
        reach = np.empty((M, 2))
        t = self.types[self.roots]
        reach[self.roots, 0] = ranges[0, t[:, 0]]
        reach[self.roots, 1] = ranges[1, t[:, 1]]
        for nodes in self.levels[:-1]:
            dec = nodes[self.kind[nodes] == 0]
            cha = nodes[self.kind[nodes] == 3]
            for a in range(self.width):
                c = self.child[dec, a]
                ok = c >= 0
                d, c = dec[ok], c[ok]
                reach[c] = reach[d]
                act = self.actor[d]
                reach[c, act] *= p[self.linfo[d], a]
                c = self.child[cha, a]
                ok = c >= 0
                reach[c[ok]] = reach[cha[ok]]
        return reach

    def values(self, seat, p, U, reach=None, best=False):
        """Own-perspective values of `seat`; best=True replaces seat's rows by an exact infoset best response
        (opponent reach from `reach`, which must come from the opponent's rows of p). Returns (v, br_rows)."""
        M = len(self.kind)
        sign = 1. - 2. * seat
        v = np.zeros(M)
        term = self.kind == 2
        v[term] = sign * self.payoff[term]
        fr = self.kind == 1
        if fr.any():
            v[fr] = U[self.fidx[fr], seat, self.types[fr, seat]]
        br = p.copy()
        for nodes in self.levels[::-1]:
            cha = nodes[self.kind[nodes] == 3]
            for n in cha:
                c = self.child[n][self.child[n] >= 0]
                v[n] = np.sum(self.wchance[c] / self.wchance[n] * v[c])
            dec = nodes[self.kind[nodes] == 0]
            if not len(dec):
                continue
            cv = np.where(self.child[dec] >= 0, v[np.maximum(self.child[dec], 0)], 0.)     # [n, A]
            rows = self.linfo[dec]
            if best:
                mine = self.actor[dec] == seat
                if mine.any():
                    w = self.wchance[dec[mine]] * reach[dec[mine], 1 - seat]
                    Q = np.zeros((self.nI, self.width))
                    np.add.at(Q, rows[mine], w[:, None] * cv[mine])
                    touched = np.unique(rows[mine])
                    Qt = np.where(self.legal[touched], Q[touched], -np.inf)
                    br[touched] = 0.
                    br[touched, np.argmax(Qt, axis=1)] = 1.
            v[dec] = np.sum(br[rows] * cv, axis=1)
        return v, br

    def root_mass(self, ranges):
        t = self.types[self.roots]
        return float(np.sum(self.wchance[self.roots] * ranges[0, t[:, 0]] * ranges[1, t[:, 1]]))

    def total(self, v, ranges):
        t = self.types[self.roots]
        return float(np.sum(self.wchance[self.roots] * ranges[0, t[:, 0]] * ranges[1, t[:, 1]] * v[self.roots]))

    def nashconv(self, p, ranges, U):
        """Local NashConv/2 of profile p in the fixed game (leaves U), per unit root PBS mass; plus per-seat gaps."""
        reach = self.forward(p, ranges)
        gaps = []
        for seat in (0, 1):
            vp, _ = self.values(seat, p, U)
            vb, _ = self.values(seat, p, U, reach, best=True)
            gaps.append(self.total(vb, ranges) - self.total(vp, ranges))
        mass = self.root_mass(ranges)
        return (0.5 * sum(gaps) / mass if mass > 0 else 0.), gaps

    def conditional(self, seat, v, ranges):
        """Conditional root value per own type of `seat` (tree units), opponent-reach weighted as in records."""
        t = self.types[self.roots]
        w = self.wchance[self.roots] * ranges[1 - seat, t[:, 1 - seat]]
        num = np.bincount(t[:, seat], w * v[self.roots], minlength=self.s.g.T)
        den = np.bincount(t[:, seat], w, minlength=self.s.g.T)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


# ---------------------------------------------------------------- exact subgame equilibrium (sequence-form LP)
class SequenceForm:
    """Sequence-form structure of a full-depth local tree (no frontier)."""

    def __init__(self, lt):
        self.lt = lt
        s = lt.s
        assert s.full_depth
        self.seq = [{}, {}]
        self.nseq = [1, 1]
        self.parseq = {}                           # local infoset -> parent sequence of its actor
        M = len(s.hist)
        cur = np.zeros((M, 2), dtype=np.int64)
        for n in range(M):
            par = s.parent[n]
            if par >= 0:
                cur[n] = cur[par]
                if s.kind[par] == 0:
                    act = lt.actor[par]
                    cur[n, act] = self.seq[act][(int(s.linfo[par]), s.children[par].index(n))]
            if s.kind[n] == 0:
                i, act = int(s.linfo[n]), lt.actor[n]
                if i not in self.parseq:
                    self.parseq[i] = int(cur[n, act])
                    for a in range(int(s.counts[i])):
                        self.seq[act][(i, a)] = self.nseq[act]
                        self.nseq[act] += 1
        term = np.flatnonzero(s.kind == 2)
        self.term = term
        self.tseq = cur[term]
        self.tcoef = s.wchance[term] * lt.payoff[term]
        self.ttypes = lt.types[term]
        self.infos = [[i for i in self.parseq if s.seats[i] == seat] for seat in (0, 1)]
        self.constraints = [self._constraints(seat) for seat in (0, 1)]

    def _constraints(self, seat):
        rows, cols, vals = [0], [0], [1.]
        for r, i in enumerate(self.infos[seat], start=1):
            rows.append(r), cols.append(self.parseq[i]), vals.append(-1.)
            for a in range(int(self.lt.s.counts[i])):
                rows.append(r), cols.append(self.seq[seat][(i, a)]), vals.append(1.)
        return coo_matrix((vals, (rows, cols)), shape=(len(self.infos[seat]) + 1, self.nseq[seat])).toarray()

    def solve(self, ranges):
        """Equilibrium behavior profile (local rows) of the subgame at the given ranges."""
        r = ranges / np.maximum(ranges.max(axis=1, keepdims=True), 1e-300)
        A = np.zeros(self.nseq)
        coef = self.tcoef * r[0, self.ttypes[:, 0]] * r[1, self.ttypes[:, 1]]
        np.add.at(A, (self.tseq[:, 0], self.tseq[:, 1]), coef)
        scale = np.abs(A).max()
        if scale == 0.:
            return normalize_rows(np.zeros((self.lt.nI, self.lt.width)), self.lt.counts)
        A /= scale
        p = np.zeros((self.lt.nI, self.lt.width))
        for seat, payoff in ((0, A), (1, -A.T)):
            E, F = self.constraints[seat], self.constraints[1 - seat]
            nx, mq = E.shape[1], F.shape[0]
            c = np.zeros(nx + mq)
            c[nx] = -1.
            A_ub = np.hstack((-payoff.T, F.T))
            A_eq = np.hstack((E, np.zeros((E.shape[0], mq))))
            b_eq = np.zeros(E.shape[0])
            b_eq[0] = 1.
            res = linprog(c, A_ub=A_ub, b_ub=np.zeros(A_ub.shape[0]), A_eq=A_eq, b_eq=b_eq,
                          bounds=[(0, None)] * nx + [(None, None)] * mq, method='highs')
            if res.status != 0:
                raise RuntimeError(f'LP failed: {res.message}')
            x = res.x[:nx]
            for i in self.infos[seat]:
                n = int(self.lt.s.counts[i])
                real = np.array([x[self.seq[seat][(i, a)]] for a in range(n)]).clip(0.)
                tot = real.sum()
                p[i, :n] = real / tot if tot > 1e-12 else 1. / n
        return p


class EquilibriumContinuation:
    """ORACLE DIAGNOSTIC (a): frontier values = exact values of the remaining game under an equilibrium of the
    frontier PBS (sequence-form LP at the frontier beliefs). Each type: best-response value vs the opponent's
    equilibrium strategy. Output in 1/scale units like the NNUE. Network-independent."""

    label = 'oracle-equilibrium'

    def __init__(self, g):
        self.g = g
        self.cache = {}

    def form(self, o):
        if o not in self.cache:
            self.cache[o] = SequenceForm(LocalTree(Search(self.g, o, None)))
        return self.cache[o]

    def solve(self, o, r):
        sf = self.form(o)
        lt = sf.lt
        p = sf.solve(r)
        reach = lt.forward(p, r)
        U = np.zeros((2, self.g.T))
        for seat in (0, 1):
            v, _ = lt.values(seat, p, None, reach, best=True)
            U[seat] = lt.conditional(seat, v, r)
        return U, p

    def __call__(self, obs, ranges):
        out = np.zeros((len(obs), 2, self.g.T))
        for j, o in enumerate(obs):
            out[j] = self.solve(int(o), ranges[j])[0]
        return out / self.g.scale, np.zeros((len(obs), 2, self.g.T, self.g.A))


class PolicyContinuation:
    """ORACLE DIAGNOSTIC (b) (and the exact P-head continuation reference): frontier values = exact conditional
    values of the remaining game when the fixed global policy `pi` plays it, at the ranges the search passes."""

    label = 'oracle-p-head'

    def __init__(self, g, pi):
        self.g = g
        self.v = history_values(pi, g.tree)
        self.idx = {}

    def __call__(self, obs, ranges):
        g = self.g
        out = np.zeros((len(obs), 2, g.T))
        for j, o in enumerate(obs):
            if int(o) not in self.idx:
                arr = np.asarray(g.roots[int(o)])
                self.idx[int(o)] = (arr[:, 0], arr[:, 1:])
            h, t = self.idx[int(o)]
            for s in (0, 1):
                w = g.chance[h] * ranges[j, 1 - s, t[:, 1 - s]]
                num = np.bincount(t[:, s], w * (1 - 2 * s) * self.v[h], minlength=g.T)
                den = np.bincount(t[:, s], w, minlength=g.T)
                out[j, s] = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        return out / g.scale, np.zeros((len(obs), 2, g.T, g.A))


class Recorder:
    """Wraps a frozen evaluator: counts calls/rows/time and keeps the frontier ranges and values of each call."""

    def __init__(self, evaluator, keep=True):
        self.ev, self.keep = evaluator, keep
        self.calls = self.rows = 0
        self.time = 0.
        self.ranges, self.values = [], []

    def __call__(self, obs, ranges):
        t = perf_counter()
        v, pol = self.ev(obs, ranges)
        self.time += perf_counter() - t
        self.calls += 1
        self.rows += len(obs)
        if self.keep:
            self.ranges.append(np.array(ranges))
            self.values.append(np.array(v))
        return v, pol


# ---------------------------------------------------------------- one audited search
def sampled_quantiles(weights, n=QUANTILES):
    """Deterministic quantile draws of T (0-based) with Pr(T=t) = w_t / sum w."""
    cdf = np.cumsum(weights) / np.sum(weights)
    return np.minimum(np.searchsorted(cdf, (np.arange(n) + .5) / n), len(weights) - 1)


def run_search(g, obs, ranges, evaluator, k, keep=True, depth='round'):
    s = Search(g, obs, depth)
    rec = Recorder(evaluator, keep)
    t = perf_counter()
    s.run(rec, ranges, k, warm=False, target='avg', kernel='native')
    wall = perf_counter() - t
    pols = dict(current=s.state[0].copy(), average=normalize_rows(s.state[2], s.counts))
    cost = dict(node_visits=4 * k * len(s.hist), evaluator_rows=rec.rows, evaluator_calls=rec.calls,
                evaluator_seconds=rec.time, wall=wall)
    return s, rec, pols, cost


def drift(s, rec, k):
    """Frontier-belief drift (mass-weighted mean TV of normalized per-seat frontier beliefs) and frontier-value
    drift (mass-weighted mean |U_t - U_k|, 1/scale units) of each iteration's seat-1 evaluation vs the final one."""
    R = np.stack(rec.ranges[1:2 * k:2])                    # [k, F, 2, T]
    V = np.stack(rec.values[1:2 * k:2])
    tot = R.sum(-1, keepdims=True)
    P = np.divide(R, tot, out=np.zeros_like(R), where=tot > 0)
    chance = s.g.bench.chance[s.fobs]                       # [F, T, T]
    mass = np.einsum('fab,fa,fb->f', chance, R[-1, :, 0], R[-1, :, 1])
    w = mass / mass.sum() if mass.sum() > 0 else np.full(len(mass), 1. / len(mass))
    tv = 0.5 * np.abs(P - P[-1]).sum(-1).mean(-1) @ w       # [k]
    vd = np.abs(V - V[-1]).mean((-1, -2)) @ w
    h = k // 2
    return dict(belief_tv_half=float(tv[h - 1]), belief_tv_tail_max=float(tv[h - 1:].max()),
                belief_tv_first=float(tv[0]), value_drift_half=float(vd[h - 1]),
                value_drift_tail_max=float(vd[h - 1:].max()))


def local_audit(g, obs, ranges, evaluator, k):
    s, rec, pols, cost = run_search(g, obs, ranges, evaluator, k)
    lt = LocalTree(s)
    R_final = rec.ranges[2 * k - 1]                        # frozen frontier beliefs of the final iteration
    U = rec.values[2 * k - 1] * g.scale                     # evaluator values at those beliefs (tree units)
    out = dict(obs=int(obs), k=k, **cost, **drift(s, rec, k))
    for name, p in pols.items():
        out[f'local_{name}'] = lt.nashconv(p, ranges, U)[0]
    T = sampled_quantiles(s.weights)
    out['local_sampled'] = float(np.mean([lt.nashconv(s.snaps[t], ranges, U)[0] for t in T]))
    out['local_last_snapshot'] = lt.nashconv(s.snaps[-1], ranges, U)[0]
    return out, s, R_final


def value_errors(g, s, R, nnue, oracles):
    """|NNUE - oracle| at frozen frontier beliefs R, per (frontier obs, seat, own type), with reach-bin context."""
    vn = nnue(s.fobs, R)[0]
    chance = g.bench.chance[s.fobs]
    rho = np.einsum('fab,fa,fb->f', chance, R[:, 0], R[:, 1])          # global joint reach of the frontier PBS
    rows = []
    for name, orc in oracles.items():
        vo = orc(s.fobs, R)[0]
        for f in range(len(s.fobs)):
            for seat in (0, 1):
                for t in range(g.T):
                    cm = (chance[f][t, :] @ R[f, 1]) if seat == 0 else (chance[f][:, t] @ R[f, 0])
                    if cm <= 0:
                        continue                                       # type impossible / opponent unreachable
                    rows.append((name, float(rho[f]), bool(R[f, seat, t] > 0), float(cm),
                                 float(abs(vn[f, seat, t] - vo[f, seat, t]))))
    return rows


def summarize_errors(rows):
    out = {}
    for name in sorted({r[0] for r in rows}):
        for label, lo, hi in REACH_BINS:
            sel = [r for r in rows if r[0] == name and lo <= r[1] < hi and r[2]]
            out[f'{name}|{label}'] = _err(sel)
        out[f'{name}|own-type-zero-range'] = _err([r for r in rows if r[0] == name and not r[2]])
    return out


def _err(sel):
    if not sel:
        return dict(n=0)
    e = np.array([r[4] for r in sel])
    w = np.array([r[3] for r in sel])
    return dict(n=len(sel), mean=float(e.mean()), wmean=float((e * w).sum() / w.sum()), max=float(e.max()))


# ---------------------------------------------------------------- global deployed re-solving policy
class Deployer:
    """Deployed re-solving policy (`pvb_rl_loop.search_policy` semantics: every public step re-solved in level
    order, root ranges from the deployed rows, rows of the root depth kept). Runs are cached on identical inputs."""

    def __init__(self, g, evaluator, depth='round'):
        self.g, self.ev, self.depth = g, evaluator, depth
        self.cache = {}

    def run(self, o, ranges, k):
        key = (o, ranges.tobytes(), k)
        if key not in self.cache:
            s, _, pols, cost = run_search(self.g, o, ranges, self.ev, k, keep=False, depth=self.depth)
            self.cache[key] = (s, pols, cost)
        return self.cache[key]

    def deploy(self, k, ptype, k_full=None, rng=None):
        g = self.g
        p = g.uniform()
        done = set()
        cost = dict(node_visits=0, evaluator_rows=0, wall=0., searches=0, depth_limited=0)
        for group in g.levels:
            for o in group:
                if int(o) in done:
                    continue
                reach = g.bench.inputs(p)[o]
                full = Search(g, int(o), self.depth).full_depth
                kk = k if (k_full is None or not full) else k_full
                s, pols, c = self.run(int(o), reach, kk)
                if ptype == 'sampled':
                    w = np.asarray(s.weights)
                    rows = s.snaps[int(rng.choice(len(w), p=w / w.sum()))]
                else:
                    rows = pols[ptype]
                for key in ('node_visits', 'evaluator_rows', 'wall'):
                    cost[key] += c[key]
                cost['searches'] += 1
                cost['depth_limited'] += int(not full)
                for i, gi in enumerate(s.glob):
                    if int(g.depth[g.groups[gi, 0]]) == int(g.depth[o]):
                        p[gi] = rows[i]
                        done.add(int(g.groups[gi, 0]))
        return p, cost


    def deploy_rounds(self, k, ptype, rng=None):
        """ReBeL-composed deployment: search ONCE per subgame (at the root PBS of each betting round, i.e. the
        initial state and every first public state of a new round), play the chosen profile (for 'sampled': the
        single iterate pi^T, T drawn once per search) on EVERY interior public state of that subgame, and take the
        next subgame's root beliefs from that same played profile. No re-solving inside a round."""
        g = self.g
        p = g.uniform()
        done = set()
        cost = dict(node_visits=0, evaluator_rows=0, wall=0., searches=0, depth_limited=0)
        for group in g.levels:
            for o in group:
                if int(o) in done:
                    continue
                reach = g.bench.inputs(p)[o]
                s, pols, c = self.run(int(o), reach, k)
                if ptype == 'sampled':
                    w = np.asarray(s.weights)
                    rows = s.snaps[int(rng.choice(len(w), p=w / w.sum()))]
                else:
                    rows = pols[ptype]
                for key in ('node_visits', 'evaluator_rows', 'wall'):
                    cost[key] += c[key]
                cost['searches'] += 1
                cost['depth_limited'] += int(not s.full_depth)
                for i, gi in enumerate(s.glob):
                    p[gi] = rows[i]
                    done.add(int(g.groups[gi, 0]))
        return p, cost


# ---------------------------------------------------------------- checkpoints
def load_model(g, path, seed):
    m = NNUEModel(g, seed)
    if path is not None:
        with gzip.open(path, 'rb') as f:
            m.load_state_dict(torch.load(io.BytesIO(f.read())))
    return m.eval()


def search_roots(g, p):
    """Depth-limited search roots (the selected PBSs) with their ranges under the deployed policy p."""
    out = []
    for group in g.levels:
        for o in group:
            if not Search(g, int(o), 'round').full_depth:
                out.append((int(o), g.bench.inputs(p)[o].copy()))
    return out


def audit_checkpoint(name, path, seed, arms, ks, draws, out, log=print, global_arms=None, local_arms=None):
    g = PublicGame('lp3')
    model = load_model(g, path, seed)
    p0 = zero_ply_policy(g, model)[0]
    nnue = FrozenEvaluator(model)
    phead = PolicyContinuation(g, p0)
    eq = EquilibriumContinuation(g)
    evaluators = dict(nnue=nnue, oracle_equilibrium=eq, oracle_p_head=phead)
    res = dict(checkpoint=name, path=str(path), seed=seed, zero_ply_expl=exploit(p0, g.tree), ks=list(ks),
               local=[], errors=[], glob=[])
    pbs = search_roots(g, p0)
    res['pbs'] = [dict(obs=o, ranges=r.tolist()) for o, r in pbs]
    for arm in arms:
        ev = evaluators[arm]
        for k in ks:
            t = perf_counter()
            for o, r in pbs:
                if local_arms is not None and arm not in local_arms:
                    break
                row, s, R = local_audit(g, o, r, ev, k)
                row['arm'] = arm
                res['local'].append(row)
                if arm == 'nnue':
                    e = summarize_errors(value_errors(g, s, R, nnue, dict(equilibrium=eq, p_head=phead)))
                    res['errors'].append(dict(k=k, obs=o, **{key: v for key, v in e.items()}))
            if global_arms is not None and arm not in global_arms:
                log(f'{name} {arm} k={k} local done in {perf_counter() - t:.1f}s')
                with gzip.open(out, 'wt') as f:
                    json.dump(res, f)
                continue
            dep = Deployer(g, ev)
            for ptype in ('current', 'average'):
                p, c = dep.deploy(k, ptype)
                res['glob'].append(dict(arm=arm, k=k, ptype=ptype, control='all-searches-k', expl=exploit(p, g.tree),
                                        **c))
                p, c = dep.deploy(k, ptype, k_full=8)
                res['glob'].append(dict(arm=arm, k=k, ptype=ptype, control='full-depth-searches-k8',
                                        expl=exploit(p, g.tree), **c))
            for d in range(draws):
                p, c = dep.deploy(k, 'sampled', rng=np.random.default_rng(1000 + d))
                res['glob'].append(dict(arm=arm, k=k, ptype='sampled', draw=d, control='all-searches-k',
                                        expl=exploit(p, g.tree), **c))
            log(f'{name} {arm} k={k} done in {perf_counter() - t:.1f}s: ' + ' '.join(
                f"{r['ptype'][:3]}={r['expl']:.4f}" for r in res['glob'] if r['arm'] == arm and r['k'] == k
                and r['control'] == 'all-searches-k'))
            with gzip.open(out, 'wt') as f:
                json.dump(res, f)
    return res


def exact_resolve(ks, draws, out, log=print):
    """ORACLE DIAGNOSTIC (model-based, no network, not RL): the same deployed re-solving scheme with depth=None
    (every search solves the whole remaining game exactly by PDCFR+, no frontier). Isolates the re-solving scheme
    (independent re-solves, no gadget / consistency constraint) from frontier values and truncation."""
    g = PublicGame('lp3')
    res = dict(arm='exact_resolve_full_depth', ks=list(ks), glob=[])
    for k in ks:
        dep = Deployer(g, None, depth=None)
        for ptype in ('current', 'average'):
            p, c = dep.deploy(k, ptype)
            res['glob'].append(dict(arm=res['arm'], k=k, ptype=ptype, control='all-searches-k',
                                    expl=exploit(p, g.tree), **c))
        for d in range(draws):
            p, c = dep.deploy(k, 'sampled', rng=np.random.default_rng(1000 + d))
            res['glob'].append(dict(arm=res['arm'], k=k, ptype='sampled', draw=d, control='all-searches-k',
                                    expl=exploit(p, g.tree), **c))
        log(f'exact_resolve k={k} done: ' + ' '.join(f"{r['ptype'][:3]}={r['expl']:.4f}" for r in res['glob']
                                                     if r['k'] == k))
        with gzip.open(out, 'wt') as f:
            json.dump(res, f)
    return res


def scalar_value(g, f_obs, R, U):
    """Scalar PBS value (seat 0, 1/scale units) from conditional vectors U[2, T]: the mean of seat 0's
    mass-weighted value and minus seat 1's (identical when U is consistent)."""
    c = g.bench.chance[f_obs]
    m0 = R[0] * (c @ R[1])
    m1 = R[1] * (c.T @ R[0])
    tot = m0.sum()
    if tot <= 0:
        return np.nan
    return 0.5 * ((m0 @ U[0]) / tot - (m1 @ U[1]) / tot)


def vhead_audit(name, path, seed, ks, out, pdcfr_iters=1000, log=print):
    """What does the V-head approximate? At the frozen final-iteration frontier beliefs of the NNUE search on the
    fixed PBS set, compare the NNUE V-head with (i) V* (LP equilibrium continuation; scalar and conditional vector;
    vector spread vs a second equilibrium selected by a long cold-start PDCFR+ average), (ii) V^P-head (exact,
    P-head plays the continuation), (iii) V^deployed (exact, the deployed average re-solving policy of the same
    checkpoint and k plays the continuation). Offline diagnostics only."""
    g = PublicGame('lp3')
    model = load_model(g, path, seed)
    p0 = zero_ply_policy(g, model)[0]
    nnue = FrozenEvaluator(model)
    eq = EquilibriumContinuation(g)
    phead = PolicyContinuation(g, p0)
    rows = []
    spread_cache = {}
    for k in ks:
        pdep, _ = Deployer(g, nnue).deploy(k, 'average')
        refs = dict(v_star=eq, v_phead=phead, v_deployed=PolicyContinuation(g, pdep))
        for o, r in search_roots(g, p0):
            _, rec, _, _ = run_search(g, o, r, nnue, k)
            s = Search(g, o, 'round')
            R = rec.ranges[2 * k - 1]
            vn = rec.values[2 * k - 1]
            for f, fo in enumerate(s.fobs):
                fo = int(fo)
                c = g.bench.chance[fo]
                rho = float(R[f, 0] @ c @ R[f, 1])
                sn = scalar_value(g, fo, R[f], vn[f])
                for ref, ev in refs.items():
                    vr = ev(np.array([fo]), R[f][None])[0][0]
                    sr = scalar_value(g, fo, R[f], vr)
                    for seat in (0, 1):
                        for t in range(g.T):
                            cm = (c[t] @ R[f, 1]) if seat == 0 else (c[:, t] @ R[f, 0])
                            if cm > 0:
                                rows.append(dict(k=k, ref=ref, kind='vector', rho=rho, own=bool(R[f, seat, t] > 0),
                                                 w=float(cm), err=float(abs(vn[f, seat, t] - vr[seat, t])),
                                                 signed=float(vn[f, seat, t] - vr[seat, t])))
                    if np.isfinite(sn):
                        rows.append(dict(k=k, ref=ref, kind='scalar', rho=rho, own=True, w=rho,
                                         err=float(abs(sn - sr)), signed=float(sn - sr)))
                if k == ks[0]:          # equilibrium-selection spread of the V* vector (second solver)
                    lt = eq.form(fo).lt
                    U1 = eq(np.array([fo]), R[f][None])[0][0]
                    ss = Search(g, fo, None)
                    ss.run(PolicyContinuation(g, g.uniform()), R[f], pdcfr_iters, warm=False, target='avg')
                    avg = normalize_rows(ss.state[2], ss.counts)
                    reach = lt.forward(avg, R[f])
                    U2 = np.stack([lt.conditional(seat, lt.values(seat, avg, None, reach, best=True)[0], R[f])
                                   for seat in (0, 1)]) / g.scale
                    for seat in (0, 1):
                        for t in range(g.T):
                            cm = (c[t] @ R[f, 1]) if seat == 0 else (c[:, t] @ R[f, 0])
                            if cm > 0:
                                rows.append(dict(k=k, ref='v_star_spread', kind='vector', rho=rho,
                                                 own=bool(R[f, seat, t] > 0), w=float(cm),
                                                 err=float(abs(U1[seat, t] - U2[seat, t])), signed=0.))
                    rows.append(dict(k=k, ref='v_star_spread', kind='pdcfr_local_nashconv', rho=rho, own=True,
                                     w=rho, err=float(lt.nashconv(avg, R[f], None)[0]), signed=0.))
        log(f'{name} vhead k={k} done ({len(rows)} rows)')
    summ = []
    for k in ks:
        for ref in ('v_star', 'v_phead', 'v_deployed', 'v_star_spread'):
            for kind in ('scalar', 'vector', 'pdcfr_local_nashconv'):
                for label, lo, hi in REACH_BINS + (('own-type-zero-range', -np.inf, np.inf),):
                    sel = [x for x in rows if x['k'] == k and x['ref'] == ref and x['kind'] == kind
                           and lo <= x['rho'] < hi and (x['own'] != (label == 'own-type-zero-range'))]
                    if not sel:
                        continue
                    e = np.array([x['err'] for x in sel])
                    w = np.array([x['w'] for x in sel])
                    sg = np.array([x['signed'] for x in sel])
                    summ.append(dict(checkpoint=name, k=k, ref=ref, kind=kind, bin=label, n=len(sel),
                                     mean=float(e.mean()), wmean=float((e * w).sum() / w.sum()) if w.sum() > 0
                                     else float(e.mean()), max=float(e.max()), signed_mean=float(sg.mean())))
    with gzip.open(out, 'wt') as fh:
        json.dump(summ, fh)
    return summ


def per_round(name, path, seed, arms, ks, draws, out, log=print):
    """Global exploitability of the ReBeL-composed (search once per round) deployment, for each arm."""
    g = PublicGame('lp3')
    model = load_model(g, path, seed)
    p0 = zero_ply_policy(g, model)[0]
    evs = dict(nnue=FrozenEvaluator(model), oracle_p_head=PolicyContinuation(g, p0),
               oracle_equilibrium=EquilibriumContinuation(g))
    res = dict(checkpoint=name, zero_ply_expl=exploit(p0, g.tree), glob=[])
    for arm in arms:
        for k in ks:
            dep = Deployer(g, evs[arm])
            for ptype in ('current', 'average'):
                p, c = dep.deploy_rounds(k, ptype)
                res['glob'].append(dict(arm=arm, k=k, ptype=ptype, control='per-round', expl=exploit(p, g.tree),
                                        **c))
            for d in range(draws):
                p, c = dep.deploy_rounds(k, 'sampled', rng=np.random.default_rng(1000 + d))
                res['glob'].append(dict(arm=arm, k=k, ptype='sampled', draw=d, control='per-round',
                                        expl=exploit(p, g.tree), **c))
            log(f'{name} per-round {arm} k={k}: ' + ' '.join(f"{r['ptype'][:3]}={r['expl']:.4f}"
                                                             for r in res['glob'] if r['arm'] == arm and r['k'] == k))
            with gzip.open(out, 'wt') as f:
                json.dump(res, f)


CHECKPOINTS = {
    'g128_ri_s0': ('results/rl-reboot/s_e/g128_ri_s0/model.pt.gz', 0),
    'g128_ri_s42': ('results/rl-reboot/s_e/g128_ri_s42/model.pt.gz', 42),
    'g128_root_s0': ('results/rl-reboot/s_e/g128_root_s0/model.pt.gz', 0),
    'g128_root_s42': ('results/rl-reboot/s_e/g128_root_s42/model.pt.gz', 42),
    'init_s0': (None, 0),          # generation-0 network (seeded random init, reproduced exactly)
    'init_s42': (None, 42),
}


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('--checkpoint', choices=tuple(CHECKPOINTS), default='init_s0')
    ap.add_argument('--arms', default='nnue,oracle_p_head,oracle_equilibrium')
    ap.add_argument('--ks', default=','.join(map(str, KS)))
    ap.add_argument('--draws', type=int, default=4)
    ap.add_argument('--global-arms', default=None, help='arms with global deployment (default: all)')
    ap.add_argument('--local-arms', default=None, help='arms with the local audit (default: all)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--exact-resolve', action='store_true', help='run only the depth=None re-solving diagnostic')
    ap.add_argument('--per-round', action='store_true', help='ReBeL-composed once-per-round deployment only')
    ap.add_argument('--vhead', action='store_true', help='run only the V-head reference-function audit')
    a = ap.parse_args()
    if a.per_round:
        root = Path(__file__).resolve().parent.parent
        path, seed = CHECKPOINTS[a.checkpoint]
        per_round(a.checkpoint, None if path is None else root / path, seed, a.arms.split(','),
                  [int(x) for x in a.ks.split(',')], a.draws, a.out, log=lambda m: print(m, flush=True))
        raise SystemExit
    if a.vhead:
        root = Path(__file__).resolve().parent.parent
        path, seed = CHECKPOINTS[a.checkpoint]
        vhead_audit(a.checkpoint, None if path is None else root / path, seed, [int(x) for x in a.ks.split(',')],
                    a.out, log=lambda m: print(m, flush=True))
        raise SystemExit
    if a.exact_resolve:
        exact_resolve([int(x) for x in a.ks.split(',')], a.draws, a.out, log=lambda m: print(m, flush=True))
        raise SystemExit
    root = Path(__file__).resolve().parent.parent
    path, seed = CHECKPOINTS[a.checkpoint]
    audit_checkpoint(a.checkpoint, None if path is None else root / path, seed, a.arms.split(','),
                     [int(x) for x in a.ks.split(',')], a.draws, a.out, log=lambda m: print(m, flush=True),
                     global_arms=None if a.global_arms is None else a.global_arms.split(','),
                     local_arms=None if a.local_arms is None else a.local_arms.split(','))
