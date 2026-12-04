"""G-L0/3b closure analyses (report-only diagnostics). SPDX-License-Identifier: BSL-1.0.

    python lseries_closure.py f5 OUT.json            # F5 depth-2 CFR-D convergence pilot, root + 32 sampled PBSs
    python lseries_closure.py completion OUT.json    # #137 counterfactual completion applied to the leaf LP
    python lseries_closure.py multiplicity OUT.json  # spread of typed values over the rival equilibrium set
    python lseries_closure.py profile OUT.json       # exact-leaf LP cost breakdown and repeated queries
    python lseries_closure.py f10 OUT.json DIR       # F10 diagnostic builds vs the Python kernel

Single-threaded, nice 19.  Codex's LD4 modules are imported read-only.
"""

import json
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from lseries_kernel import (ExactLeafOracle, IterationSampler, PublicTree, Solver, Subgame, reaches, traverse,
                            uniform_profile)
from lseries_rng import Streams


# ------------------------------------------------------------------ counterfactual completion (#137 C1)

def complete(sub, ranges, profile, seat, zero=0.):
    """Bottom-up counterfactual best-response completion of ``seat`` against the rival in ``profile``: at every
    own (node, type) with own realization <= zero, play the action of maximal counterfactual value, with the
    children already completed.  Returns (completed profile, number of (node, type) sets completed)."""
    tree = sub.tree
    reach = reaches(sub, ranges, profile)
    out = {n: p.copy() for n, p in profile.items()}
    v = {}
    count = 0
    for n in reversed(sub.nodes):
        if tree.actor[n] < 0:
            from lseries_kernel import terminal_values
            v[n] = terminal_values(tree, n, reach[n], seat)
            continue
        cols = np.stack([v[c] for c in tree.children[n]], axis=1)
        if tree.actor[n] == seat:
            for h in range(tree.hands):
                if reach[n][seat][h] <= zero:
                    out[n][h] = np.eye(cols.shape[1])[int(np.argmax(cols[h]))]
                    count += 1
            v[n] = (out[n] * cols).sum(axis=1)
        else:
            v[n] = cols.sum(axis=1)
    return out, count


def cf_regret(sub, ranges, profile, seat):
    """Worst counterfactual regret of ``seat`` over its (node, type) sets in ``sub``."""
    reach = reaches(sub, ranges, profile)
    _, q = traverse(sub, reach, profile, seat)
    worst = 0.
    for n, qq in q.items():
        worst = max(worst, float((qq.max(axis=1) - (profile[n] * qq).sum(axis=1)).max()))
    return worst


def nested_zero_sets(sub, ranges, profile, seat):
    """Own zero-reach (node, type) sets whose own parent set (previous own node) also has zero reach."""
    tree = sub.tree
    reach = reaches(sub, ranges, profile)
    count = 0
    for n in sub.decisions:
        if tree.actor[n] != seat:
            continue
        m = tree.parent[n]
        while m >= 0 and m != tree.parent[sub.root] and tree.actor[m] != seat:
            m = tree.parent[m]
        if m < 0 or m not in profile:
            continue
        count += int(np.sum((reach[n][seat] <= 0.) & (reach[m][seat] <= 0.)))
    return count


def completion_study(tree, oracle, pbs, zero=0.):
    """Apply completion to the raw LP equilibrium of each leaf PBS and run #137's checks.  Ranges are normalized;
    ``zero`` is the own-realization threshold (#137 uses exact zero; 1e-9 treats regret-floor reaches as zero)."""
    rows = []
    for node, r in pbs:
        b = [x / x.sum() if x.sum() > 0 else np.full(tree.hands, 1. / tree.hands) for x in r]
        sub, eq, _, _ = oracle.solve(node, *b)
        ranges = np.stack(b)
        r = b
        before = [cf_regret(sub, ranges, eq, s) for s in (0, 1)]
        c01 = eq
        counts = []
        for s in (0, 1):
            c01, n = complete(sub, ranges, c01, s, zero)
            counts.append(n)
        c10 = eq
        for s in (1, 0):
            c10, _ = complete(sub, ranges, c10, s, zero)
        again = c01
        for s in (0, 1):
            again, _ = complete(sub, ranges, again, s, zero)
        R_eq, R_c = reaches(sub, ranges, eq), reaches(sub, ranges, c01)
        realization = max(float(np.abs(R_eq[n][tree.actor[n]] - R_c[n][tree.actor[n]]).max()) for n in sub.decisions)
        order = max(float(np.abs(c01[n] - c10[n]).max()) for n in sub.decisions)
        second = max(float(np.abs(c01[n] - again[n]).max()) for n in sub.decisions)
        after = [cf_regret(sub, ranges, c01, s) for s in (0, 1)]
        v0, v1, mask = oracle(node, r[0], r[1])   # normalized ranges: values per unit rival mass
        onpolicy = [traverse(sub, R_c, c01, s)[0][node] for s in (0, 1)]
        lemma = max(float(np.abs(onpolicy[0] - v0).max()), float(np.abs(onpolicy[1] - v1).max()))
        value = [float((ranges[s] * traverse(sub, reaches(sub, ranges, x), x, s)[0][node]).sum())
                 for s in (0, 1) for x in (eq, c01)]
        rows.append(dict(node=int(node), public=list(map(str, tree.public[node])),
                         zero_own_types=[int((x <= 0).sum()) for x in r],
                         zero_threshold=zero, completed_sets=counts, nested_zero_sets=[nested_zero_sets(sub, ranges, eq, s) for s in (0, 1)],
                         worst_cf_regret_before=max(before), worst_cf_regret_after=max(after),
                         realization_change=realization, order_dependence=order, second_pass_change=second,
                         value_change=max(abs(value[0] - value[1]), abs(value[2] - value[3])),
                         oracle_vs_completed_onpolicy=lemma))
    return rows


# ------------------------------------------------------------------ PBS generation

def sample_pbs(tree, oracle, count, entropy, horizon=2, T=16, zero_types=True):
    """Leaf PBSs reached by sampled played profiles from the root (and below), optionally with own types zeroed."""
    rng = Streams(entropy)['env']
    it = Streams(entropy)['iteration']
    sampler = IterationSampler('played_only')
    out = []
    frontier = [(0, np.ones((2, tree.hands)))]
    while len(out) < count and frontier:
        node, r = frontier.pop(0)
        sub = Subgame(tree, node, horizon)
        if not sub.leaves:
            continue
        S = Solver(sub, r, oracle=oracle).run(T)
        prof = S.profile(sampler.draw(T, it))
        R = reaches(sub, r, prof)
        for leaf in sub.leaves:
            x = R[leaf].copy()
            if zero_types and rng.random() < .5:
                s = int(rng.integers(2))
                x[s, int(rng.integers(tree.hands))] = 0.
            if x[0].sum() > 0 and x[1].sum() > 0:
                out.append((leaf, x))
                frontier.append((leaf, x))
    return out[:count]


# ------------------------------------------------------------------ F5 pilot

def nashconv(sub, ranges, profile):
    R = reaches(sub, ranges, profile)
    return sum(float((ranges[s] * traverse(sub, R, profile, s, mode='br')[0][sub.root]).sum()) for s in (0, 1))


def extend_with_leaves(tree, oracle, sub, ranges, avg):
    """Subgame average plus, at each leaf, the exact LP continuation for the leaf reaches under the average."""
    full = dict(avg)
    R = reaches(sub, ranges, avg)
    for leaf in sub.leaves:
        r0, r1 = R[leaf]
        b = [x / x.sum() if x.sum() > 0 else np.full(tree.hands, 1. / tree.hands) for x in (r0, r1)]
        _, eq, _, _ = oracle.solve(leaf, *b)
        full.update(eq)
    return full


class CapturingOracle(ExactLeafOracle):
    """Keeps the LP equilibrium of every leaf query of the current half-step."""

    def __init__(self, tree):
        super().__init__(tree)
        self.last = {}

    def solve(self, root, b0, b1):
        out = super().solve(root, b0, b1)
        self.last[root] = out[1]
        return out


def cfrd_mixture_nashconv(tree, sub, full_sub, ranges, complete_profiles):
    """NashConv of the uniform realization-weighted mixture of the complete per-half-step profiles
    played(t) + leaf LP equilibria at played(t) reaches (the expected profile of CFR-D's sampled iterate)."""
    acc, tot = {}, {}
    for prof in complete_profiles:
        R = reaches(full_sub, ranges, prof)
        for n, p in prof.items():
            x = R[n][tree.actor[n]][:, None]
            acc[n] = acc.get(n, 0.) + x * p
            tot[n] = tot.get(n, 0.) + x
    mix = {n: np.where(tot[n] > 0., acc[n] / np.where(tot[n] > 0., tot[n], 1.), 1. / acc[n].shape[1]) for n in acc}
    return nashconv(full_sub, ranges, mix)


def f5(tree, oracle, entropy=20261205, checkpoints=(16, 64, 256)):
    pbs = [(0, np.ones((2, tree.hands)))] + sample_pbs(tree, oracle, 32, entropy, zero_types=False)
    rows = []
    for node, r in pbs:
        sub = Subgame(tree, node, 2)
        full_sub = Subgame(tree, node)
        b = [x / x.sum() for x in r]
        _, _, v0, _ = oracle.solve(node, *b)
        cap = CapturingOracle(tree)
        S = Solver(sub, r, oracle=cap, keep_profiles=False)
        gaps, mixgaps, completes = {}, {}, []
        start = time.time()
        for T in checkpoints:
            while S.t < T:
                played = S.snapshot()
                cap.last = {}
                S.half_step()
                completes.append({**played, **{k: v for leaf in sub.leaves for k, v in cap.last[leaf].items()}})
            full = extend_with_leaves(tree, oracle, sub, r, S.average())
            gaps[T] = nashconv(full_sub, r, full) / (r[0].sum() * r[1].sum())
            mixgaps[T] = cfrd_mixture_nashconv(tree, sub, full_sub, r, completes) / (r[0].sum() * r[1].sum())
        rows.append(dict(node=int(node), public=list(map(str, tree.public[node])), depth=int(tree.depth[node]),
                         leaves=len(sub.leaves), value_normalized=float(v0),
                         resolved_leaf_nashconv=gaps, cfrd_mixture_nashconv=mixgaps, seconds=time.time() - start))
        print(rows[-1], flush=True)
    return rows


# ------------------------------------------------------------------ equilibrium multiplicity

def lp_data(oracle, node, b0, b1):
    """Sequence-form matrices of the leaf subgame (same construction as ExactLeafOracle.solve)."""
    tree = oracle.tree
    sub, seqs, infosets, terms, last = oracle.structure(node)
    H = tree.hands
    n = [H * len(seqs[0]), H * len(seqs[1])]

    def index(s, h, key):
        return h * len(seqs[s]) + seqs[s][key]

    rows, cols, vals = [], [], []
    for t, (k0, k1) in terms:
        W = tree.chance * tree.U[t] * np.outer(b0, b1)
        for h0 in range(H):
            for h1 in range(H):
                if W[h0, h1] != 0.:
                    rows.append(index(0, h0, k0)); cols.append(index(1, h1, k1)); vals.append(W[h0, h1])
    A = coo_matrix((vals, (rows, cols)), shape=tuple(n)).tocsr()
    cons = []
    for s in (0, 1):
        r, c, v, row, heads = [], [], [], 0, []
        for h in range(H):
            heads.append(row)
            r.append(row); c.append(index(s, h, ())); v.append(1.); row += 1
            for m in infosets[s]:
                r.append(row); c.append(index(s, h, last[m][s])); v.append(-1.)
                for a in range(len(tree.children[m])):
                    r.append(row); c.append(index(s, h, (m, a))); v.append(1.)
                row += 1
        rhs = np.zeros(row); rhs[heads] = 1.
        cons.append((coo_matrix((v, (r, c)), shape=(row, n[s])).tocsr(), rhs, heads))
    return A, cons, n


def type_value_range(oracle, node, b0, b1, seat, h, tol=1e-9):
    """[min, max] over rival equilibria y of the own type-h best-response value (normalized beliefs; per unit of
    rival mass).  min: one LP.  max: the BR value is convex in y, so its maximum over the equilibrium polytope is
    attained at a vertex; we bound it from below by maximizing each pure-action-weighted linearization found by
    alternating LPs (exact when the maximizing own plan is found; reported as a lower bound)."""
    A, cons, n = lp_data(oracle, node, b0, b1)
    ones = np.ones(oracle.tree.hands)
    Aown = lp_data(oracle, node, ones, b1)[0] if seat == 0 else lp_data(oracle, node, b0, ones)[0]
    if seat == 1:
        A = -A.T.tocsr()
        Aown = -Aown.T.tocsr()
    (E, e, eh), (F, f, fh) = (cons[seat], cons[1 - seat])
    no, nr = n[seat], n[1 - seat]
    # game value for `seat` (maximizer of x^T A y over x, minimizer over y)
    res = linprog(np.concatenate([np.zeros(nr), e]), A_ub=hstack([A, -E.T]).tocsr(), b_ub=np.zeros(no),
                  A_eq=hstack([F, coo_matrix((F.shape[0], E.shape[0]))]).tocsr(), b_eq=f,
                  bounds=[(0, None)] * nr + [(None, None)] * E.shape[0], method='highs')
    v = res.fun
    # rows of type h in the own sequence form
    per = no // oracle.tree.hands
    sel = np.arange(h * per, (h + 1) * per)
    Ah = Aown[sel]                     # own type weight 1: counterfactual value per unit rival mass
    Eh = E[eh[h]:(eh[h + 1] if h + 1 < len(eh) else E.shape[0])][:, sel]
    # variables: y (nr), w (rows of E, eq certificate), z (rows of Eh, BR_h certificate)
    nw, nz = E.shape[0], Eh.shape[0]
    zero = lambda r, c: coo_matrix((r, c))
    A_ub = vstack([hstack([A, -E.T, zero(no, nz)]),
                   hstack([Ah, zero(len(sel), nw), -Eh.T])]).tocsr()
    b_ub = np.zeros(no + len(sel))
    eq_val = hstack([zero(1, nr), coo_matrix(e[None, :]), zero(1, nz)])
    A_ub = vstack([A_ub, eq_val]).tocsr()
    b_ub = np.concatenate([b_ub, [v + tol]])
    A_eq = hstack([F, zero(F.shape[0], nw + nz)]).tocsr()
    bounds = [(0, None)] * nr + [(None, None)] * (nw + nz)
    c = np.concatenate([np.zeros(nr + nw), np.eye(nz)[0]])
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=f, bounds=bounds, method='highs')
    # maximize: iterate own pure plan -> maximize its payoff over rival equilibria -> BR plan, until fixed point
    best, y = -np.inf, None
    rng = np.random.default_rng(0)
    for start in range(8):
        cvec = rng.standard_normal(nr) if start else np.zeros(nr)
        r0 = linprog(np.concatenate([cvec, np.zeros(nw)]), A_ub=vstack([hstack([A, -E.T]), coo_matrix(np.r_[np.zeros(nr), e][None, :])]).tocsr(),
                     b_ub=np.r_[np.zeros(no), v + tol], A_eq=hstack([F, zero(F.shape[0], nw)]).tocsr(), b_eq=f,
                     bounds=[(0, None)] * nr + [(None, None)] * nw, method='highs')
        y = r0.x[:nr]
        for _ in range(20):
            # BR_h(y): own type-h LP
            g = Ah @ y
            br = linprog(-g, A_eq=Eh, b_eq=np.eye(nz)[0], bounds=[(0, None)] * len(sel), method='highs')
            val = -br.fun
            x = br.x
            r1 = linprog(np.concatenate([-(Ah.T @ x), np.zeros(nw)]),
                         A_ub=vstack([hstack([A, -E.T]), coo_matrix(np.r_[np.zeros(nr), e][None, :])]).tocsr(),
                         b_ub=np.r_[np.zeros(no), v + tol], A_eq=hstack([F, zero(F.shape[0], nw)]).tocsr(), b_eq=f,
                         bounds=[(0, None)] * nr + [(None, None)] * nw, method='highs')
            if -r1.fun <= val + 1e-13:
                break
            y = r1.x[:nr]
        best = max(best, val)
    return v, lo.fun, best


def multiplicity(tree, oracle, entropy=20261206, count=24):
    pbs = sample_pbs(tree, oracle, count, entropy)
    rows = []
    for node, r in pbs:
        b = [x / x.sum() for x in r]
        for seat in (0, 1):
            m = (tree.chance @ r[1]) if seat == 0 else (tree.chance.T @ r[0])
            for h in range(tree.hands):
                v, lo, hi = type_value_range(oracle, node, b[0], b[1], seat, h)
                rows.append(dict(node=int(node), public=list(map(str, tree.public[node])), seat=seat, type=h,
                                 own_reach=float(r[seat][h]), zero_own_reach=bool(r[seat][h] <= 0.),
                                 min_normalized=float(lo), max_found_normalized=float(hi),
                                 spread_normalized=float(hi - lo),
                                 spread_counterfactual=float((hi - lo) * r[1 - seat].sum())))
        print(node, max(x['spread_normalized'] for x in rows[-2 * tree.hands:]), flush=True)
    return rows


# ------------------------------------------------------------------ profiling

class ProfiledOracle(ExactLeafOracle):
    def __init__(self, tree):
        super().__init__(tree)
        self.t = dict(structure=0., lp=0., completion=0., total=0.)
        self.keys, self.norm_keys = {}, {}

    def structure(self, root):
        start = time.perf_counter()
        out = super().structure(root)
        self.t['structure'] += time.perf_counter() - start
        return out

    def solve(self, root, b0, b1):
        start = time.perf_counter()
        out = super().solve(root, b0, b1)
        self.t['lp'] += time.perf_counter() - start     # includes matrix construction; split below
        return out

    def __call__(self, node, r0, r1):
        k = (node, r0.tobytes(), r1.tobytes())
        self.keys[k] = self.keys.get(k, 0) + 1
        nk = (node, tuple(np.round(r0 / max(r0.sum(), 1e-300), 12)), tuple(np.round(r1 / max(r1.sum(), 1e-300), 12)))
        self.norm_keys[nk] = self.norm_keys.get(nk, 0) + 1
        start = time.perf_counter()
        lp0 = self.t['lp']
        out = super().__call__(node, r0, r1)
        total = time.perf_counter() - start
        self.t['total'] += total
        self.t['completion'] += total - (self.t['lp'] - lp0)
        return out


def lp_split(tree, oracle, node, b0, b1, reps=20):
    """Construction vs HiGHS solve time for one leaf (matrix build timed separately via lp_data)."""
    start = time.perf_counter()
    for _ in range(reps):
        lp_data(oracle, node, b0, b1)
    build = (time.perf_counter() - start) / reps
    start = time.perf_counter()
    for _ in range(reps):
        oracle.solve(node, b0, b1)
    whole = (time.perf_counter() - start) / reps
    return build, whole


def profile(tree):
    out = {}
    for label, node, T in (('root', 0, 64), ('bid4', tree.node_of_obs[tree.rules.observations[(4,)]], 64)):
        o = ProfiledOracle(tree)
        start = time.perf_counter()
        S = Solver(Subgame(tree, node, 2), np.ones((2, tree.hands)), oracle=o, keep_profiles=False).run(T)
        wall = time.perf_counter() - start
        calls = sum(o.keys.values())
        timing = dict(o.t)
        leaves = Subgame(tree, node, 2).leaves
        splits = [lp_split(tree, o, l, np.full(4, .25), np.full(4, .25), 5) for l in leaves[:6]]
        out[label] = dict(T=T, wall=wall, oracle_calls=calls, leaves=len(leaves),
                          distinct_exact_queries=len(o.keys), distinct_normalized_queries=len(o.norm_keys),
                          seconds=timing, solver_outside_oracle=wall - timing['total'],
                          per_leaf_build_vs_solve=[dict(build=b, lp_including_build=w) for b, w in splits])
        print(label, out[label], flush=True)
    return out


# ------------------------------------------------------------------ F10

def f10(directory):
    from lseries_kernel import traverse as tr
    tree = PublicTree()
    sub = Subgame(tree, 0)
    ones = np.ones((2, 4))
    S = Solver(sub, ones, terminal='upstream_float', keep_profiles=False)
    ours = {}
    for k in range(1, 1025):
        S.half_step()
        if k & (k - 1) == 0:
            a = S.average()
            R = reaches(sub, ones, a)
            ours[k] = [float(tr(sub, R, a, s, mode='br', terminal='upstream_float')[0][0].sum()) for s in (0, 1)]
    out = {'python_float_terminal': ours}
    for name in ('c1_native_O3', 'c2_native_O3_nofma', 'c3_generic_O2_nofma'):
        ref = {r['iter']: (r['br0'], r['br1']) for r in json.load(open(f'{directory}/{name}.json'))['cfr_linear_full_game']}
        diff = {k: max(abs(ours[k][0] - ref[k][0]), abs(ours[k][1] - ref[k][1])) for k in ours}
        out[name] = dict(max_abs_diff_by_iter=diff,
                         exploitability_1024=(ref[1024][0] + ref[1024][1]) / 2)
    out['python_exploitability_1024'] = sum(ours[1024]) / 2
    return out


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    tree = PublicTree()
    oracle = ExactLeafOracle(tree)
    if cmd == 'f5':
        out = f5(tree, oracle)
    elif cmd == 'completion':
        pbs = sample_pbs(tree, oracle, 48, 20261207)
        out = dict(ld4=completion_study(tree, oracle, pbs), ld4_tol1e9=completion_study(tree, oracle, pbs, 1e-9))
        from lseries_kp3 import KP3PublicTree
        kp = KP3PublicTree()
        ko = ExactLeafOracle(kp)
        rng = np.random.default_rng(5)
        kpbs = []
        for node in kp.node_of_obs.values():
            for _ in range(6):
                r = rng.random((2, 3)); r[rng.random((2, 3)) < .35] = 0.
                if r[0].sum() > 0 and r[1].sum() > 0:
                    kpbs.append((node, r))
        out['kp3'] = completion_study(kp, ko, kpbs)
        out['kp3_tol1e9'] = completion_study(kp, ko, kpbs, 1e-9)
    elif cmd == 'multiplicity':
        out = multiplicity(tree, oracle)
    elif cmd == 'profile':
        out = profile(tree)
    elif cmd == 'f10':
        out = f10(sys.argv[3])
    json.dump(out, open(path, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
