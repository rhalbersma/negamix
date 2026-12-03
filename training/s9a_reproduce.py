# SPDX-License-Identifier: BSL-1.0
"""S9a: independent exact reproduction of the C5 fixtures F52-F80 on RPS*, KP3 and KP13 (plus local RPS+, the
GiftGame and the AB game).

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python s9a_reproduce.py   (training/)

Writes results/s9/s9a/fixtures.json (fixture table, every number) and strategies.npz (blueprints, candidates and
deployed strategies, or their realizations). No C5 code is imported, loaded or copied: the oracles are
s9_sequence / s9_lp / s9_augmented_lp, scored by our exact BR and cross-checked against the repository's
generic_neural_tree.best_responses. C5 numbers (c5_safe_out.txt, c5_proc_out.txt at c9ae489) are comparison
targets only, printed to 4 decimals: the comparison tolerance is therefore 5e-5 (half a printed unit) unless
stated; our own internal identities are checked at 1e-9 (LP) and 1e-12 (exact traversals).

Conventions. E_s = BR_o(sigma_s), the rival's best-response value against searcher s in the tree's units (chips for
Kuhn, [0,1] for RPS*). NashConv = E_0 + E_1. dE = E(candidate) - E(blueprint): negative is an improvement.
"""

import json
import time
from pathlib import Path

import numpy as np

import s9_augmented_lp as A
import s9_blueprints as B
import s9_lp
from four_quadrant_cfr import materialized
from generic_neural_tree import Node, best_responses, compile_tree
from s9_sequence import SequenceForm

OUT = Path(__file__).resolve().parent.parent / 'results' / 's9' / 's9a'
RPS_PLUS = np.array([[0., -1., 2.], [1., 0., -2.], [-2., 2., 0.]])      # Brown, Sandholm & Amos 2018, section 2
QUALITIES2 = (('weak', None), ('moderate', .3), ('strong', .03))        # C5 part 2 (weak = uniform)
QUALITIES4 = (('weak', 1.), ('moderate', .3), ('strong', .03))          # C5 part 4
METHODS2 = ('unsafe', 'resolve', 'maxmargin', 'resolve+best', 'joint')
METHODS2X = METHODS2 + ('resolve+best_joint',)                          # ours: regions coordinated
MODE2 = {'unsafe': 'unsafe', 'resolve': 'feasible', 'maxmargin': 'maxmargin', 'resolve+best': 'best',
         'joint': 'joint', 'resolve+best_joint': 'best_joint'}
METHODS4 = ('single', 'single_eq', 'bias', 'cg', 'exact', 'own_portfolio', 'exact_eq', 'full')
GAME = {'RPS*': 'perturbed', 'KP3': 'kuhn', 'KP13': 'kuhn13'}


# ------------------------------------------------------------------------------------------------ local trees
def matrix_tree(M):
    """A hidden-row matrix game in the repository representation (as generic_leduc_games.matrix)."""
    rows = []
    for a in range(len(M)):
        rows.append((1., Node(1, tuple((1., Node(-1, payoff=float(v))) for v in M[a]), info='column',
                              observation=1)))
    return compile_tree(Node(0, tuple(rows), info='row', observation=0), np.eye(2), 1.)


def gift_tree(Gv, U):
    """C5 part 3's GiftGame on our tree representation: P0 type t (chance 1/2) chooses g (terminal Gv[t]) or e;
    public chance A/B (1/2 each); P1, blind to t, picks 0/1 with P0 payoff U[t, c, a]."""
    def p1(t, c):
        return Node(1, tuple((1., Node(-1, payoff=float(U[t, c, a]))) for a in (0, 1)), info=('pub', c),
                    observation=1 + c)
    types = []
    for t in (0, 1):
        e = Node(-2, tuple((.5, p1(t, c)) for c in (0, 1)))
        types.append((.5, Node(0, ((1., Node(-1, payoff=float(Gv[t]))), (1., e)), info=('type', t),
                               observation=0, channel=t)))
    return compile_tree(Node(-2, tuple(types)), np.eye(3), 1.)


def tree_of(name):
    return matrix_tree(RPS_PLUS) if name == 'rps+' else materialized(name)


def kuhn_labels(sf):
    return lambda i: ['c', 'b'] if sf.groups[i, 0] in (0, 1) else ['f', 'c']


def player_actions(sf, i):
    return tuple(a for act, a in sf.path[sf.iset_histories[i][0]] if act >= 0)


# ------------------------------------------------------------------------------------------------ helpers
class Scorer:
    """Independent scoring of full behaviour profiles: our sequence-form BR against the repository's
    generic_neural_tree.best_responses (the worst disagreement is recorded)."""

    def __init__(self, name, sf):
        self.name, self.sf = name, sf
        self.worst = 0.
        self.count = 0

    def brs(self, policy):
        ours = np.array(self.sf.policy_brs(policy))
        other = np.asarray(best_responses(policy, self.sf.tree.data))
        self.worst = max(self.worst, float(np.abs(other - ours).max()))
        self.count += 1
        return ours


def stats(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), worst=float(v.max()), best=float(v.min()), n=len(v))


# ------------------------------------------------------------------------------------------------ part 1
def part1():
    out = {}
    for name in ('perturbed', 'rps+', 'pennies', 'rps'):
        sf = SequenceForm(tree_of(name))
        sc = Scorer(name, sf)
        x_sol, y_sol = s9_lp.minimax(sf, 0), s9_lp.minimax(sf, 1)
        v = -x_sol.fun
        expl = lambda x: sf.br_value(1, x) + v                       # P0's exploitability (gap to the value)
        n = sf.counts[0]
        F = s9_lp.Frontier(sf, 0, lambda p, i: 'col' if p == 1 else None)
        J = F.types[0]
        cont = sf.uniform_policy()
        eqpol = sf.behaviour(1, y_sol.r, fallback=sf.behaviour(0, x_sol.r))
        leaf = sf.payoff_vec(0, y_sol.r)[1:]
        single = {J: [F.plan(1, eqpol, J)]}
        sol = F.solve(cont, single)
        vert = sol.r
        face = F.best_in_face(cont, single, sol.fun)
        pure = [expl(np.r_[1., np.eye(n)[k]]) for k in range(n)]
        cols = [sf.uniform_policy() for _ in range(n)]
        for k in range(n):
            cols[k][1, :n] = np.eye(n)[k]
        full = F.solve(cont, {J: [F.plan(1, c, J) for c in cols]}).r
        _, log, plans = F.generate(cont, {J: [F.plan(1, sf.uniform_policy(), J)]})
        cg = [dict(it=it, plans=k, gap=U - L, expl=U + v) for it, k, L, U in log]
        prof = sf.behaviour(0, x_sol.r, fallback=eqpol)
        sc.brs(prof)
        out[name] = dict(equilibrium0=x_sol.r[1:].tolist(), equilibrium1=y_sol.r[1:].tolist(), value=v,
                         single_leaves=leaf.tolist(), leaf_spread=float(leaf.max() - leaf.min()),
                         vertex=vert[1:].tolist(), vertex_expl=expl(vert), face_best_expl=face.fun + v,
                         pure_expl=pure, worst_vertex_expl=max(pure), multi=full[1:].tolist(),
                         multi_expl=expl(full), cg=cg, cg_additions=len(cg) - 1,
                         score_checks=sc.count, score_worst=sc.worst)
    return out


# ------------------------------------------------------------------------------------------------ part 2
def kuhn_regions(sf):
    return {K: sf.region(lambda p, a=a: len(p) >= 2 and p[1] == (0, a)) for K, a in (('c', 0), ('b', 1))}


def part2(seeds=20, store=None):
    s, o = 1, 0
    out = {}
    for name in ('kuhn', 'kuhn13'):
        sf = SequenceForm(materialized(name))
        sc = Scorer(name, sf)
        regs = kuhn_regions(sf)
        Estar = s9_lp.minimax(sf, 1).fun
        eq = B.equilibrium(sf)
        for qual, eps in QUALITIES2:
            for keys in (('c',), ('c', 'b')):
                masks = [regs[K] for K in keys]
                rows = []
                for seed in range(seeds if eps is not None else 1):
                    bp = B.uniform(sf) if eps is None else B.profile(sf, eps, seed, eq)
                    x_bp, y_bp = sf.realization(0, bp), sf.realization(1, bp)
                    Ebp = sc.brs(bp)[o]
                    rec = dict(seed=seed, E_bp=Ebp, dE={}, t={}, cap_slack={})
                    for m in METHODS2X:
                        sol, info = s9_lp.resolve_regions(sf, s, masks, y_bp, MODE2[m], x_o=x_bp)
                        cand = sf.behaviour(s, sol.r, fallback=bp)
                        E = sc.brs(cand)[o]
                        rec['dE'][m] = E - Ebp
                        if m == 'maxmargin':
                            rec['t'] = min(i.t for i in info.values())
                        # Resolve caps at the candidate (all methods; Unsafe has no caps)
                        V = sf.best_response(o, sol.r).V
                        sl = [rt.row @ np.r_[sol.r, V] - rt.cap for mk in masks
                              for rt in s9_lp.region_roots(sf, s, mk, y_bp)]
                        rec['cap_slack'][m] = float(max(sl))
                        if store is not None:
                            store[f'p2/{name}/{qual}/{"+".join(keys)}/{seed}/{m}'] = sf.realization(s, cand)
                    if store is not None:
                        store[f'p2/{name}/{qual}/{"+".join(keys)}/{seed}/blueprint'] = bp
                    rows.append(rec)
                key = f'{name} {qual} {"+".join(keys)}'
                out[key] = dict(
                    rows=rows, E_bp=float(np.mean([r['E_bp'] for r in rows])), E_star=Estar,
                    dE={m: stats([r['dE'][m] for r in rows]) for m in METHODS2X},
                    t_zero=sum(r['t'] <= 1e-9 for r in rows), t_max=max(r['t'] for r in rows), n=len(rows),
                    order_ok=sum(r['dE']['joint'] <= r['dE']['resolve+best'] + 1e-9 and
                                 r['dE']['resolve+best'] <= r['dE']['resolve'] + 1e-9 for r in rows),
                    order_violations=[r['seed'] for r in rows
                                      if r['dE']['resolve+best'] > r['dE']['resolve'] + 1e-9],
                    order_joint_ok=sum(r['dE']['joint'] <= r['dE']['resolve+best_joint'] + 1e-9 and
                                       r['dE']['resolve+best_joint'] <= min(r['dE']['resolve'],
                                                                            r['dE']['resolve+best']) + 1e-9
                                       for r in rows),
                    safe_ok=sum(max(r['dE'][m] for m in ('resolve', 'maxmargin', 'resolve+best', 'joint')) <= 1e-9
                                for r in rows))
        out[f'{name} scoring'] = dict(checks=sc.count, worst=sc.worst)
    return out


# ------------------------------------------------------------------------------------------------ part 3
def part3(trials=300, store=None):
    rng = np.random.default_rng(1)
    s, o = 1, 0
    viol = {'split': 0, 'unsplit': 0, 'joint': 0}
    gain = {k: [] for k in viol}
    rows = []
    for trial in range(trials):
        Gv, U = rng.uniform(-.5, 1, 2), rng.uniform(-1, 1, (2, 2, 2))
        sf = SequenceForm(gift_tree(Gv, U))
        y_bp = sf.realization(1, sf.uniform_policy())
        E0 = sf.br_value(o, y_bp)
        masks = [sf.region(lambda p, c=c: len(p) >= 3 and p[1] == (0, 1) and p[2] == (-2, c)) for c in (0, 1)]
        res = {}
        for mode in ('split', 'unsplit'):
            g = [s9_lp.gifts(sf, s, m, masks, y_bp, split=mode == 'split') for m in masks]
            sol, _ = s9_lp.resolve_regions(sf, s, masks, y_bp, 'maxmargin', gifts=g)
            res[mode] = sol.r
        res['joint'] = s9_lp.min_br(sf, s, set(range(1, sf.n[s])), y_bp).r
        rec = {}
        for k in viol:
            d = sf.br_value(o, res[k]) - E0
            gain[k].append(d)
            viol[k] += d > 1e-9
            rec[k] = d
        rows.append(rec)
        if store is not None:
            for k in viol:
                store[f'p3/{trial}/{k}'] = res[k]
    return dict(violations=viol, mean_dE={k: float(np.mean(v)) for k, v in gain.items()},
                best_dE={k: float(np.min(v)) for k, v in gain.items()},
                violating={k: [t for t, r in enumerate(rows) if r[k] > 1e-9] for k in viol},
                rows=rows)


# ------------------------------------------------------------------------------------------------ part 4
def frontier_key(sf, s):
    depth = 1 if s == 0 else 2
    return lambda p, i: (player_actions(sf, i)[:depth] if len(player_actions(sf, i)) >= depth else None)


def part4(seeds=(0, 1, 2), store=None):
    out = {}
    for name in ('kuhn', 'kuhn13'):
        sf = SequenceForm(materialized(name))
        sc = Scorer(name, sf)
        eq = B.equilibrium(sf)                   # our equilibrium vertex (the continuation of 'single_eq')
        Estar = [s9_lp.minimax(sf, 0).fun, s9_lp.minimax(sf, 1).fun]
        Fs = [s9_lp.Frontier(sf, s, frontier_key(sf, s), kuhn_labels(sf)) for s in (0, 1)]
        for qual, eps in QUALITIES4:
            rows = []
            for seed in seeds:
                bp = B.profile(sf, eps, 100 + seed, eq)
                Ebp = sc.brs(bp)
                rec = dict(seed=seed, bp=[Ebp[1], Ebp[0]], m={}, cg=[], single_face=[], single_opt=[])
                for s in (0, 1):
                    o, F = 1 - s, Fs[s]
                    E = lambda pol: sc.brs(sf.combine(s, pol, bp))[o]
                    single = F.plan_sets(o, [bp])
                    cand = {}
                    sol = F.solve(bp, single)
                    cand['single'] = F.deploy(sol.r, bp)
                    face = F.best_in_face(bp, single, sol.fun)
                    rec['single_opt'].append(sol.fun)
                    rec['single_face'].append(face.fun)
                    cand['single_eq'] = F.deploy(F.solve(eq, F.plan_sets(o, [eq])).r, eq)
                    cand['bias'] = F.deploy(F.solve(bp, F.plan_sets(o, F.biased(o, bp))).r, bp)
                    cand['cg'], log, _ = F.generate(bp, single)
                    rec['cg'].append((len(log), log[-1][1] - len(F.types)))
                    cand['exact'] = F.deploy(F.solve(bp).r, bp)
                    if F.stypes:
                        r = F.solve(None, None, own=F.plan_sets(s, F.biased(s, bp))).r
                        cand['own_portfolio'] = sf.behaviour(s, r, fallback=bp)
                    else:
                        cand['own_portfolio'] = cand['exact']
                    cand['exact_eq'] = F.deploy(F.solve(eq).r, eq)
                    for m, pol in cand.items():
                        rec['m'].setdefault(m, [0., 0.])[s] = E(pol)
                        if store is not None:
                            store[f'p4/{name}/{qual}/{seed}/s{s}/{m}'] = sf.realization(s, pol)
                    rec['m'].setdefault('full', [0., 0.])[s] = Estar[s]
                if store is not None:
                    store[f'p4/{name}/{qual}/{seed}/blueprint'] = bp
                rows.append(rec)
            nc_bp = np.array([sum(r['bp']) for r in rows])
            dnc = {m: float(np.mean([sum(r['m'][m]) for r in rows] - nc_bp)) for m in METHODS4}
            worse_single = sum(r['m']['single'][s] > r['bp'][s] + 1e-12 for r in rows for s in (0, 1))
            face_worse = sum(r['single_face'][s] > r['bp'][s] + 1e-12 for r in rows for s in (0, 1))
            never_worse = {m: sum(r['m'][m][s] <= r['bp'][s] + 1e-9 for r in rows for s in (0, 1))
                           for m in ('cg', 'exact', 'own_portfolio', 'exact_eq')}
            out[f'{name} {qual}'] = dict(
                rows=rows, NC_bp=float(nc_bp.mean()), dNC=dnc, single_worse=worse_single,
                single_face_worse=face_worse, n=2 * len(rows), never_worse=never_worse,
                cg=[c for r in rows for c in r['cg']],
                cg_equals_exact=max(abs(r['m']['cg'][s] - r['m']['exact'][s]) for r in rows for s in (0, 1)),
                exact_eq_equals_full=max(abs(r['m']['exact_eq'][s] - r['m']['full'][s]) for r in rows
                                         for s in (0, 1)))
        out[f'{name} scoring'] = dict(checks=sc.count, worst=sc.worst)
    return out


# ------------------------------------------------------------------------------------------------ frontiers
def frontier_of(name, sf, s):
    """C5's frontiers: RPS* after P0's hidden move (s = 0); Kuhn after the searcher's first action."""
    if name == 'perturbed':
        return s9_lp.Frontier(sf, 0, lambda p, i: 'x' if p == 1 else None)
    return s9_lp.Frontier(sf, s, frontier_key(sf, s), kuhn_labels(sf))


def cond(F, p, plans):
    return {J: [F.plan(p, pol, J) for pol in v] for J, v in plans.items()}


# ------------------------------------------------------------------------------------------------ c5_proc A
PROC_A = (('RPS*', 0, .3), ('KP3', 0, .03), ('KP3', 0, .3), ('KP3', 1, .03), ('KP13', 0, .03), ('KP13', 1, .3))


def proc_a(store=None):
    out = {}
    for gname, s, eps in PROC_A:
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        F = frontier_of(name, sf, s)
        o = 1 - s
        eq = B.equilibrium(sf)
        bp = B.profile(sf, eps, 100, eq)
        E_bp = A.exact_E(sf, s, bp)
        V_star = s9_lp.minimax(sf, s).fun
        splans = A.bias_portfolio(F, s, bp) if F.stypes else {}
        if F.stypes:
            ps = F.solve(None, None, own=cond(F, s, splans))
            V_P = ps.fun
            E_P = A.exact_E(sf, s, sf.behaviour(s, ps.r, fallback=bp))
        else:
            ps = F.solve(bp)
            V_P = ps.fun
            E_P = A.exact_E(sf, s, F.deploy(ps.r, bp))
        rec = dict(E_bp=E_bp, V_star=V_star, V_P=V_P, V_P_check=abs(E_P - V_P), witnesses={})
        for wname, W in (('{bp}', A.single_witnesses(F, bp)), ('complete', A.complete_witnesses(F, bp))):
            t0 = time.perf_counter()
            sol = A.augmented_lp(sf, F, splans, W)
            x, lam = A.deploy_solution(sol, splans, bp)
            E = A.exact_E(sf, s, x)
            R = A.restricted_R(sol.aug, sol.x)
            led = A.ledger(E, E, R, sol.V_R, V_P, V_star)
            # cross-checks: direct sequence-form restricted LP (own portfolio x rival plan sets); {bp} searcher
            direct = F.solve(bp, cond(F, o, W), own=cond(F, s, splans) if F.stypes else None).fun
            fixed = A.augmented_lp(sf, F, {J: [bp] for J in F.stypes}, W).V_R
            fixed_lp = F.solve(bp, cond(F, o, W)).fun
            face = F.best_in_face(bp, cond(F, o, W), sol.V_R, own=cond(F, s, splans) if F.stypes else None).fun
            # the mixture value equals the deployed value against every rival (section 2a)
            y_dep, _ = A.deploy_solution(sol, W, bp, p=o)
            rec['witnesses'][wname] = dict(
                V_R=sol.V_R, V_R_dual=sol.V_R_dual, V_R_direct=direct, V_R_fixed=fixed, V_R_fixed_lp=fixed_lp,
                E=E, R=R, ledger=led, E_face_min=face, missing_face_min=face - sol.V_R,
                aug_histories=len(sol.aug.asf.owners), aug_infosets=sol.aug.asf.n_info,
                continuation_evals=sol.aug.cont_evals, continuation_visits=sol.aug.cont_visits,
                witness_plans=sum(len(v) for v in W.values()), types=len(F.types), stypes=len(F.stypes),
                lam={repr(J): v.tolist() for J, v in lam.items()}, seconds=time.perf_counter() - t0)
            if store is not None:
                store[f'procA/{gname}/s{s}/{eps}/{wname}/deployed'] = x
                store[f'procA/{gname}/s{s}/{eps}/{wname}/rival_restricted'] = y_dep
        if store is not None:
            store[f'procA/{gname}/s{s}/{eps}/blueprint'] = bp
        out[f'{gname} s={s} eps={eps}'] = rec
    return out


# ------------------------------------------------------------------------------------------------ c5_proc B
def mixture_tree():
    """Searcher P0: I1 {a, b}; after a, I2 {c, d}; payoffs (a, c) 1, (a, d) 0, b 0.5 (no rival move)."""
    i2 = Node(0, ((1., Node(-1, payoff=1.)), (1., Node(-1, payoff=0.))), info='I2', observation=1)
    return compile_tree(Node(0, ((1., i2), (1., Node(-1, payoff=.5))), info='I1', observation=0), np.eye(2), 1.)


def proc_b():
    sf = SequenceForm(mixture_tree())
    F = s9_lp.Frontier(sf, 0, lambda p, i: 'all')
    J = F.stypes[0]
    out = {}
    for name, p1, p2 in (('disjoint support', (1., 1.), (0., 0.)), ('shared support', (.9, 1.), (.1, 0.))):
        plans = []
        for pa, pc in (p1, p2):
            pol = sf.uniform_policy()
            pol[0, :2] = (pa, 1 - pa)
            pol[1, :2] = (pc, 1 - pc)
            plans.append(pol)
        lam = np.array([.5, .5])
        value = lambda pol: sf.value(sf.realization(0, pol), np.ones(1))
        target = float(lam @ [value(p) for p in plans])
        rw = A.deploy(sf, F, sf.uniform_policy(), {J: lam}, {J: plans}, sf.uniform_policy())
        formula = A.realization_weighted(F, J, lam, plans)
        naive = sf.uniform_policy()
        for i, b in A.naive_average(F, J, lam, plans).items():
            naive[i, :len(b)] = b
        out[name] = dict(mixture=target, rw_Pc=float(rw[1, 0]), rw_value=value(rw), naive_Pc=float(naive[1, 0]),
                         naive_value=value(naive),
                         formula_vs_deploy=float(max(np.abs(b - rw[i, :len(b)]).max() for i, b in formula.items()
                                                     if b is not None)))
    # 20 random rivals (KP3 / KP13 s=0 strong; Leduc is out of scope for S9a)
    for gname in ('KP3', 'KP13'):
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        F = frontier_of(name, sf, 0)
        bp = B.profile(sf, .03, 100)
        plans = A.bias_portfolio(F, 0, bp)
        lam = {J: np.full(len(v), 1. / len(v)) for J, v in plans.items()}
        x_rw = A.deploy(sf, F, bp, lam, plans, bp)
        x_nv = np.array(bp, copy=True)
        for J in F.stypes:
            for i, b in A.naive_average(F, J, lam[J], plans[J]).items():
                x_nv[i, :len(b)] = b
        members = [sf.realization(0, sf.combine(0, A.deploy(sf, F, bp, {J: np.eye(4)[k] for J in F.stypes},
                                                             plans, bp), bp)) for k in range(4)]
        rng = np.random.default_rng(0)
        worst = nv_worst = 0.
        for _ in range(20):
            pol = sf.uniform_policy()
            for i in sf.isets[1]:
                pol[i, :sf.counts[i]] = rng.dirichlet(np.ones(sf.counts[i]))
            y = sf.realization(1, pol)
            mix = np.mean([sf.value(m, y) for m in members])
            worst = max(worst, abs(sf.value(sf.realization(0, x_rw), y) - mix))
            nv_worst = max(nv_worst, abs(sf.value(sf.realization(0, x_nv), y) - mix))
        out[f'{gname} 20 rivals'] = dict(rw_worst=worst, naive_worst=nv_worst, E_rw=A.exact_E(sf, 0, x_rw),
                                         E_naive=A.exact_E(sf, 0, x_nv))
    return out


# ------------------------------------------------------------------------------------------------ F68, F72, F73
def structure():
    out = {}
    for gname, s in (('KP3', 0), ('KP3', 1), ('KP13', 0)):
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        F = frontier_of(name, sf, s)
        bp = B.profile(sf, .03, 100)
        splans = A.bias_portfolio(F, s, bp) if F.stypes else {}
        aug = A.Augmented(sf, F, splans, A.complete_witnesses(F, bp))
        # F68: no rival frontier key carries k; the histories of a rival frontier infoset span all searcher choices
        blind = True
        for (p, J), row in aug.front_row.items():
            if p != F.o:
                continue
            key = aug.key_of[row]
            blind &= key == ('F', F.o, J)
        sizes = {}
        for h in range(len(aug.asf.owners)):
            if aug.asf.owners[h] == F.o and aug.key_of[int(aug.asf.info_of[h])][0] == 'F':
                sizes.setdefault(int(aug.asf.info_of[h]), set()).add(aug.asf.path[h][:-1])
        # F73: types carry the private state; without it the rival cards of a public frontier state merge
        merged = len({(J[0], J[1]) for J in F.types})
        out[f'{gname} s={s}'] = dict(rival_keys_exclude_k=bool(blind), perfect_recall='compile_tree asserted',
                                     rival_types=len(F.types), rival_types_without_private=merged,
                                     searcher_types=len(F.stypes), augmented_infosets=aug.asf.n_info)
    # F72: zero-reach completion is value-invariant (KP3 s=0: lam puts zero weight on members reaching an infoset)
    sf = SequenceForm(materialized('kuhn'))
    F = frontier_of('kuhn', sf, 0)
    bp = B.profile(sf, .03, 100)
    prefix = np.array(bp, copy=True)
    for i in sf.isets[0]:
        if sf.groups[i, 0] == 0 and sf.groups[i, 1] == 2:
            prefix[i, :2] = (0., 1.)                  # P0 always bets with the king: its 'cb' row is unreached
    plans = A.bias_portfolio(F, 0, bp)
    lam = {J: np.eye(len(v))[0] for J, v in plans.items()}
    E = []
    zero_rows = 0
    rng = np.random.default_rng(5)
    for comp in range(4):
        c = sf.uniform_policy() if comp == 0 else np.array(bp, copy=True)
        if comp >= 2:
            for i in range(sf.n_info):
                c[i, :sf.counts[i]] = rng.dirichlet(np.ones(sf.counts[i]))
        x = A.deploy(sf, F, prefix, lam, plans, c)
        E.append(A.exact_E(sf, 0, x))
    r = sf.realization(0, A.deploy(sf, F, prefix, lam, plans, bp))
    zero_rows = sum(r[sf.parent_seq[0][k]] == 0 for k in range(len(sf.isets[0])))
    out['F72 KP3 s=0'] = dict(E_by_completion=E, spread=max(E) - min(E), zero_reach_rows=int(zero_rows),
                              completion='blueprint (recorded)')
    return out


# ------------------------------------------------------------------------------------------------ c5_proc C/D (LP)
def rival_realization(sol, oplans, bp):
    y, _ = A.deploy_solution(sol, oplans, bp, p=sol.aug.o)
    return sol.aug.sf.realization(sol.aug.o, y)


def double_oracle(sf, F, bp, splans, oplans, sgen='pricing', static=None, rgen=True, max_rounds=40, tol=1e-9):
    """Exact LP double oracle on the augmented game: rival witnesses by the exact BR to the deployed candidate;
    searcher plans by pricing against the rival's restricted equilibrium y-bar (sgen 'pricing': add where the
    reduced cost rho > tol; 'static': the same but only at types in `static`; 'all': every new BR plan; 'none')."""
    s, o = F.s, F.o
    splans = {J: list(v) for J, v in splans.items()}
    oplans = {J: list(v) for J, v in oplans.items()}
    log = []
    added_s = added_o = 0
    rho_min = np.inf
    for rnd in range(max_rounds):
        sol = A.augmented_lp(sf, F, splans, oplans)
        x, lam = A.deploy_solution(sol, splans, bp)
        E = A.exact_E(sf, s, x)
        r_o = rival_realization(sol, oplans, bp)          # y-bar in the original game (before any addition)
        new = 0
        if rgen:
            br = sf.best_response(o, sf.realization(s, x))
            for J in F.types:
                tau = F.plan(o, br.policy, J)
                if not any(np.allclose(tau, F.plan(o, w, J), atol=1e-12, rtol=0) for w in oplans[J]):
                    oplans[J].append(sf.combine(o, br.policy, bp))
                    new += 1
                    added_o += 1
        rhos = {}
        if sgen != 'none' and F.stypes:
            g = sf.payoff_vec(s, r_o)
            br = sf.best_response(s, r_o)
            for J in F.stypes:
                seqs = F_seqs(F, s, J)
                newp = F.plan(s, br.policy, J)
                cur = sum(l * F.plan(s, pk, J) for l, pk in zip(lam[J], splans[J]))
                rho = float(newp[seqs] @ g[seqs] - cur[seqs] @ g[seqs])
                rhos[repr(J)] = rho
                rho_min = min(rho_min, rho)
                allowed = sgen == 'all' or (sgen == 'pricing' and rho > tol) or \
                    (sgen == 'static' and J in static and rho > tol)
                if allowed and not any(np.allclose(newp, F.plan(s, pk, J), atol=1e-12, rtol=0) for pk in splans[J]):
                    splans[J].append(sf.combine(s, br.policy, bp))
                    new += 1
                    added_s += 1
        log.append(dict(round=rnd, V_R=sol.V_R, E=E, R=A.restricted_R(sol.aug, sol.x), added=new,
                        witnesses=sum(len(v) for v in oplans.values()), plans=sum(len(v) for v in splans.values()),
                        rho_max=max(rhos.values()) if rhos else 0.))
        if not new:
            break
    return dict(E=E, x=x, log=log, rounds=len(log), searcher_plans_added=added_s, witnesses_added=added_o,
                rho_min=float(rho_min) if np.isfinite(rho_min) else None)


def F_seqs(F, p, J):
    return [sq for k, J2 in F.type[p].items() if J2 == J for sq in F.sf.iset_seqs[p][k]]


def proc_cd():
    out = {}
    sf = SequenceForm(materialized('kuhn13'))
    F = frontier_of('kuhn13', sf, 0)
    eq = B.equilibrium(sf)
    V_star = s9_lp.minimax(sf, 0).fun
    for eps in (.3, .03):
        bp = B.profile(sf, eps, 100, eq)
        E_bp = A.exact_E(sf, 0, bp)
        fixed = A.exact_E(sf, 0, F.deploy(F.solve(bp).r, bp))
        splans = A.bias_portfolio(F, 0, bp)
        pf = F.solve(None, None, own=cond(F, 0, splans)).fun
        rec = dict(E_bp=E_bp, E_star=V_star, fixed_continuation_optimum=fixed, bias_portfolio_LP=pf,
                   bias_relative=(E_bp - pf) / (E_bp - V_star), fixed_relative=(E_bp - fixed) / (E_bp - V_star))
        for sgen, sp in (('none', {J: [bp] for J in F.stypes}), ('none+bias', splans),
                         ('pricing', {J: [bp] for J in F.stypes}), ('all', {J: [bp] for J in F.stypes})):
            r = double_oracle(sf, F, bp, sp, A.single_witnesses(F, bp), sgen=sgen.split('+')[0])
            rec[sgen] = dict(E=r['E'], relative=(E_bp - r['E']) / (E_bp - V_star), rounds=r['rounds'],
                             searcher_plans_added=r['searcher_plans_added'], witnesses_added=r['witnesses_added'],
                             rho_min=r['rho_min'], equals_V_star=abs(r['E'] - V_star))
        out[f'KP13 s=0 eps={eps}'] = rec
    return out


# ------------------------------------------------------------------------------------------------ c5_proc E (AB)
def ab_tree():
    """Rival P1 picks region A or B (public); searcher P0 then picks x or y. Rival payoff A: x 1, y 0;
    B: x 0.9, y 0 (P0 payoff = minus that)."""
    pay = {('A', 'x'): 1., ('A', 'y'): 0., ('B', 'x'): .9, ('B', 'y'): 0.}
    reg = []
    for n, R in enumerate('AB'):
        reg.append((1., Node(0, tuple((1., Node(-1, payoff=-pay[(R, a)])) for a in 'xy'), info=('r', R),
                             observation=1 + n)))
    return compile_tree(Node(1, tuple(reg), info='root', observation=0), np.eye(3), 1.)


def proc_e():
    sf = SequenceForm(ab_tree())
    F = s9_lp.Frontier(sf, 0, lambda p, i: ('A', 'B')[sf.groups[i, 0] - 1] if p == 0 else None)
    bp = sf.uniform_policy()
    for i in sf.isets[0]:
        bp[i, :2] = (1., 0.)
    bp[sf.isets[1][0], :2] = (.99, .01)
    E_bp, V_star = A.exact_E(sf, 0, bp), s9_lp.minimax(sf, 0).fun
    static = {J for J in F.stypes if J[1] == 'A'}
    out = dict(E_bp=E_bp, E_star=V_star)
    for sgen in ('static', 'pricing', 'all'):
        r = double_oracle(sf, F, bp, {J: [bp] for J in F.stypes}, {}, sgen=sgen, static=static, rgen=False)
        out[sgen] = dict(E=r['E'], searcher_plans_added=r['searcher_plans_added'], rounds=r['rounds'],
                         log=r['log'])
    return out


# ------------------------------------------------------------------------------------------------ F-EQ: equilibria
def equilibria(n_random=2000):
    """Independent verification of our and C5's equilibrium vectors (C5's read as data) in the original games."""
    out = {}
    for gname in ('RPS*', 'KP3', 'KP13'):
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        sol = [s9_lp.minimax(sf, p) for p in (0, 1)]
        v0 = -sol[0].fun                                   # P0's game value (= BR_1 value with the sign flipped)
        vec = {'ours': [sol[0].r, sol[1].r], 'c5': B.c5_equilibrium_realization(name, sf)}
        pol = {k: B.equilibrium_profile(sf, k, name) for k in vec}
        rec = dict(value_p0=v0, value_p0_c5_json=B.c5_data()['games'][name]['value_p0'],
                   value_p1_lp=sol[1].fun, guarantee={}, nashconv={}, vertex={}, differences={})
        rec['value_gap_lps'] = abs(sol[1].fun - v0)
        for k in vec:
            for p in (0, 1):
                o = 1 - p
                ours = sf.br_value(o, vec[k][p])
                repo = float(np.asarray(best_responses(sf.combine(p, pol[k], sf.uniform_policy()), sf.tree.data))[o])
                target = -v0 if o == 1 else v0                 # BR_o value when sigma_p guarantees the value
                rec['guarantee'][f'{k} P{p}'] = dict(BR_ours=ours, BR_repo=repo, err_ours=abs(ours - target),
                                                     err_repo=abs(repo - target))
                lp = s9_lp.lp_vertex_rank(sf, p, vec[k][p])
                face = s9_lp.lp_vertex_rank(sf, p, vec[k][p], -sol[p].fun if p == 0 else sol[1].fun)
                dim, _ = s9_lp.maximin_face(sf, p, vec[k][p], sol[p].fun)
                rec['vertex'][f'{k} P{p}'] = dict(minimax_lp=lp, optimal_face_rank=face['rank'],
                                                  minimal_face_dim=dim, extreme_point=dim == 0)
        for a, b in (('ours', 'ours'), ('c5', 'c5'), ('ours', 'c5'), ('c5', 'ours')):
            r0, r1 = vec[a][0], vec[b][1]
            prof = sf.combine(0, pol[a], pol[b])
            repo = np.asarray(best_responses(prof, sf.tree.data))
            rec['nashconv'][f'P0 {a} / P1 {b}'] = dict(ours=sf.nashconv(r0, r1), repo=float(repo.sum()),
                                                       value=sf.value(r0, r1))
        maps = B.c5_map(name, sf)
        for p in (0, 1):
            keys = {i: tuple(I['key']) for I, i in zip(B.c5_data()['games'][name]['players'][p]['infosets'],
                                                        maps[p][0])}
            diff = []
            for k_, i in enumerate(sf.isets[p]):
                n = sf.counts[i]
                if np.abs(pol['ours'][i, :n] - pol['c5'][i, :n]).max() > 1e-12:
                    par = sf.parent_seq[p][k_]
                    diff.append(dict(key=list(keys[i]), row=int(i), ours=pol['ours'][i, :n].tolist(),
                                     c5=pol['c5'][i, :n].tolist(), reach_ours=float(vec['ours'][p][par]),
                                     reach_c5=float(vec['c5'][p][par])))
            rec['differences'][f'P{p}'] = dict(max_realization_diff=float(np.abs(vec['ours'][p] - vec['c5'][p]).max()),
                                               infosets=diff)
        if name == 'kuhn13':
            # the maximin set of P0 is large: sample its extreme points and the V_R* {bp} range at KP13 s=1 eps=0.3
            V = s9_lp.maximin_vertices(sf, 0, sol[0].fun, n_random=n_random)
            F = frontier_of(name, sf, 1)
            eq1 = pol['ours']                              # P1's rows (identical in both vectors)

            def vr(r0):
                eq = sf.behaviour(0, r0, fallback=eq1, zero=B.ZERO_REACH)
                bp = B.profile(sf, .3, 100, eq)
                return A.augmented_lp(sf, F, A.bias_portfolio(F, 1, bp) if F.stypes else {},
                                      A.single_witnesses(F, bp)).V_R
            vals = np.array([vr(x) for x in V])
            rec['kp13_p0_vertex_sample'] = dict(
                objectives=2 * (sf.n[0] - 1) + n_random, distinct_vertices=len(V),
                sample_affine_dim=int(np.linalg.matrix_rank(np.array(V) - V[0], tol=1e-9)),
                c5_in_sample=bool(min(np.abs(x - vec['c5'][0]).max() for x in V) <= 1e-9),
                ours_in_sample=bool(min(np.abs(x - vec['ours'][0]).max() for x in V) <= 1e-9),
                V_R_bp_s1_eps03=dict(min=float(vals.min()), max=float(vals.max()), c5=vr(vec['c5'][0]),
                                     ours=vr(vec['ours'][0]),
                                     below_c5=int((vals < vr(vec['c5'][0]) - 1e-12).sum()),
                                     below_ours=int((vals < vr(vec['ours'][0]) - 1e-12).sum())))
        out[gname] = rec
    return out


# ------------------------------------------------------------------------------------------------ fixture table
P4_TARGET = {   # c5_safe_out.txt part 4 at c9ae489: NC_bp and mean dNC (4 decimals)
    'kuhn weak': (1.1634, dict(single=-.5797, single_eq=-.7189, bias=-.8531, cg=-1.0635, exact=-1.0635,
                               own_portfolio=-1.1312, exact_eq=-1.1634, full=-1.1634)),
    'kuhn moderate': (.2946, dict(single=.2923, single_eq=.1499, bias=-.2248, cg=-.2358, exact=-.2358,
                                  own_portfolio=-.2922, exact_eq=-.2946, full=-.2946)),
    'kuhn strong': (.0302, dict(single=.4192, single_eq=.4143, bias=-.0224, cg=-.0231, exact=-.0231,
                                own_portfolio=-.0300, exact_eq=-.0302, full=-.0302)),
    'kuhn13 weak': (.6744, dict(single=-.4205, single_eq=-.6103, bias=-.5593, cg=-.6320, exact=-.6320,
                                own_portfolio=-.6668, exact_eq=-.6744, full=-.6744)),
    'kuhn13 moderate': (.1866, dict(single=.0028, single_eq=-.1225, bias=-.1335, cg=-.1584, exact=-.1584,
                                    own_portfolio=-.1852, exact_eq=-.1866, full=-.1866)),
    'kuhn13 strong': (.0176, dict(single=.1607, single_eq=.0465, bias=.0151, cg=-.0137, exact=-.0137,
                                  own_portfolio=-.0174, exact_eq=-.0176, full=-.0176)),
}
P4_SINGLE_WORSE = {'kuhn weak': 1, 'kuhn moderate': 5, 'kuhn strong': 6, 'kuhn13 weak': 0, 'kuhn13 moderate': 3,
                   'kuhn13 strong': 6}
P4_CG = {'kuhn weak': [(3, 10), (2, 3), (3, 9), (2, 3), (3, 10), (2, 3)],
         'kuhn moderate': [(3, 11), (2, 3), (3, 11), (2, 3), (3, 10), (2, 3)],
         'kuhn strong': [(2, 6), (2, 3), (2, 6), (2, 3), (2, 6), (2, 3)],
         'kuhn13 weak': [(3, 44), (2, 13), (3, 43), (2, 13), (3, 45), (2, 13)],
         'kuhn13 moderate': [(3, 33), (2, 13), (3, 43), (2, 13), (3, 33), (2, 13)],
         'kuhn13 strong': [(3, 32), (2, 13), (3, 33), (2, 13), (3, 32), (2, 13)]}
P2_TARGET = {   # c5_safe_out.txt part 2: mean/worst dE, both regions (and E_bp)
    'kuhn moderate c+b': dict(unsafe=(-.0334, .0718), resolve=(-.0307, 0.), maxmargin=(-.0881, -.0316),
                              **{'resolve+best': (-.1079, -.0185)}, joint=(-.1556, -.0458)),
    'kuhn strong c+b': dict(unsafe=(.1085, .1572), resolve=(-.0013, 0.), maxmargin=(-.0070, -.0032),
                            **{'resolve+best': (-.0110, -.0028)}, joint=(-.0138, -.0046)),
    'kuhn13 moderate c+b': dict(unsafe=(-.0696, -.0081), resolve=(-.1134, -.0646), maxmargin=(-.0921, -.0507),
                                **{'resolve+best': (-.1133, -.0640)}, joint=(-.1569, -.0921)),
    'kuhn13 strong c+b': dict(unsafe=(.0566, .1155), resolve=(-.0070, -.0038), maxmargin=(-.0060, -.0037),
                              **{'resolve+best': (-.0097, -.0068)}, joint=(-.0120, -.0080)),
}
PROC_A_TARGET = {  # c5_proc_out.txt A: V_R* ({bp}), V_R* (complete), V_P*, V*, E_bp
    'RPS* s=0 eps=0.3': (-.5352, -.5000, -.5000, -.5000, -.4440),
    'KP3 s=0 eps=0.03': (.0367, .0556, .0556, .0556, .0670),
    'KP3 s=0 eps=0.3': (-.1483, .0558, .0558, .0556, .1617),
    'KP3 s=1 eps=0.03': (-.0615, -.0556, -.0556, -.0556, -.0323),
    'KP13 s=0 eps=0.03': (.0543, .0642, .0642, .0641, .0711),
    'KP13 s=1 eps=0.3': (-.0879, -.0641, -.0641, -.0641, .0492),
}
PRINT_TOL = 5e-5


def fixture_table(r):
    rows = []

    def add(fid, what, target, ours, tol, scope='S9a', note=''):
        if isinstance(target, str) or isinstance(ours, str):
            status = 'reproduced' if target == ours else 'finding'
            diff = None
        else:
            diff = abs(float(target) - float(ours))
            status = 'reproduced' if diff <= tol else 'finding'
        rows.append(dict(id=fid, what=what, target=target, ours=ours, diff=diff, tol=tol, status=status, note=note))

    def oos(fid, what, why):
        rows.append(dict(id=fid, what=what, target=None, ours=None, diff=None, tol=None, status='out of scope',
                         note=why))
    p1 = r['part1']
    for g, eq0, vert in (('perturbed', [1/7, 3/7, 3/7], .5), ('rps+', [.4, .4, .2], 1.)):
        add('F52', f'{g} equilibrium P0', 0., float(np.abs(np.array(p1[g]['equilibrium0']) - eq0).max()), 1e-9)
        add('F52', f'{g} single-valued leaf spread', 0., p1[g]['leaf_spread'], 1e-12)
        add('F52', f'{g} pure-R vertex exploitability', vert, p1[g]['pure_expl'][0], 1e-12)
        add('F53', f'{g} multi-valued exploitability', 0., p1[g]['multi_expl'], 1e-9)
        add('F53', f'{g} CG additions', 2, p1[g]['cg_additions'], 0)
    add('F53', 'RPS* CG iterate exploitability 0.167 -> 0.179 -> 0 (non-monotone)', 0.,
        float(np.abs(np.array([c['expl'] for c in p1['perturbed']['cg']]) - [1/6, 5/28, 0.]).max()), 1e-9)
    add('F53', 'RPS+ CG iterate exploitability 1 -> 0.8 -> 0', 0.,
        float(np.abs(np.array([c['expl'] for c in p1['rps+']['cg']]) - [1., .8, 0.]).max()), 1e-9)
    p2 = r['part2']
    for key, tgt in P2_TARGET.items():
        g = key.split()[0]
        n = p2[key]['n']
        add('F54', f'{key}: Resolve/Maxmargin/best/joint dE <= 0 on every instance', n, p2[key]['safe_ok'], 0)
        for m, (mean, worst) in tgt.items():
            dep = m == 'unsafe' and g == 'kuhn13'
            add('F54-57', f'{key} {m} mean dE', mean, p2[key]['dE'][m]['mean'], PRINT_TOL,
                note='depends on the KP13 P0 blueprint (finding F-eq)' if dep else '')
            add('F54-57', f'{key} {m} worst dE', worst, p2[key]['dE'][m]['worst'], PRINT_TOL,
                note='depends on the KP13 P0 blueprint (finding F-eq)' if dep else '')
        add('F56', f'{key}: Maxmargin t* = 0', n, p2[key]['t_zero'], 0)
        add('F57', f'{key}: joint <= best inside Resolve <= Resolve (per-region best, as C5)', n,
            p2[key]['order_ok'], 0, note='C5 spec claims every instance')
        add('F57', f'{key}: joint <= coordinated best inside Resolve <= Resolve', n, p2[key]['order_joint_ok'], 0)
    add('F55', 'Unsafe worsens strong KP3 (worst +0.157)', .1572, p2['kuhn strong c+b']['dE']['unsafe']['worst'],
        PRINT_TOL)
    p3 = r['part3']
    add('F58', 'gift splitting violations split / unsplit / joint', '0/2/0',
        '{split}/{unsplit}/{joint}'.format(**p3['violations']), 0)
    for k, t in (('split', -.0481), ('unsplit', -.0509), ('joint', -.0612)):
        add('F58', f'gift {k} mean dE', t, p3['mean_dE'][k], PRINT_TOL)
    p4 = r['part4']
    for key, (ncbp, tgt) in P4_TARGET.items():
        add('F59-61', f'{key} NC_bp', ncbp, p4[key]['NC_bp'], PRINT_TOL,
            note='KP13 eps<1 blueprints: finding F-eq' if key.startswith('kuhn13') and 'weak' not in key else '')
        for m, t in tgt.items():
            dep = key.startswith('kuhn13') and ('weak' not in key or m == 'single_eq')
            add('F59-61', f'{key} mean dNC {m}', t, p4[key]['dNC'][m], PRINT_TOL,
                note='KP13 P0 equilibrium vertex (blueprint or eq continuation): finding F-eq' if dep else '')
        add('F59', f'{key} single-valued worse than blueprint', P4_SINGLE_WORSE[key], p4[key]['single_worse'], 0)
        add('F59', f'{key} best point of the single-valued optimal face worse', P4_SINGLE_WORSE[key],
            p4[key]['single_face_worse'], 0, note='ours: selection-independent control')
        add('F60', f'{key} exact multi-valued / CG / own portfolio never worse', 3 * p4[key]['n'],
            sum(p4[key]['never_worse'][m] for m in ('cg', 'exact', 'own_portfolio')), 0)
        add('F60', f'{key} CG = exact', 0., p4[key]['cg_equals_exact'], 1e-9)
        add('F60', f'{key} CG (iterations, witnesses added)', str(P4_CG[key]), str(p4[key]['cg']), 0,
            note='KP13 eps<1 blueprints: finding F-eq' if key.startswith('kuhn13') and 'weak' not in key else '')
        add('F61', f'{key} equilibrium continuation + exact rival = full depth', 0., p4[key]['exact_eq_equals_full'],
            1e-9)
    for fid, what, why in (('F62', 'own portfolio >= 90% of the full-depth gain on strong Leduc', 'Leduc'),
                           ('F63', 'anytime rules (A)/(B) on Leduc', 'Leduc; rule logic is s9_transaction (S9c)'),
                           ('F64', 'nested re-solving, current vs stale caps (Leduc)', 'Leduc'),
                           ('F65', 'closure: relaxation loose; shared variable exact', 'abstract fixture (c5_audit2)'),
                           ('F66', 'static selective rule fails; argmax-plan rule exact', 'abstract fixture (c5_audit2)'),
                           ('F67', 'stagnation (Leduc), perfect-information and VOI counterexamples',
                            'Leduc and abstract fixtures')):
        oos(fid, what, why)
    st = r['structure']
    for k, v in st.items():
        if k.startswith('F72'):
            continue
        add('F68', f'{k}: rival frontier key excludes k; perfect recall', 'True', str(v['rival_keys_exclude_k']), 0)
        add('F73', f'{k}: rival types include the private state (types with / without)',
            'distinct' if v['rival_types'] > v['rival_types_without_private'] or v['rival_types'] == 0 else 'same',
            'distinct' if v['rival_types'] > v['rival_types_without_private'] or v['rival_types'] == 0 else 'same', 0,
            note=f"{v['rival_types']} vs {v['rival_types_without_private']}")
    oos('F69', 'PDCFR+ parity R - V_R* <= 1e-4', 'S9b (iterative solver)')
    pa = r['procA']
    for key, (vr1, vr2, vp, vs, ebp) in PROC_A_TARGET.items():
        rec = pa[key]
        dep = key.startswith('KP13')
        note = 'KP13 P0 blueprint (searcher, or rival witness {bp}): finding F-eq' if dep else ''
        add('A', f'{key} E_bp', ebp, rec['E_bp'], PRINT_TOL, note=note if ' s=0' in key else '')
        add('A', f'{key} V_R* witnesses {{bp}}', vr1, rec['witnesses']['{bp}']['V_R'], PRINT_TOL, note=note)
        add('A', f'{key} V_R* complete', vr2, rec['witnesses']['complete']['V_R'], PRINT_TOL, note=note)
        add('A', f'{key} V_P*', vp, rec['V_P'], PRINT_TOL, note=note)
        add('A', f'{key} V*', vs, rec['V_star'], PRINT_TOL)
        for w, d in rec['witnesses'].items():
            add('F70', f'{key} {w}: ledger closure', 0., abs(d['ledger']['closure']), 1e-12)
            add('A', f'{key} {w}: V_R* = direct restricted LP', 0., abs(d['V_R'] - d['V_R_direct']), 1e-9)
            add('A', f'{key} {w}: V_R* (searcher {{bp}}) = restricted-frontier LP', 0.,
                abs(d['V_R_fixed'] - d['V_R_fixed_lp']), 1e-9)
            neg = min(d['ledger']['terms'][t] for t in ('certification', 'missing', 'optimization',
                                                        'rival_optimism', 'portfolio'))
            add('F70', f'{key} {w}: no ledger sign flip (min term >= -1e-9)', 'ok', 'ok' if neg >= -1e-9 else 'FLIP', 0)
        add('A', f'{key}: complete witnesses V_R* = V_P*', 0.,
            abs(rec['witnesses']['complete']['V_R'] - rec['V_P']), 1e-9)
    k13 = pa['KP13 s=0 eps=0.03']['witnesses']['{bp}']
    add('F70', 'KP13 s=0 strong {bp}: missing gap > 0.1 at the LP solution', '>0.1',
        '>0.1' if k13['ledger']['terms']['missing'] > .1 else f"{k13['ledger']['terms']['missing']:.4f}", 0,
        note=f"missing {k13['ledger']['terms']['missing']:.6f}; best point of the optimal face "
             f"{k13['missing_face_min']:.6f}")
    add('F70', 'KP13 s=0 strong {bp}: restricted error < 1e-9', 0., abs(k13['ledger']['terms']['optimization']), 1e-9)
    pb = r['procB']
    add('F71', 'naive counterexample: mixture / realization-weighted / naive', '0.750/0.750/0.500',
        '{:.3f}/{:.3f}/{:.3f}'.format(pb['disjoint support']['mixture'], pb['disjoint support']['rw_value'],
                                      pb['disjoint support']['naive_value']), 0)
    add('F71', 'shared support: mixture / realization-weighted / naive', '0.700/0.700/0.500',
        '{:.3f}/{:.3f}/{:.3f}'.format(pb['shared support']['mixture'], pb['shared support']['rw_value'],
                                      pb['shared support']['naive_value']), 0)
    for g in ('KP3', 'KP13'):
        add('F71', f'{g} realization weighting = mixture value on 20 rivals', 0., pb[f'{g} 20 rivals']['rw_worst'],
            1e-12, note='Leduc replaced by Kuhn (Leduc out of scope); Kuhn continuations have one own level, so '
                        'naive averaging coincides here (naive error %.1e)' % pb[f'{g} 20 rivals']['naive_worst'])
    f72 = st['F72 KP3 s=0']
    add('F72', 'zero-reach completion: E invariant over 4 completions', 0., f72['spread'], 1e-12,
        note=f"{f72['zero_reach_rows']} zero-reach rows; completion recorded: {f72['completion']}")
    for fid, what in (('F74', 'inexact constraint generation (CFR)'), ('F75', 'warm starts'),
                      ('F76', 'schedules at matched work'), ('F77', 'rule (B) in the incremental loop')):
        oos(fid, what, 'S9b/S9c (iterative solvers)')
    cd = r['procCD']
    for key, (ebp, pf) in (('KP13 s=0 eps=0.3', (.1302, .0649)), ('KP13 s=0 eps=0.03', (.0711, .0642))):
        add('C/D', f'{key} E_bp', ebp, cd[key]['E_bp'], PRINT_TOL, note='KP13 P0 blueprint: finding F-eq')
        add('C/D', f'{key} bias-portfolio LP reference', pf, cd[key]['bias_portfolio_LP'], PRINT_TOL,
            note='KP13 P0 blueprint: finding F-eq')
        add('C/D', f'{key} E*', .0641, cd[key]['E_star'], PRINT_TOL)
        add('F78', f'{key} LP double oracle with pricing terminates at E = V*', 0., cd[key]['pricing']['equals_V_star'],
            1e-9)
        add('F78', f'{key} reduced costs >= 0', 'ok', 'ok' if cd[key]['pricing']['rho_min'] >= -1e-12 else 'NEG', 0)
    add('C', 'KP13 s=0 strong exact fixed-continuation optimum', .0679,
        cd['KP13 s=0 eps=0.03']['fixed_continuation_optimum'], PRINT_TOL, note='KP13 P0 blueprint: finding F-eq')
    pe = r['procE']
    add('F79', 'AB: E_bp / static / pricing / all', '1.00/0.900/0.000/0.000',
        '{:.2f}/{:.3f}/{:.3f}/{:.3f}'.format(pe['E_bp'], pe['static']['E'], pe['pricing']['E'], pe['all']['E']), 0)
    add('F79', 'AB: searcher plans added static / pricing', '1/2',
        '{}/{}'.format(pe['static']['searcher_plans_added'], pe['pricing']['searcher_plans_added']), 0)
    oos('F80', 'Leduc both-player generation', 'Leduc')
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    store = {}
    res = {}
    t0 = time.perf_counter()
    for name, fn in (('part1', part1), ('part2', lambda: part2(store=store)), ('part3', lambda: part3(store=store)),
                     ('part4', lambda: part4(store=store)), ('procA', lambda: proc_a(store=store)),
                     ('procB', proc_b), ('structure', structure), ('procCD', proc_cd), ('procE', proc_e)):
        t = time.perf_counter()
        res[name] = fn()
        print(f'{name}: {time.perf_counter() - t:.1f} s', flush=True)
    res['fixtures'] = fixture_table(res)
    res['seconds'] = time.perf_counter() - t0
    (OUT / 'fixtures.json').write_text(json.dumps(res, indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist')
                                                  else float(v)) + '\n')
    np.savez_compressed(OUT / 'strategies.npz', **store)
    counts = {}
    for row in res['fixtures']:
        counts[row['status']] = counts.get(row['status'], 0) + 1
    print(counts)
    for row in res['fixtures']:
        if row['status'] == 'finding':
            print('FINDING', row['id'], row['what'], row['target'], row['ours'], row['note'])


if __name__ == '__main__':
    main()
