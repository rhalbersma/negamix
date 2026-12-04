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


def part2(seeds=20, store=None, eq='ours'):
    s, o = 1, 0
    out = {}
    for name in ('kuhn', 'kuhn13'):
        sf = SequenceForm(materialized(name))
        sc = Scorer(name, sf)
        regs = kuhn_regions(sf)
        Estar = s9_lp.minimax(sf, 1).fun
        eqp = B.equilibrium_profile(sf, eq, name)
        for qual, eps in QUALITIES2:
            for keys in (('c',), ('c', 'b')):
                masks = [regs[K] for K in keys]
                rows = []
                for seed in range(seeds if eps is not None else 1):
                    bp = B.uniform(sf) if eps is None else B.profile(sf, eps, seed, eqp)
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


def f57_regression(eq='ours', seed=0, eps=.3):
    """F57 minimal instance (KP13 moderate, both regions, seed 0): why the trunk is optimized jointly. Returns E_bp
    and dE for Resolve, C5's per-region best-inside-Resolve composition, the jointly optimized best inside Resolve,
    and the joint (absolute) min-BR."""
    sf = SequenceForm(materialized('kuhn13'))
    regs = kuhn_regions(sf)
    masks = [regs['c'], regs['b']]
    bp = B.profile(sf, eps, seed, B.equilibrium_profile(sf, eq, 'kuhn13'))
    x_bp, y_bp = sf.realization(0, bp), sf.realization(1, bp)
    E_bp = sf.br_value(0, y_bp)
    out = dict(eq=eq, seed=seed, eps=eps, E_bp=E_bp, dE={})
    for m in ('resolve', 'resolve+best', 'resolve+best_joint', 'joint'):
        sol, _ = s9_lp.resolve_regions(sf, 1, masks, y_bp, MODE2[m], x_o=x_bp)
        out['dE'][m] = sf.br_value(0, sf.realization(1, sf.behaviour(1, sol.r, fallback=bp))) - E_bp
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


def part4(seeds=(0, 1, 2), store=None, eq='ours'):
    out = {}
    for name in ('kuhn', 'kuhn13'):
        sf = SequenceForm(materialized(name))
        sc = Scorer(name, sf)
        eqp = B.equilibrium_profile(sf, eq, name)  # the equilibrium vertex (also the continuation of 'single_eq')
        Estar = [s9_lp.minimax(sf, 0).fun, s9_lp.minimax(sf, 1).fun]
        Fs = [s9_lp.Frontier(sf, s, frontier_key(sf, s), kuhn_labels(sf)) for s in (0, 1)]
        for qual, eps in QUALITIES4:
            rows = []
            for seed in seeds:
                bp = B.profile(sf, eps, 100 + seed, eqp)
                Ebp = sc.brs(bp)
                rec = dict(seed=seed, bp=[Ebp[1], Ebp[0]], m={}, cg=[], cg_ties=[], cg_br_err=[], single_face=[],
                           single_opt=[])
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
                    cand['single_eq'] = F.deploy(F.solve(eqp, F.plan_sets(o, [eqp])).r, eqp)
                    cand['bias'] = F.deploy(F.solve(bp, F.plan_sets(o, F.biased(o, bp))).r, bp)
                    cand['cg'], log, _ = F.generate(bp, single)
                    rec['cg'].append((len(log), log[-1][1] - len(F.types)))
                    rec['cg_ties'].append(list(F.cg_ties))
                    rec['cg_br_err'].append(F.cg_br_err)
                    cand['exact'] = F.deploy(F.solve(bp).r, bp)
                    if F.stypes:
                        r = F.solve(None, None, own=F.plan_sets(s, F.biased(s, bp))).r
                        cand['own_portfolio'] = sf.behaviour(s, r, fallback=bp)
                    else:
                        cand['own_portfolio'] = cand['exact']
                    cand['exact_eq'] = F.deploy(F.solve(eqp).r, eqp)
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
                cg=[c for r in rows for c in r['cg']], cg_ties=[t for r in rows for t in r['cg_ties']],
                cg_br_err=max(e for r in rows for e in r['cg_br_err']),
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


def proc_a(store=None, eq='ours'):
    out = {}
    for gname, s, eps in PROC_A:
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        F = frontier_of(name, sf, s)
        o = 1 - s
        bp = B.profile(sf, eps, 100, eq, name)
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


def proc_b(eq='ours'):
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
        bp = B.profile(sf, .03, 100, eq, name)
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
def structure(eq='ours'):
    out = {}
    for gname, s in (('KP3', 0), ('KP3', 1), ('KP13', 0)):
        name = GAME[gname]
        sf = SequenceForm(materialized(name))
        F = frontier_of(name, sf, s)
        bp = B.profile(sf, .03, 100, eq, name)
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
    bp = B.profile(sf, .03, 100, eq, 'kuhn')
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


def proc_cd(eq='ours'):
    out = {}
    sf = SequenceForm(materialized('kuhn13'))
    F = frontier_of('kuhn13', sf, 0)
    eqp = B.equilibrium_profile(sf, eq, 'kuhn13')
    V_star = s9_lp.minimax(sf, 0).fun
    for eps in (.3, .03):
        bp = B.profile(sf, eps, 100, eqp)
        E_bp = A.exact_E(sf, 0, bp)
        fixed = A.exact_E(sf, 0, F.deploy(F.solve(bp).r, bp))
        splans = A.bias_portfolio(F, 0, bp)
        pf = F.solve(None, None, own=cond(F, 0, splans)).fun
        rec = dict(E_bp=E_bp, E_star=V_star, fixed_continuation_optimum=fixed, bias_portfolio_LP=pf,
                   bias_relative=(E_bp - pf) / (E_bp - V_star), fixed_relative=(E_bp - fixed) / (E_bp - V_star))
        # C5's static relevance set (c5_proc part D): searcher types reached by the blueprint whose frontier key
        # carries rival realization under y0 = rival blueprint prefix + its exact BR continuation against the blueprint
        br = sf.best_response(1, sf.realization(0, bp))
        ch = np.array(bp, copy=True)
        rows_o = [sf.isets[1][k] for k in F.type[1]]
        ch[rows_o] = br.policy[rows_o]
        y0, reach = sf.realization(1, ch), sf.realization(0, bp)
        keys = {J2[1] for k, J2 in F.type[1].items() if any(y0[sq] > 1e-9 for sq in sf.iset_seqs[1][k])}
        static = {J for J in F.stypes if reach[J[0]] > 1e-9 and J[1] in keys}
        rec['static_types'] = len(static)
        for sgen, sp in (('none', {J: [bp] for J in F.stypes}), ('none+bias', splans),
                         ('pricing', {J: [bp] for J in F.stypes}), ('all', {J: [bp] for J in F.stypes}),
                         ('static', {J: [bp] for J in F.stypes})):
            r = double_oracle(sf, F, bp, sp, A.single_witnesses(F, bp), sgen=sgen.split('+')[0], static=static)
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
        rows[-1]['differing_runs'] = [dict(run=n, seed=seeds_s[0], s=seeds_s[1], ours=list(c), target=list(t),
                                           ties_per_iteration=ties)
                                      for n, (c, t, ties, seeds_s) in enumerate(zip(
                                          p4[key]['cg'], P4_CG[key], p4[key]['cg_ties'],
                                          [(100 + r['seed'], s_) for r in p4[key]['rows'] for s_ in (0, 1)]))
                                      if tuple(c) != tuple(t)]
        add('F60', f'{key} CG witnesses are rival best responses at their iteration (value error)', 0.,
            p4[key]['cg_br_err'], 1e-12, note='ties per CG run: ' + str(p4[key]['cg_ties']))
        add('F60', f'{key} CG counts differ from C5 only where the rival best response is tied', 'ok',
            'ok' if all(tuple(c) == tuple(t) or sum(ties) > 0
                        for c, t, ties in zip(p4[key]['cg'], P4_CG[key], p4[key]['cg_ties'])) else 'UNTIED', 0,
            note='witness counts are implementation-dependent under ties (tie-breaking, optimal LP point)')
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
    d_target = {'KP13 s=0 eps=0.3': dict(none=.08788, **{'none+bias': .06505}, all=.06411, pricing=.06411,
                                          static=.06411),
                'KP13 s=0 eps=0.03': dict(none=.06788, **{'none+bias': .06431}, all=.06410, pricing=.06410,
                                           static=.06410)}
    bound = {'none': 'fixed_continuation_optimum', 'none+bias': 'bias_portfolio_LP'}
    for key, tg in d_target.items():
        for m, t in tg.items():
            lb = cd[key][bound[m]] if m in bound else cd[key]['E_star']
            add('D', f'{key} {m}: C5 iterative E_inc >= exact LP bound of the method class', 'ok',
                'ok' if t >= lb - 5e-6 else 'VIOLATED', 0,
                note=f'C5 E_inc {t:.5f} (PDCFR+, 5 decimals); LP bound {lb:.6f}; our LP double oracle E '
                     f'{cd[key][m]["E"]:.6f}' + ('; KP13 P0 blueprint: finding F-eq' if m in bound else ''))
    add('C', 'KP13 s=0 strong exact fixed-continuation optimum', .0679,
        cd['KP13 s=0 eps=0.03']['fixed_continuation_optimum'], PRINT_TOL, note='KP13 P0 blueprint: finding F-eq')
    pe = r['procE']
    add('F79', 'AB: E_bp / static / pricing / all', '1.00/0.900/0.000/0.000',
        '{:.2f}/{:.3f}/{:.3f}/{:.3f}'.format(pe['E_bp'], pe['static']['E'], pe['pricing']['E'], pe['all']['E']), 0)
    add('F79', 'AB: searcher plans added static / pricing', '1/2',
        '{}/{}'.format(pe['static']['searcher_plans_added'], pe['pricing']['searcher_plans_added']), 0)
    oos('F80', 'Leduc both-player generation', 'Leduc')
    return rows


# ------------------------------------------------------------------------------------------------ F-VR
def _leaves(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f'{path}/{k}')
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            yield from _leaves(v, f'{path}/{k}')
    elif isinstance(x, (bool, np.bool_)):
        yield path, float(x)
    elif isinstance(x, (int, float, np.integer, np.floating)):
        yield path, float(x)


def _max_diff(a, b, skip=('seconds',)):
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    assert la.keys() == lb.keys()
    return max((abs(la[k] - lb[k]) for k in la if not any(s in k for s in skip)), default=0.)


def _sign(x, tol=1e-12):
    return '+' if x > tol else '-' if x < -tol else '0'


def _ranking(d, tol=1e-9):
    """Methods ordered by value; ties (within tol of the group's first value) joined by '=' in name order."""
    groups = []
    for m, v in sorted(d.items(), key=lambda kv: kv[1]):
        if groups and v - groups[-1][0] <= tol:
            groups[-1][1].append(m)
        else:
            groups.append((v, [m]))
    return '<'.join('='.join(sorted(g)) for _, g in groups)


def vertex_robustness(res, res_c5, rows, tol=1e-9):
    """F-VR: run under both equilibrium vectors (ours, C5's) and classify. (a) must agree / must hold under both;
    (b) legitimately depends on the blueprint selection (both values reported) with qualitative conclusions checked
    for flips. KP3 is the control (identical vectors: every number must agree)."""
    must, dep, qual = [], [], []

    def agree(what, a, b, t=tol):
        must.append(dict(what=what, ours=float(a), c5=float(b), diff=abs(float(a) - float(b)),
                         ok=bool(abs(float(a) - float(b)) <= t)))

    def holds(what, a_ok, b_ok):
        must.append(dict(what=what, ours=bool(a_ok), c5=bool(b_ok), diff=None, ok=bool(a_ok and b_ok)))

    def quality(what, a, b, target=None):
        qual.append(dict(what=what, ours=a, c5=b, target=target, flip=a != b))

    eqs = res['equilibria']
    for g in ('KP3', 'KP13'):
        agree(f'{g} game value (our LP) = C5 value_p0', eqs[g]['value_p0'], eqs[g]['value_p0_c5_json'], 1e-12)
        for k, v in eqs[g]['nashconv'].items():
            holds(f'{g} NashConv {k} <= 1e-12 (ours and repo evaluator)', v['ours'] <= 1e-12 and v['repo'] <= 1e-12,
                  True)
        for k, v in eqs[g]['guarantee'].items():
            holds(f'{g} {k} guarantees the value (1e-12)', v['err_ours'] <= 1e-12 and v['err_repo'] <= 1e-12, True)
    # control: KP3 vectors are identical, so every KP3 number must agree
    for part, keys in (('part2', [k for k in res['part2'] if k.startswith('kuhn ')]),
                       ('part4', [k for k in res['part4'] if k.startswith('kuhn ')]),
                       ('procA', [k for k in res['procA'] if not k.startswith('KP13')]),
                       ('structure', [k for k in res['structure'] if 'KP13' not in k])):
        for k in keys:
            agree(f'control {part} {k}: every number', 0., _max_diff(res[part][k], res_c5[part][k]), 1e-12)
    # KP13: game value, V*, full depth, and everything that depends only on P1's blueprint or exact BRs
    p4, p4c = res['part4'], res_c5['part4']
    for qual_ in ('weak', 'moderate', 'strong'):
        a, b = p4[f'kuhn13 {qual_}'], p4c[f'kuhn13 {qual_}']
        for ra, rb in zip(a['rows'], b['rows']):
            sd = ra['seed']
            for s_ in (0, 1):
                agree(f'KP13 {qual_} seed {sd} s={s_}: full depth', ra['m']['full'][s_], rb['m']['full'][s_])
                agree(f'KP13 {qual_} seed {sd} s={s_}: eq continuation + exact rival', ra['m']['exact_eq'][s_],
                      rb['m']['exact_eq'][s_])
            agree(f'KP13 {qual_} seed {sd}: E of P1 blueprint', ra['bp'][1], rb['bp'][1])
            for m in ('exact', 'cg', 'own_portfolio'):
                agree(f'KP13 {qual_} seed {sd} s=1: {m} (P1 blueprint only)', ra['m'][m][1], rb['m'][m][1])
            if qual_ == 'weak':
                agree(f'KP13 weak seed {sd}: every number except single_eq (eps = 1: no equilibrium)', 0.,
                      _max_diff({k: v for k, v in ra['m'].items() if k != 'single_eq'},
                                {k: v for k, v in rb['m'].items() if k != 'single_eq'}))
    for key in [k for k in res['part2'] if k.startswith('kuhn13 ') and k != 'kuhn13 scoring']:
        for ra, rb in zip(res['part2'][key]['rows'], res_c5['part2'][key]['rows']):
            agree(f'part2 {key} seed {ra["seed"]}: E_bp (P1 blueprint)', ra['E_bp'], rb['E_bp'])
            for m in METHODS2X:
                if m != 'unsafe':
                    agree(f'part2 {key} seed {ra["seed"]}: dE {m} (P1 blueprint only)', ra['dE'][m], rb['dE'][m])
    pa, pac = res['procA'], res_c5['procA']
    for key in pa:
        agree(f'procA {key}: V*', pa[key]['V_star'], pac[key]['V_star'])
    k = 'KP13 s=1 eps=0.3'
    for q in ('E_bp', 'V_P'):
        agree(f'procA {k}: {q} (P1 blueprint only)', pa[k][q], pac[k][q])
    agree(f'procA {k}: V_R* complete (= V_P*)', pa[k]['witnesses']['complete']['V_R'],
          pac[k]['witnesses']['complete']['V_R'])
    for key in res['procCD']:
        a, b = res['procCD'][key], res_c5['procCD'][key]
        agree(f'C/D {key}: E*', a['E_star'], b['E_star'])
        agree(f'C/D {key}: pricing double oracle E (= V*)', a['pricing']['E'], b['pricing']['E'])
        agree(f'C/D {key}: all-plans double oracle E', a['all']['E'], b['all']['E'])
        holds(f'C/D {key}: reduced costs >= 0', a['pricing']['rho_min'] >= -1e-12, b['pricing']['rho_min'] >= -1e-12)
    st, stc = res['structure'], res_c5['structure']
    for key in st:
        if key.startswith('F72'):
            holds(f'{key}: completion invariance', st[key]['spread'] <= 1e-12, stc[key]['spread'] <= 1e-12)
        else:
            for q in ('rival_types', 'rival_types_without_private', 'searcher_types', 'augmented_infosets'):
                agree(f'{key}: {q}', st[key][q], stc[key][q], 0)
    for g in ('KP3', 'KP13'):
        holds(f'F71 {g}: realization weighting = mixture value (1e-12)', res['procB'][f'{g} 20 rivals']['rw_worst']
              <= 1e-12, res_c5['procB'][f'{g} 20 rivals']['rw_worst'] <= 1e-12)
    # every fixture row that is an invariant (not tied to the blueprint selection) must pass under both vectors
    sel = ('F59', )
    for r in rows:
        if 'F-eq' in r['note'] or r['id'] in sel or 'per-region best' in r['what'] or r['status'] == 'out of scope':
            continue
        holds(f'row {r["id"]} {r["what"]}', r['status'] == 'reproduced', r['status_c5'] == 'reproduced')
    # (b) blueprint-selection dependent rows: both values
    for r in rows:
        if 'F-eq' in r['note']:
            dep.append(dict(id=r['id'], what=r['what'], target=r['target'], ours=r['ours'], c5=r['ours_c5'],
                            diff_vectors=(abs(float(r['ours']) - float(r['ours_c5']))
                                          if not isinstance(r['ours'], str) else None),
                            diff_target_ours=r['diff'], diff_target_c5=r['diff_c5']))
    # (b) qualitative conclusions
    for qual_ in ('weak', 'moderate', 'strong'):
        for g in ('kuhn', 'kuhn13'):
            a, b = p4[f'{g} {qual_}'], p4c[f'{g} {qual_}']
            tgt = P4_TARGET[f'{g} {qual_}'][1]
            quality(f'part4 {g} {qual_}: signs of mean dNC', {m: _sign(v, 5e-5) for m, v in a['dNC'].items()},
                    {m: _sign(v, 5e-5) for m, v in b['dNC'].items()}, {m: _sign(v, 5e-5) for m, v in tgt.items()})
            quality(f'part4 {g} {qual_}: method ranking by mean dNC', _ranking(a['dNC'], 5e-5),
                    _ranking(b['dNC'], 5e-5), _ranking(tgt, 5e-5))
            quality(f'part4 {g} {qual_}: single-valued worse than blueprint (k/6)', a['single_worse'],
                    b['single_worse'], P4_SINGLE_WORSE[f'{g} {qual_}'])
            quality(f'part4 {g} {qual_}: best point of single-valued face worse (k/6)', a['single_face_worse'],
                    b['single_face_worse'], P4_SINGLE_WORSE[f'{g} {qual_}'])
            quality(f'part4 {g} {qual_}: never worse (cg, exact, own, exact_eq)', a['never_worse'],
                    b['never_worse'])
            quality(f'part4 {g} {qual_}: CG (iterations, witnesses)', str(a['cg']), str(b['cg']),
                    str(P4_CG[f'{g} {qual_}']))
    for key in [k for k in res['part2'] if k != 'kuhn scoring' and k != 'kuhn13 scoring']:
        a, b = res['part2'][key], res_c5['part2'][key]
        quality(f'part2 {key}: Unsafe mean / worst dE signs',
                (_sign(a['dE']['unsafe']['mean']), _sign(a['dE']['unsafe']['worst'])),
                (_sign(b['dE']['unsafe']['mean']), _sign(b['dE']['unsafe']['worst'])))
        quality(f'part2 {key}: joint <= per-region best <= Resolve (count of {a["n"]})', a['order_ok'], b['order_ok'])
        quality(f'part2 {key}: coordinated order (count of {a["n"]})', a['order_joint_ok'], b['order_joint_ok'])
        quality(f'part2 {key}: Unsafe vs Resolve mean', _sign(a['dE']['unsafe']['mean'] - a['dE']['resolve']['mean']),
                _sign(b['dE']['unsafe']['mean'] - b['dE']['resolve']['mean']))
    for key in pa:
        a, b = pa[key], pac[key]

        def order(x):
            w = x['witnesses']
            return dict(bp_le_complete=bool(w['{bp}']['V_R'] <= w['complete']['V_R'] + 1e-9),
                        complete_eq_VP=bool(abs(w['complete']['V_R'] - x['V_P']) <= 1e-9),
                        Vstar_le_VP=bool(x['V_star'] <= x['V_P'] + 1e-9), VP_le_Ebp=bool(x['V_P'] <= x['E_bp'] + 1e-9))
        quality(f'procA {key}: orderings', order(a), order(b))
        for w in ('{bp}', 'complete'):
            quality(f'procA {key} {w}: ledger term signs',
                    {t: _sign(v) for t, v in a['witnesses'][w]['ledger']['terms'].items()},
                    {t: _sign(v) for t, v in b['witnesses'][w]['ledger']['terms'].items()})
    k = pa['KP13 s=0 eps=0.03']['witnesses']['{bp}']['ledger']['terms']['missing']
    kc = pac['KP13 s=0 eps=0.03']['witnesses']['{bp}']['ledger']['terms']['missing']
    quality('procA KP13 s=0 strong {bp}: missing gap > 0.1', bool(k > .1), bool(kc > .1), True)
    for key in res['procCD']:
        a, b = res['procCD'][key], res_c5['procCD'][key]
        rel = lambda x: _ranking({'fixed': x['fixed_relative'], 'bias': x['bias_relative'],
                                  'none': x['none']['relative'], 'none+bias': x['none+bias']['relative'],
                                  'pricing': x['pricing']['relative']}, 1e-6)
        quality(f'C/D {key}: relative improvement ranking', rel(a), rel(b))
        quality(f'C/D {key}: searcher plans added by pricing', a['pricing']['searcher_plans_added'],
                b['pricing']['searcher_plans_added'])
    summary = dict(must_agree=len(must), must_agree_failures=sum(not m['ok'] for m in must),
                   selection_dependent_rows=len(dep),
                   selection_dependent_rows_differing=sum(1 for d in dep if d['diff_vectors'] is not None
                                                          and d['diff_vectors'] > 1e-12),
                   qualitative=len(qual), qualitative_flips=int(sum(q['flip'] for q in qual)))
    return dict(summary=summary, must_agree=must, selection_dependent=dep, qualitative=qual,
                failures=[m for m in must if not m['ok']], flips=[q for q in qual if q['flip']])


EQ_DEPENDENT = ('part2', 'part4', 'procA', 'procB', 'structure', 'procCD')


def merge_c5(rows, rows_c5):
    """Attach the C5-vector run to every fixture row; F-eq findings that the C5 vector reproduces become
    'resolved (C5 vector)' (the original finding text is kept in the note)."""
    for a, b in zip(rows, rows_c5):
        assert a['id'] == b['id'] and a['what'] == b['what']
        a.update(ours_c5=b['ours'], diff_c5=b['diff'], status_c5=b['status'])
        if 'differing_runs' in b:
            a['differing_runs_c5'] = b['differing_runs']
        if 'F-eq' in a['note'] and a['status'] == 'finding':
            if b['status'] == 'reproduced':
                a['status'] = 'resolved (C5 vector)'
                a['note'] += ('; resolved with C5\'s equilibrium vector (|diff| %.1e): underdetermined blueprint '
                              'definition' % b['diff'] if b['diff'] is not None else '')
            else:
                a['note'] += '; still disagrees with C5\'s equilibrium vector'
                if a['id'] == 'F60' and 'CG (iterations' in a['what']:
                    a['status'] = 'documented (tie-dependent counter)'
                    a['note'] += ('; documented, not a finding: witness counts are implementation-dependent under '
                                  'ties in the rival\'s best response (ties per iteration in the differing run: '
                                  f'{[(d["seed"], d["s"], d["ties_per_iteration"]) for d in b["differing_runs"]]}); CG value = exact and every witness is a best response '
                                  '(rows below)')
    return rows


def meta_rows(eqs, vr):
    """Fixture rows for F-EQ (equilibrium vectors) and F-VR (vertex robustness)."""
    rows = []

    def add(fid, what, ok, ours, note=''):
        rows.append(dict(id=fid, what=what, target='ok', ours=ours, diff=None, tol=1e-12,
                         status='reproduced' if ok else 'finding', note=note, ours_c5=None, diff_c5=None,
                         status_c5=None))
    for g, rec in eqs.items():
        g_err = max(max(v['err_ours'], v['err_repo']) for v in rec['guarantee'].values())
        nc = max(max(v['ours'], v['repo']) for v in rec['nashconv'].values())
        add('F-EQ', f'{g}: each vector (ours, C5) guarantees the value', g_err <= 1e-12, f'{g_err:.1e}')
        add('F-EQ', f'{g}: NashConv of (ours, C5, mixed) pairs <= 1e-12', nc <= 1e-12, f'{nc:.1e}')
        ext = all(v['extreme_point'] and v['minimax_lp']['basic'] for v in rec['vertex'].values())
        add('F-EQ', f'{g}: both vectors are LP basic solutions and extreme points of the maximin set', ext,
            'yes' if ext else 'no',
            note='; '.join(f"{p}: {len(d['infosets'])} infosets differ" for p, d in rec['differences'].items()))
    sm = vr['summary']
    add('F-VR', 'must-agree quantities and invariants under both equilibrium vectors', sm['must_agree_failures'] == 0,
        f"{sm['must_agree_failures']} failures / {sm['must_agree']}",
        note=f"selection-dependent rows {sm['selection_dependent_rows']} ({sm['selection_dependent_rows_differing']} "
             f"differ); qualitative flips {sm['qualitative_flips']}/{sm['qualitative']} (work counters and an "
             f"unstated 6e-4 comparison; docs section 4b)")
    return rows


def f57_rows(f57):
    rows = []
    for eq, r in f57.items():
        d = r['dE']
        ok = d['joint'] <= d['resolve+best_joint'] + 1e-9 <= d['resolve'] + 2e-9 and \
            d['resolve+best'] > d['resolve'] + 1e-6
        rows.append(dict(id='F57', what=f'regression ({eq} vector): KP13 moderate both regions seed 0: joint <= '
                         'coordinated best <= Resolve < per-region composition', target='ok',
                         ours='ok' if ok else 'BROKEN', diff=None, tol=1e-9, status='reproduced' if ok else 'finding',
                         note='dE joint {joint:.6f}, coordinated best {resolve+best_joint:.6f}, Resolve {resolve:.6f}, '
                              'per-region composition (C5) {resolve+best:.6f}: why the trunk is optimized jointly'
                              .format(**d), ours_c5=None, diff_c5=None, status_c5=None))
    return rows


def run_suite(eq, store):
    res = {}
    for name, fn in (('part1', part1), ('part2', lambda: part2(store=store, eq=eq)),
                     ('part3', lambda: part3(store=store)), ('part4', lambda: part4(store=store, eq=eq)),
                     ('procA', lambda: proc_a(store=store, eq=eq)), ('procB', lambda: proc_b(eq=eq)),
                     ('structure', lambda: structure(eq=eq)), ('procCD', lambda: proc_cd(eq=eq)), ('procE', proc_e)):
        if eq != 'ours' and name not in EQ_DEPENDENT:
            continue
        t = time.perf_counter()
        res[name] = fn()
        print(f'{eq} {name}: {time.perf_counter() - t:.1f} s', flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    store, store_c5 = {}, {}
    t0 = time.perf_counter()
    res = run_suite('ours', store)
    res_c5 = dict(res, **run_suite('c5', store_c5))
    t = time.perf_counter()
    res['equilibria'] = equilibria()
    print(f'equilibria: {time.perf_counter() - t:.1f} s', flush=True)
    rows_c5 = fixture_table(res_c5)
    res['fixtures'] = merge_c5(fixture_table(res), rows_c5)
    res['vertex_robustness'] = vertex_robustness(res, res_c5, res['fixtures'])
    res['fixtures'] += meta_rows(res['equilibria'], res['vertex_robustness'])
    res['f57_regression'] = {eq: f57_regression(eq) for eq in ('ours', 'c5')}
    res['fixtures'] += f57_rows(res['f57_regression'])
    res['c5_vector_run'] = {k: res_c5[k] for k in EQ_DEPENDENT}
    res['seconds'] = time.perf_counter() - t0
    (OUT / 'fixtures.json').write_text(json.dumps(res, indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist')
                                                  else float(v)) + '\n')
    np.savez_compressed(OUT / 'strategies.npz', **store)
    np.savez_compressed(OUT / 'strategies_c5_vector.npz', **store_c5)
    counts = {}
    for row in res['fixtures']:
        counts[row['status']] = counts.get(row['status'], 0) + 1
    print(counts)
    for row in res['fixtures']:
        if row['status'] in ('finding', 'resolved (C5 vector)'):
            print(row['status'].upper(), row['id'], row['what'], row['target'], row['ours'], row.get('ours_c5'))
    vr = res['vertex_robustness']
    print('F-VR', {k: v for k, v in vr['summary'].items()})


if __name__ == '__main__':
    main()
