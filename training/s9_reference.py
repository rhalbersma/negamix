# SPDX-License-Identifier: BSL-1.0
"""S9a reproduction gate driver: the C5 fixtures F52-F61 recomputed with our own sequence form and LP oracles.

    OPENBLAS_NUM_THREADS=1 nice -n 19 python s9_reference.py [--c5]     (from training/)

Writes results/s9/reference/{part1,part2,part3,part4}.json and strategies.npz. With --c5 it also replays the C5
reference code (comparison target only: its reported numbers at full precision, per instance) into c5_reference.json.

Conventions. E_s = BR_o(sigma_s): the rival's best-response value against searcher s (s's exploitability term, in
the tree's units: chips for Kuhn, [0,1] for RPS*, matrix units otherwise). NashConv = E_0 + E_1; native
exploit = NashConv / 2. dE = E(candidate) - E(blueprint): negative is an improvement.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import native_provider
import s9_blueprints as B
import s9_lp
from four_quadrant_cfr import materialized
from generic_neural_tree import Node, best_responses, compile_tree
from s9_sequence import SequenceForm

OUT = Path(__file__).resolve().parent.parent / 'results' / 's9' / 'reference'
RPS_PLUS = np.array([[0., -1., 2.], [1., 0., -2.], [-2., 2., 0.]])      # Brown, Sandholm & Amos 2018, section 2
QUALITIES2 = (('weak', None), ('moderate', .3), ('strong', .03))        # C5 part 2 (weak = uniform)
QUALITIES4 = (('weak', 1.), ('moderate', .3), ('strong', .03))          # C5 part 4
METHODS2 = ('unsafe', 'resolve', 'maxmargin', 'resolve+best', 'joint')
METHODS2X = METHODS2 + ('resolve+best_joint',)                          # ours: regions coordinated
MODE2 = {'unsafe': 'unsafe', 'resolve': 'feasible', 'maxmargin': 'maxmargin', 'resolve+best': 'best',
         'joint': 'joint', 'resolve+best_joint': 'best_joint'}
METHODS4 = ('single', 'single_eq', 'bias', 'cg', 'exact', 'own_portfolio', 'exact_eq', 'full')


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
    """Independent scoring of full behaviour profiles: ours, the repository's best_responses and (Kuhn) native."""

    def __init__(self, name, sf):
        self.name, self.sf = name, sf
        self.native = name in ('kuhn', 'kuhn13')
        self.worst = 0.
        self.count = 0
        if self.native:
            self.module = native_provider.load_module()
            self.info = self.module.game_info(name)
            self.map = sf.native_map(self.info)

    def brs(self, policy):
        ours = np.array(self.sf.policy_brs(policy))
        other = [np.asarray(best_responses(policy, self.sf.tree.data))]
        if self.native:
            arr = self.sf.to_native(policy, self.map, int(self.info['width']))
            other.append(np.asarray(self.module.best_responses(self.name, arr)))
            other.append(np.array([2 * self.module.exploit(self.name, arr) - ours[1], ours[1]]))
        for v in other:
            self.worst = max(self.worst, float(np.abs(v - ours).max()))
        self.count += 1
        return ours


def stats(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), worst=float(v.max()), best=float(v.min()), n=len(v))


# ------------------------------------------------------------------------------------------------ part 1
def part1():
    out = {}
    for name in ('pennies', 'rps', 'perturbed', 'rps+'):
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
        for qual, eps in QUALITIES2:
            for keys in (('c',), ('c', 'b')):
                masks = [regs[K] for K in keys]
                rows = []
                for seed in range(seeds if eps is not None else 1):
                    bp = B.c5_profile(name, sf, eps, seed)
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
        eq = B.c5_equilibrium(name, sf)          # C5's equilibrium vertex (the continuation of 'single_eq')
        Estar = [s9_lp.minimax(sf, 0).fun, s9_lp.minimax(sf, 1).fun]
        Fs = [s9_lp.Frontier(sf, s, frontier_key(sf, s), kuhn_labels(sf)) for s in (0, 1)]
        for qual, eps in QUALITIES4:
            rows = []
            for seed in seeds:
                bp = B.c5_profile(name, sf, eps, 100 + seed)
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


# ------------------------------------------------------------------------------------------------ C5 replay
def c5_reference(seeds2=20, seeds4=(0, 1, 2)):
    """C5's own numbers per instance at full precision (comparison target; its code, its LPs)."""
    efg, safe = B.load_c5()
    out = dict(part2={}, part3=[], part4={})
    rng = np.random.default_rng(1)                       # part 3, as c5_safe.part3 (its code, per trial)
    for _ in range(300):
        G = efg.EFG(safe.GiftGame(rng.uniform(-.5, 1, 2), rng.uniform(-1, 1, (2, 2, 2))))
        s, o = 1, 0
        y_bp = safe.uniform(G, 1); E0 = G.br(o, y_bp)[0]; q = G.br(o, y_bp)[2]
        nv = G.n[s] + len(G.iset[o]) + 1; y = {k: y_bp.copy() for k in ('split', 'unsplit')}
        for K in 'AB':
            pred = (lambda K: lambda pub: pub == 'e' + K)(K)
            free = {sq for i, I in enumerate(G.iset[s]) if pred(G.iset_pub[s][i]) for sq in I['seqs']}
            for mode in ('split', 'unsplit'):
                roots = []
                for I in G.iset[o]:
                    se, sgf = I['seqs'][1], I['seqs'][0]
                    row = efg.root_row(G, s, se, pred, nv); cap = row[:G.n[s]] @ y_bp + 0.
                    gift = max(q[sgf], q[se]) - q[se]
                    cap += gift * (0.5 if mode == 'split' else 1.0)
                    roots.append(dict(row=row, cap=cap, norm=0.25, xbp=0.))
                sol = efg.lp_min_opponent_br(G, s, free, y_bp, 'margin', roots)
                for sq in free: y[mode][sq] = sol['r'][sq]
        y['joint'] = efg.lp_min_opponent_br(G, s, set(range(1, G.n[s])), y_bp, 'br')['r']
        out['part3'].append({k: G.br(o, y[k])[0] - E0 for k in ('split', 'unsplit', 'joint')})
    for name, g in (('kuhn', efg.Kuhn(3)), ('kuhn13', efg.Kuhn(13))):
        G = efg.EFG(g)
        s, o = 1, 0
        subs = safe.kuhn_subgames(G, s)
        xe, ye = G.equilibrium(0), G.equilibrium(1)
        for qual, eps in QUALITIES2:
            for keys in (('c',), ('c', 'b')):
                rows = []
                for seed in range(seeds2 if eps is not None else 1):
                    rng = np.random.default_rng(seed)
                    if eps is None:
                        x_bp, y_bp = safe.uniform(G, 0), safe.uniform(G, 1)
                    else:
                        x_bp, y_bp = safe.noisy_blueprint(G, 0, xe, eps, rng), safe.noisy_blueprint(G, 1, ye, eps, rng)
                    Ebp = G.br(o, y_bp)[0]
                    rec = dict(E_bp=Ebp, dE={}, t=None)
                    for m in METHODS2:
                        r = safe.solve_method(G, s, y_bp, x_bp, subs, keys, m)
                        rec['dE'][m] = G.br(o, r['r'])[0] - Ebp
                        if m == 'maxmargin':
                            rec['t'] = min(r['info'].values())
                    rows.append(rec)
                out['part2'][f'{name} {qual} {"+".join(keys)}'] = rows
        fps = {0: lambda p: p[:1] or None, 1: lambda p: p[:2] if len(p) >= 2 else None}
        eq = [xe, ye]
        for qual, eps in QUALITIES4:
            rows = []
            for seed in seeds4:
                rng = np.random.default_rng(100 + seed)
                bp = [safe.noisy_blueprint(G, 0, eq[0], eps, rng), safe.noisy_blueprint(G, 1, eq[1], eps, rng)]
                rec = dict(bp=[G.br(1, bp[0])[0], G.br(0, bp[1])[0]], m={}, cg=[])
                for s in (0, 1):
                    o = 1 - s
                    F = safe.Frontier(G, s, fps[s])
                    bs, bo = G.behaviour(s, bp[s]), G.behaviour(o, bp[o])
                    beq_s, beq_o = G.behaviour(s, eq[s]), G.behaviour(o, eq[o])
                    E = lambda x: G.br(o, x)[0]
                    single = {J: [F.plan(bo, J)] for J in F.types}
                    r, _ = F.solve(bs, single); xs = F.deploy(r, bs)
                    r, _ = F.solve(beq_s, {J: [F.plan(beq_o, J)] for J in F.types}); xse = F.deploy(r, beq_s)
                    r, _ = F.solve(bs, F.bias_plans(bo)); xb = F.deploy(r, bs)
                    xg, log, _ = F.generate(bs, single)
                    rec['cg'].append((len(log), log[-1][1] - len(F.types)))
                    xe_ = F.deploy(F.solve(bs), bs)
                    xee = F.deploy(F.solve(beq_s), beq_s)
                    xp = F.own_portfolio(F.own_bias_plans(bs)) if F.stypes else xe_
                    vals = dict(single=E(xs), single_eq=E(xse), bias=E(xb), cg=E(xg), exact=E(xe_),
                                own_portfolio=E(xp), exact_eq=E(xee), full=G.br(o, eq[s])[0])
                    for m, v in vals.items():
                        rec['m'].setdefault(m, [0., 0.])[s] = v
                rows.append(rec)
            out['part4'][f'{name} {qual}'] = rows
    return out


# ------------------------------------------------------------------------------------------------ comparison
def compare(p2, p3, p4, c5):
    """Per-instance agreement with the C5 replay."""
    cmp2 = {}
    for key, rows in c5['part2'].items():
        ours = p2[key]['rows']
        d = {m: max(abs(a['dE'][m] - b['dE'][m]) for a, b in zip(ours, rows)) for m in METHODS2}
        d['E_bp'] = max(abs(a['E_bp'] - b['E_bp']) for a, b in zip(ours, rows))
        d['t'] = max(abs(a['t'] - b['t']) for a, b in zip(ours, rows))
        agree = {m: sum(abs(a['dE'][m] - b['dE'][m]) <= 1e-9 for a, b in zip(ours, rows)) for m in METHODS2}
        mean = {m: abs(np.mean([a['dE'][m] for a in ours]) - np.mean([b['dE'][m] for b in rows])) for m in METHODS2}
        cmp2[key] = dict(max_abs=d, instances_agree=agree, n=len(rows), mean_abs=mean)
    cmp4 = {}
    for key, rows in c5['part4'].items():
        ours = p4[key]['rows']
        nc_bp_c = np.array([sum(r['bp']) for r in rows])
        nc_bp_o = np.array([sum(r['bp']) for r in ours])
        d = dict(NC_bp=float(abs(nc_bp_c.mean() - nc_bp_o.mean())))
        for m in METHODS4:
            dc = np.mean([sum(r['m'][m]) for r in rows] - nc_bp_c)
            do = np.mean([sum(r['m'][m]) for r in ours] - nc_bp_o)
            d[m] = float(abs(dc - do))
        inst = {m: sum(abs(a['m'][m][s] - b['m'][m][s]) <= 1e-9 for a, b in zip(ours, rows) for s in (0, 1))
                for m in METHODS4}
        cmp4[key] = dict(mean_dNC_abs=d, instances_agree=inst, n=2 * len(rows),
                         cg_c5=[c for r in rows for c in r['cg']])
    cmp3 = {k: max(abs(a[k] - b[k]) for a, b in zip(p3['rows'], c5['part3'])) for k in ('split', 'unsplit', 'joint')}
    return dict(part2=cmp2, part3=dict(max_abs=cmp3, n=len(c5['part3'])), part4=cmp4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--c5', action='store_true', help='replay the C5 reference code for the comparison')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    store = {}
    res = dict(part1=part1(), part2=part2(store=store), part3=part3(store=store), part4=part4(store=store))
    for k, v in res.items():
        (OUT / f'{k}.json').write_text(json.dumps(v, indent=1, default=float) + '\n')
    np.savez_compressed(OUT / 'strategies.npz', **store)
    if args.c5:
        c5 = c5_reference()
        (OUT / 'c5_reference.json').write_text(json.dumps(c5, indent=1, default=float) + '\n')
        cmp = compare(res['part2'], res['part3'], res['part4'], c5)
        (OUT / 'comparison.json').write_text(json.dumps(cmp, indent=1, default=float) + '\n')
    print('done')


if __name__ == '__main__':
    main()
