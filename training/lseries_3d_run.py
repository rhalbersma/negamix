"""G-L0/3d runners: Part A (trajectory distribution), Part B (S1-RS numerical audit), Part C (kink fixtures).
SPDX-License-Identifier: BSL-1.0.

    python training/lseries_3d_run.py a results/l-series/g-l0-3d/trajectory_audit.json
    python training/lseries_3d_run.py b results/l-series/g-l0-3d/s1rs_audit.json
    python training/lseries_3d_run.py c results/l-series/g-l0-3d/kink_fixtures.json
"""

import json
import sys
import time

import numpy as np

from lseries_dataset import trajectory, typed_minima
from lseries_kernel import ExactLeafOracle, PublicTree
from lseries_kp3 import KP3PublicTree
from lseries_s1audit import S1Audit
from lseries_trajectory import (SolveCache, chisquare, exact_generator, occupancy_closed, occupancy_enumerated,
                                occupancy_uniform_type, random_profile, sample_terminals, signature)

TREES = dict(kp3=KP3PublicTree, ld4=PublicTree)


def part_a():
    out = dict(fixed_profile=[], generator=[])
    for name in ('kp3', 'ld4'):
        tree = TREES[name]()
        term = tree.actor < 0
        for zf in (0., .3):
            prof = random_profile(tree, np.random.default_rng(1), zf)
            Pc, _ = occupancy_closed(tree, prof)
            Pe, post = occupancy_enumerated(tree, prof)
            Pu = occupancy_uniform_type(tree, prof)
            tp, vp = sample_terminals(tree, prof, 1 << 15, np.random.default_rng(2), 'persistent')
            tu, _ = sample_terminals(tree, prof, 1 << 15, np.random.default_rng(3), 'uniform_type')
            dec = ~term
            out['fixed_profile'].append(dict(
                game=name, zero_frac=zf, closed_vs_enumerated=float(np.abs(Pc - Pe).max()),
                terminal_mass=float(Pc[term].sum()),
                tv_uniform_type_vs_selfplay=float(.5 * np.abs(Pc[term] - Pu[term]).sum()),
                uniform_type_mass_on_zero_prob_terminals=float(Pu[(Pc <= 0) & term].sum()),
                zero_prob_public_nodes=int((Pc <= 0).sum()),
                persistent_vs_exact=chisquare(tp[term], Pc[term]),
                uniform_type_vs_selfplay_exact=chisquare(tu[term], Pc[term]),
                uniform_type_vs_own_exact=chisquare(tu[term], Pu[term]),
                persistent_deal_posterior=chisquare(vp[dec].ravel(), post[dec].ravel() / post[dec].sum())))
            print(out['fixed_profile'][-1], flush=True)
    for name, ms, N in (('kp3', None, 4096), ('ld4', 1, 1 << 14), ('ld4', 2, 1 << 12)):
        tree = TREES[name]()
        cache = SolveCache(tree, 2, 16, ExactLeafOracle(tree))
        t0 = time.time()
        ex = {d: exact_generator(tree, cache, d, max_subgames=ms) for d in ('persistent', 'uniform_type')}
        keys = set(ex['persistent']) | set(ex['uniform_type'])
        row = dict(game=name, subgames=ms or 'all', signatures={d: len(v) for d, v in ex.items()},
                   total_probability={d: sum(v.values()) for d, v in ex.items()},
                   tv_uniform_type_vs_selfplay=.5 * sum(abs(ex['persistent'].get(k, 0.) - ex['uniform_type'].get(k, 0.))
                                                        for k in keys),
                   uniform_type_mass_off_selfplay_support=sum(p for k, p in ex['uniform_type'].items()
                                                              if k not in ex['persistent']),
                   enumeration_seconds=time.time() - t0, samples=N)
        for d in ('persistent', 'uniform_type'):
            cnt = {}
            for k in range(N):
                path, _ = trajectory(tree, k, 77, deal=d, cache=cache, max_subgames=ms)
                s = signature(path)
                cnt[s] = cnt.get(s, 0) + 1
            ks = sorted(set(ex[d]) | set(cnt), key=str)
            row['sampler_vs_own_exact_' + d] = chisquare([cnt.get(k, 0) for k in ks], [ex[d].get(k, 0.) for k in ks])
            if d == 'uniform_type':
                ks = sorted(set(ex['persistent']) | set(cnt), key=str)
                row['uniform_type_sampler_vs_selfplay_exact'] = chisquare([cnt.get(k, 0) for k in ks],
                                                                          [ex['persistent'].get(k, 0.) for k in ks])
        print(row, flush=True)
        out['generator'].append(row)
    return out


def b_cases():
    k, l = KP3PublicTree(), PublicTree()
    H = 4
    nested = np.ones((2, H)); nested[0, 1] = 0.; nested[1, 2] = 0.; nested[0, 3] = 1e-80
    return [
        ('kp3 root uniform', k, 0, 2, np.ones((2, 3)), 64),
        ('kp3 root, seat0 types {1e-80, 0}', k, 0, 2, np.array([[1, 1e-80, 0], [1, 1, 1]]), 64),
        ('kp3 P1 root (0,), seat0 zero, seat1 1e-80', k, 1, 1, np.array([[1, 0, 1], [1e-80, 1, 1]]), 64),
        ('ld4 P1 root (3,), uniform', l, 385, 2, np.ones((2, H)), 32),
        ('ld4 P1 root (3,), nested zero + 1e-80 (both seats)', l, 385, 2, nested, 32),
        ('ld4 P1 root (1,), seat1 1e-80 + zero', l, 1, 1, np.array([[1, 1, 1, 1], [1e-80, 1, 0, 1]]), 16),
    ]


def part_b():
    rows = []
    for label, tree, node, hz, r, T in b_cases():
        for floor in (False, True):
            for leaf in ('br', 'onpolicy'):
                for zero in (0., 1e-9):
                    t0 = time.time()
                    a = S1Audit(tree, node, hz, r, T, floor=floor, zero=zero, leaf=leaf)
                    rep = a.report()
                    rep.update(case=label, T=T, floor=floor, zero=zero, seconds=time.time() - t0,
                               nested_zero_trunk_sets=int(sum(((a.policy()[n] <= 0) | (a.policy()[n] < 1e-30)).any()
                                                              for n in a.L)))
                    g = rep.pop('gadgets')
                    rep['gadget_floor_level_entries'] = sum(x['floor_level_entry'] for x in g)
                    rep['gadget_zero_entries'] = sum(x['zero_entry'] for x in g)
                    rep['seats_gadgeted'] = sorted({x['seat'] for x in g})
                    rows.append(rep)
                    print({x: rep[x] for x in ('case', 'floor', 'leaf', 'zero', 'nc_s1rs', 'certificate_regret',
                                               'D_cum_over_W', 'E_gadget', 'eps_lp', 'max_gadget_violation',
                                               'max_lemma_r1', 'holds_full', 'holds_regret_only')}, flush=True)
    return dict(runs=rows, adversarial=adversarial())


def adversarial():
    """Independently constructed: (i) Vbar lowered below what any continuation attains -> gadget must report
    eps > 0 and the independent BR check must see exactly that violation; (ii) random extreme-dynamic-range
    entry ranges (1e-12..1, exact zeros) at a P1 root."""
    out = []
    k, l = KP3PublicTree(), PublicTree()
    for label, tree, node, hz, r, T in (('kp3 root', k, 0, 2, np.ones((2, 3)), 32),
                                        ('ld4 (3,)', l, 385, 2, np.ones((2, 4)), 16)):
        a = S1Audit(tree, node, hz, r, T)
        leaf = a.sub.leaves[0]
        o = 1
        delta = 0.05 * a.W * max(1e-3, float(np.abs(a.Vbar[leaf][o]).max()) / a.W)
        a.Vbar[leaf][o, 0] -= delta
        _, _, E, rows = a.audit_s1rs()
        g = [x for x in rows if x['leaf'] == leaf and x['seat'] == 0][0]
        out.append(dict(case=label + ': Vbar lowered on rival type 0 of the first leaf', delta_over_W=delta / a.W,
                        eps_lp=g['eps_lp'], independent_max_violation=g['max_violation'], E_gadget=E,
                        detected=bool(g['eps_lp'] > 0 and g['max_violation'] > 0),
                        violation_within_eps=bool(g['max_violation'] <= g['eps_lp'] + 1e-9)))
    rng = np.random.default_rng(31)
    for i in range(3):
        r = 10. ** rng.uniform(-12, 0, size=(2, 4))
        r[rng.random((2, 4)) < .25] = 0.
        r[:, 0] = np.maximum(r[:, 0], .5)
        rep = S1Audit(l, 385, 2, r, 16, zero=0.).report()
        rep.pop('gadgets')
        rep.update(case='ld4 (3,) random extreme ranges #%d' % i, ranges=r.tolist())
        out.append(rep)
    for x in out:
        print(x, flush=True)
    return out


def part_c():
    rows = []
    k = KP3PublicTree()
    o = ExactLeafOracle(k)
    for label, r in (('kp3 root uniform', np.ones((2, 3))), ('kp3 root, seat0 J at 0.5', np.array([[.5, 1, 1], [1, 1, 1]]))):
        v = o(0, r[0], r[1])
        b = [x / x.sum() for x in r]
        for s in (0, 1):
            mass = r[1 - s].sum()
            mins, gap = typed_minima(o, 0, b[0], b[1], s, joint=np.ones(3, bool))
            rows.append(dict(case=label, seat=s, selected=(v[s]).tolist(), min_over_equilibria=(mass * mins).tolist(),
                             excess=(v[s] - mass * mins).tolist(),
                             reached_coordinatewise_min_joint_gap=mass * gap,
                             note='all types reached (own reach > 0): a positive joint gap shows the coordinate-wise '
                                  'minima are not attained by any single equilibrium'))
    return rows


if __name__ == '__main__':
    part, path = sys.argv[1], sys.argv[2]
    t0 = time.time()
    res = dict(a=part_a, b=part_b, c=part_c)[part]()
    json.dump(dict(result=res, seconds=time.time() - t0), open(path, 'w'), indent=1, default=float)
