# SPDX-License-Identifier: BSL-1.0
"""S9b finding 3: duplicated portfolio members. Equilibrium value is invariant; the optimizer trajectory is not.

Our searcher portfolio equals C5's ordered portfolio member for member, duplicates included (s9b_c5_trajectory's
key map matches every member to <= 2.2e-16). On each instance whose searcher portfolio has exact duplicates, this
script compares three representations under CFR+ and PDCFR+ (engine unchanged):
  (a) the ordered portfolio with duplicates (= C5's);
  (b) the deduplicated portfolio (the later member of each exact-duplicate pair dropped);
  (c) (a)'s augmented game started from an explicit initial policy that gives every *distinct* plan the mass (b)
      gives it (1 / #distinct, split equally among copies), regrets and averages zero. This is an initial state
      passed to `s9_augmented.run(..., state=...)`; the update rule is untouched. It is the only part of (c) that can
      be expressed without an engine change. From t = 2 on, regret matching gives every copy the same positive
      regret as its twin, so a plan with m copies gets m times the share of its (b) counterpart (and the all-zero
      fallback is uniform over copies). Matching (b)'s aggregate mass at every t would need regret matching per
      distinct plan, i.e. a change of the update rule.
Per representation: V_R* (our LP on the augmented game; (c) is (a)'s game), R - V_R* of the average and current
iterates at T = 10 / 100, the reconstructed E, and the deployed original-game strategy. Value invariance: V_R*(a) =
V_R*(b). Deployment invariance: the deployed strategy of any (a) profile equals that of (b) after summing the
duplicates' frontier probabilities (exact). Trajectory non-invariance: the deployed strategies along (a), (b), (c)
differ. Writes results/s9/s9b/duplicates.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

from s9_augmented import (AugmentedGame, AugmentedRules, BaseGame, augmented_behaviour, best_response, deploy,
                          initial, normalized, run, sequence_lp)
from s9b_c5_trajectory import Case, manifest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 's9' / 's9b' / 'duplicates.json'
T_CHECK = (10, 100)


def duplicate_groups(members):
    """Groups of indices of exactly equal members, in first-occurrence order."""
    groups = []
    for i, m in enumerate(members):
        for g in groups:
            r = members[g[0]]
            if r.keys() == m.keys() and all(np.array_equal(r[k], m[k]) for k in m):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def representations(case):
    port = case.portfolio
    groups = {t: duplicate_groups(m) for t, m in port.items()}
    dedup = {t: [port[t][g[0]] for g in groups[t]] for t in port}
    return groups, dedup


def initial_c(game, groups):
    """(c): explicit initial policy: each distinct plan 1/#distinct, split equally among its copies."""
    state = initial(game)
    p = state[0]
    for i, (tag, owner, info) in game.rows.items():
        if tag != 'own':
            continue
        g = groups[info]
        for grp in g:
            for k in grp:
                p[i, k] = 1. / (len(g) * len(grp))
    return state


def merged(aug, groups):
    """(a) augmented behaviour -> (b): sum the duplicates' frontier probabilities."""
    out = dict(aug)
    for (tag, info), x in aug.items():
        if tag == 'own':
            out[(tag, info)] = np.array([x[g].sum() for g in groups[info]])
    return out


def strategy_diff(x, y):
    return max(float(np.abs(np.asarray(x[k]) - np.asarray(y[k])).max()) for k in x)


def evaluate(case, rules, game, state):
    s, o = case.s, case.o
    avg, cur = normalized(state[2], game.counts), normalized(state[0], game.counts)
    aug = augmented_behaviour(game, avg, s)
    x, _ = deploy(rules, aug, case.inst.bp[s])
    return dict(R_avg=float(game.best_responses(avg)[o]), R_cur=float(game.best_responses(cur)[o]),
                E=float(best_response(case.inst.base, x, o)[0])), x, aug


def study(entry):
    case = Case(entry)
    groups, dedup = representations(case)
    n_dup = sum(len(m) - len(groups[t]) for t, m in case.portfolio.items())
    W = case.W
    rules = {'a': AugmentedRules(case.inst.F, case.s, case.portfolio, W),
             'b': AugmentedRules(case.inst.F, case.s, dedup, W)}
    rules['c'] = AugmentedRules(case.inst.F, case.s, case.portfolio, W)
    V = {r: sequence_lp(BaseGame(rules[r]), case.s)['value'] for r in ('a', 'b')}
    V['c'] = V['a']
    out = dict(instance=f"{entry['game']} s={entry['searcher']} eps={entry['eps']}", witnesses=case.which,
               duplicate_members=n_dup, types_with_duplicates=sum(len(m) != len(groups[t])
                                                                  for t, m in case.portfolio.items()),
               V_R={k: float(v) for k, v in V.items()}, V_R_A=float(case.V_R),
               value_invariance=float(abs(V['a'] - V['b'])), runs={})
    for algo in ('cfr+', 'pdcfr+'):
        res, deployed = {}, {}
        for r in ('a', 'b', 'c'):
            game = AugmentedGame(rules[r])
            state = initial_c(game, groups) if r == 'c' else initial(game)
            pts = []

            def cp(t, st, r=r, game=game):
                ev, x, aug = evaluate(case, rules[r], game, st)
                ev = dict(T=t, R_avg_minus_V=ev['R_avg'] - V[r], R_cur_minus_V=ev['R_cur'] - V[r], E=ev['E'])
                if r in ('a', 'c'):          # deployment invariance: merge duplicates, deploy in (b)
                    xb, _ = deploy(rules['b'], merged(aug, groups), case.inst.bp[case.s])
                    ev['deploy_merge_invariance'] = strategy_diff(x, xb)
                deployed[(r, t)] = x
                pts.append(ev)
            run(game, algo, max(T_CHECK), checkpoints=set(T_CHECK), on_checkpoint=cp, state=state)
            if r == 'c':
                p0 = initial_c(game, groups)[0]
                own = [i for i, row in game.rows.items() if row[0] == 'own']
                agg = [[float(p0[i, g].sum()) for g in groups[game.rows[i][2]]] for i in own[:1]]
                res['c_initial_aggregate_mass_first_type'] = agg
            res[r] = pts
        res['deployed_difference'] = {f'{u}-{v} T={t}': strategy_diff(deployed[(u, t)], deployed[(v, t)])
                                      for t in T_CHECK for u, v in (('a', 'b'), ('a', 'c'), ('b', 'c'))}
        out['runs'][algo] = res
    return out


def main():
    results = []
    for entry in manifest()['instances']:
        dup = any(r['exact_duplicate_pairs_on_type'] for r in entry['searcher_portfolio'])
        if not dup:
            continue
        rec = study(entry)
        results.append(rec)
        print(rec['instance'], rec['witnesses'], 'dups', rec['duplicate_members'], 'V_R', rec['V_R'],
              'A %.12f' % rec['V_R_A'], flush=True)
        for algo, res in rec['runs'].items():
            for r in ('a', 'b', 'c'):
                print('  ', algo, r, ' '.join('T=%d avg %.3e cur %.3e E %.6f%s' % (
                    p['T'], p['R_avg_minus_V'], p['R_cur_minus_V'], p['E'],
                    (' merge %.1e' % p['deploy_merge_invariance']) if 'deploy_merge_invariance' in p else '')
                    for p in res[r]))
            print('  ', algo, 'deployed differences', {k: '%.2e' % v for k, v in res['deployed_difference'].items()})
    OUT.write_text(json.dumps(dict(description=__doc__, instances=results), indent=1) + '\n')


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main()
