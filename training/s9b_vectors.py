# SPDX-License-Identifier: BSL-1.0
"""S9b parity under both blueprint equilibrium vertices, and the comparison with c5_proc A at its printed precision.

The KP13 player-0 equilibrium is not unique (S9a F-eq, S9b finding 1), so every fixture built on the eps-blueprint
depends on which LP vertex it starts from. Agent A maps C5's vertex, read as data, onto our rows
(s9_blueprints.equilibrium_profile(sf, 'c5')); s9b_parity runs every instance under eq 'ours' and eq 'c5'.

This script reads results/s9/s9b/parity.json (seed 0) and writes results/s9/s9b/vectors.json:
* `c5_comparison`: each printed c5_proc A number (V_R*, V_P*, V*, E_bp, the CFR+/PDCFR+ average/current R - V_R*,
  the PDCFR+ ledger) against ours under each vector, at the printed precision: |ours - printed| <= 0.51 units in
  the last printed place. Printed values at round-off level (|v| < 1e-12) agree with ours at round-off level.
* `invariants`: per instance, witness set and vector, the quantities that must not depend on the vector:
  - F68: audit_information of the augmented game is empty (rival key excludes k, searcher key excludes j, perfect recall);
  - F73: every frontier type holds a single private state;
  - F69: PDCFR+ average R - V_R* <= 1e-4 at T = 1000 (RPS*, KP3) or T = 100 (KP13 {bp});
  - ledger closure <= 1e-12 at every checkpoint;
  - reconstruction = mixture value: the §2a deployed strategy against 5 random rivals equals the augmented-game
    mixture value (1e-12), and with complete witnesses its exact E equals R (the mixture's value vs an exact rival).
* `classification`: which quantities agree across the vectors, and which are blueprint-dependent.
No C5 code is read, imported or run; c5_proc_out.txt is parsed as text.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

from s9_augmented import (AugmentedGame, AugmentedRules, audit_information, augmented_behaviour, deploy, expected,
                          infosets, mixture_value, normalized, run)
from s9b_parity import INSTANCES, Instance

ROOT = Path(__file__).resolve().parent.parent
PARITY = ROOT / 'results' / 's9' / 's9b' / 'parity.json'
OUT = ROOT / 'results' / 's9' / 's9b' / 'vectors.json'
C5_TXT = ROOT / 'research' / 'c_series' / 'c5' / 'c5_proc_out.txt'
NUM = r'[-+]?\d+\.\d+(?:e[-+]\d+)?'


def parse_c5():
    """c5_proc A as {(label, s, eps, witnesses): {quantity: printed string}} (text only)."""
    out, cur = {}, None
    for line in C5_TXT.read_text().splitlines():
        m = re.match(rf'\s+(\S+) s=(\d) eps=([\d.]+) witnesses (\{{bp\}}|complete): V_R\* ({NUM}), V_P\* ({NUM}), '
                     rf'V\* ({NUM}), E_bp ({NUM})', line)
        if m:
            cur = (m[1], int(m[2]), float(m[3]), m[4])
            out[cur] = dict(V_R=m[5], V_P=m[6], V_star=m[7], E_bp=m[8])
            continue
        if cur and 'R - V_R* (avg/cur)' in line:
            for seg in line.split('(avg/cur):')[1].split('|'):
                algo, body = seg.split(None, 1)
                if algo not in ('cfr+', 'pdcfr+'):         # R-PDCFR+ is not in the repository
                    continue
                for T, a, c in re.findall(rf'(\d+):({NUM})/({NUM})', body):
                    out[cur][f'{algo} avg T={T}'] = a
                    out[cur][f'{algo} cur T={T}'] = c
        elif cur and 'ledger:' in line:
            m = re.search(rf'E ({NUM}) - V\* = \+?({NUM}) \+ \+?({NUM}) - \+?({NUM}) \+ \+?({NUM})', line)
            out[cur].update({'ledger E': m[1], 'ledger missing': m[2], 'ledger optimization': m[3],
                             'ledger rival_optimism': m[4], 'ledger portfolio': m[5]})
            cur = None
    return out


def agrees(ours, printed):
    v = float(printed)
    if abs(v) < 1e-12:
        return abs(ours) < 1e-12
    if 'e' in printed:
        mant, exp = printed.split('e')
        ulp = 10. ** (int(exp) - len(mant.split('.')[1]))
    else:
        ulp = 10. ** -len(printed.split('.')[1])
    return abs(ours - v) <= .51 * ulp


def ours_values(rec):
    d = dict(V_R=rec['V_R'], V_P=rec['V_P'], V_star=rec['V_star'], E_bp=rec['E_bp'])
    for algo, run_ in rec['runs'].items():
        for p in run_['checkpoints']:
            d[f"{algo} avg T={p['T']}"] = p['R_avg']
            d[f"{algo} cur T={p['T']}"] = p['R_cur']
    last = rec['runs']['pdcfr+']['checkpoints'][-1]
    d['ledger E'] = last['E_avg']
    for k, v in last['ledger'].items():
        if k != 'certification':
            d[f'ledger {k}'] = v
    return d


def invariants(inst, which, rec, T, n_rivals=5):
    s, base, F = inst.s, inst.base, inst.F
    rules = AugmentedRules(F, s, inst.portfolio, inst.witnesses(which))
    game = AugmentedGame(rules)
    state = run(game, 'pdcfr+', T)
    avg = normalized(state[2], game.counts)
    aug = augmented_behaviour(game, avg, s)
    x, _ = deploy(rules, aug, inst.bp[s])
    rng = np.random.default_rng(0)
    mix = 0.
    for _ in range(n_rivals):
        y = {k: rng.dirichlet(np.ones(v['n'])) for k, v in infosets(base).items() if k[0] == inst.o}
        mix = max(mix, abs(expected(base, {**x, **y}) - mixture_value(base, F, rules, aug, y)))
    f73 = all(len({base.info(h, p)[1] for h in tree.histories}) == 1
              for p in (0, 1) for tree in F.types[p].values())
    last = rec['runs']['pdcfr+']['checkpoints'][-1]
    out = dict(F68_violations=len(audit_information(game)), F73=f73,
               F69_R_avg=last['R_avg'], F69_T=last['T'],
               ledger_closure=max(abs(p['ledger_closure']) for r in rec['runs'].values() for p in r['checkpoints']),
               reconstruction_vs_mixture=mix)
    if which == 'complete':
        out['E_minus_R_complete'] = abs(last['ledger']['missing'])
    return out


def main():
    c5 = parse_c5()
    recs = [r for r in json.loads(PARITY.read_text())['instances'] if r.get('seed', 0) == 0]
    by = {(r['instance'], r['witnesses'], r.get('eq', 'ours')): r for r in recs}
    comparison, inv = [], []
    for (label, s, eps, which), printed in c5.items():
        name = f'{label} s={s} eps={eps}'
        row = dict(instance=name, witnesses=which, quantities={})
        for eq in ('ours', 'c5'):
            vals = ours_values(by[(name, which, eq)])
            for q, p in printed.items():
                row['quantities'].setdefault(q, dict(printed=p))[f'eq_{eq}'] = vals[q]
                row['quantities'][q][f'{eq}_agrees'] = agrees(vals[q], p)
        comparison.append(row)
    for label, gname, s, eps, cps in INSTANCES:
        for eq in ('ours', 'c5'):
            inst = Instance(label, gname, s, eps, eq=eq)
            for which in ('{bp}', 'complete'):
                rec = by[(f'{label} s={s} eps={eps}', which, eq)]
                d = invariants(inst, which, rec, max(cps))
                d['F69_pass'] = d['F69_R_avg'] <= 1e-4 if (label != 'KP13' or which == '{bp}') else None
                inv.append(dict(instance=f'{label} s={s} eps={eps}', witnesses=which, eq=eq, **d))
                print(inv[-1])
    # classification: a quantity agrees across vectors when it agrees within 1e-12 on every instance
    names = set().union(*(r['quantities'] for r in comparison))
    dependent, same = {}, []
    for q in sorted(names):
        diffs = [(r['instance'] + ' ' + r['witnesses'], abs(r['quantities'][q]['eq_ours'] - r['quantities'][q]['eq_c5']))
                 for r in comparison if q in r['quantities']]
        moved = [(i, d) for i, d in diffs if d > 1e-12]
        (dependent.__setitem__(q, moved) if moved else same.append(q))
    mismatches = {eq: [(r['instance'], r['witnesses'], q, v['printed'], v[f'eq_{eq}']) for r in comparison
                       for q, v in r['quantities'].items() if not v[f'{eq}_agrees']] for eq in ('ours', 'c5')}
    for eq, m in mismatches.items():
        print(eq, 'printed-precision mismatches:', len(m))
        for x in m:
            print('   ', x)
    OUT.write_text(json.dumps(dict(description=__doc__, c5_comparison=comparison, invariants=inv,
                                   mismatches=mismatches,
                                   classification=dict(identical_across_vectors=same,
                                                       blueprint_dependent=dependent)), indent=1) + '\n')


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main()
