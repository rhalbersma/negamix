# SPDX-License-Identifier: BSL-1.0
"""S9b parity: the repository's procedural CFR+/PDCFR+ on the §1a augmented game against agent A's exact LP.

Writes results/s9/s9b/parity.json. Instances follow c5-procedural-frontier §1c / c5_proc A (seed 0):
RPS* s=0 eps 0.3; KP3 s=0 eps 0.03 and 0.3; KP3 s=1 eps 0.03; KP13 s=0 eps 0.03; KP13 s=1 eps 0.3; each with
witnesses {bp} and complete, under both blueprint equilibrium vertices (eq 'ours': our / agent A's LP vertex;
eq 'c5': C5's vertex read as data through agent A's mapper). The searcher portfolio is the fixtures' label portfolio (blueprint + biased variants).

Per checkpoint (T = 10 / 100 / 1000; KP13 10 / 100), for each optimizer: R - V_R* of the average and current iterates,
the reconstructed (§2a) E of the average, the §1c ledger at the average, and the work counters.
Oracles: V_R*, V_P*, V* from s9_lp (agent A); V_R* also from our LP on the augmented game; E from our exact best
response, cross-checked with generic_neural_tree.best_responses.
"""

import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import s9_augmented_lp
import s9_blueprints
import s9_lp
from s9_augmented import (AugmentedGame, AugmentedRules, BaseGame, Counters, Frontier, TreeMap, augmented_behaviour,
                          best_response, blueprint, deploy, infosets, kuhn_labels, matrix_labels, normalized, run, sequence_lp)
from s9_sequence import SequenceForm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 's9' / 's9b' / 'parity.json'
INSTANCES = (('RPS*', 'perturbed', 0, .3, (10, 100, 1000)), ('KP3', 'kuhn', 0, .03, (10, 100, 1000)),
             ('KP3', 'kuhn', 0, .3, (10, 100, 1000)), ('KP3', 'kuhn', 1, .03, (10, 100, 1000)),
             ('KP13', 'kuhn13', 0, .03, (10, 100)), ('KP13', 'kuhn13', 1, .3, (10, 100)))
# Extension (S9b, not printed by c5_proc): the other strengths of the same games, and seeds 1, 2 for every instance.
EXTRA = (('RPS*', 'perturbed', 0, .03, (10, 100, 1000)), ('KP3', 'kuhn', 1, .3, (10, 100, 1000)),
         ('KP13', 'kuhn13', 0, .3, (10, 100)), ('KP13', 'kuhn13', 1, .03, (10, 100)))
ALGOS = ('cfr+', 'pdcfr+')
CURRENT_TOL = 1e-4        # the F69 tolerance, applied to the current iterate at the last checkpoint


class Instance:
    """One §1c instance. eq selects the blueprint's equilibrium vertex: 'ours' (our LP; agent A's HiGHS vertex is the
    same) or 'c5' (C5's vertex, read as data through agent A's mapper s9_blueprints.equilibrium_profile)."""

    def __init__(self, label, name, s, eps, eq='ours', seed=0):
        self.label, self.name, self.s, self.o, self.eps, self.eq, self.seed = label, name, s, 1 - s, eps, eq, seed
        self.base = BaseGame(name)
        self.M = TreeMap(name, self.base)
        sf = SequenceForm(self.M.tree)
        self.sf = sf
        if eq == 'ours':
            eq_dicts = None
        else:
            eqA = s9_blueprints.equilibrium_profile(sf, eq)
            eq_dicts = [{k: eqA[self.M.row[k], :n] for k, n in self._sizes(p).items()} for p in (0, 1)]
        self.bp = blueprint(self.base, eps, seed, eq=eq_dicts)
        L = 2 if (s == 1 and name != 'perturbed') else 1
        self.F = Frontier(self.base, lambda pub: len(pub) >= L)
        self.labels = kuhn_labels if name.startswith('kuhn') else matrix_labels
        self.portfolio = self.F.label_portfolio(s, self.bp[s], self.labels)
        self.E_bp = best_response(self.base, self.bp[s], self.o)[0]
        # agent A's oracle on the repository tree
        rowkey = {r: k for k, r in self.M.row.items()}
        self.bpp = sf.uniform_policy()
        for st in self.bp:
            for k, b in st.items():
                self.bpp[self.M.row[k], :len(b)] = b
        key = lambda p, i: rowkey[i][1][0][:L] if len(rowkey[i][1][0]) >= L else None
        self.A = s9_lp.Frontier(sf, s, key, lambda i: self.labels(rowkey[i]))
        self.own_A = self.A.plan_sets(s, self.A.biased(s, self.bpp))
        self.V_star = s9_lp.minimax(sf, s).fun
        self.V_P = self.A.solve(self.bpp, None, self.own_A).fun
        # agent A's own blueprints (s9_blueprints, same eq vertex) must equal ours
        bpA = s9_blueprints.profile(sf, eps, 100 + seed, eq=eq)
        rows = [r for r in range(len(sf.counts))]
        self.blueprint_agreement = float(max(np.abs(bpA[r, :sf.counts[r]] - self.bpp[r, :sf.counts[r]]).max()
                                             for r in rows))
        self.splans_A = s9_augmented_lp.bias_portfolio(self.A, s, self.bpp)

    def _sizes(self, p):
        return {k: v['n'] for k, v in infosets(self.base).items() if k[0] == p}

    def witnesses(self, which):
        return self.F.single(self.o, self.bp[self.o]) if which == '{bp}' else self.F.complete(self.o)

    def V_R(self, which):
        """Agent A's augmented-game LP (s9_augmented_lp.augmented_lp: primary) and its restricted-frontier LP
        (s9_lp.Frontier.solve: secondary)."""
        W = (s9_augmented_lp.single_witnesses(self.A, self.bpp) if which == '{bp}'
             else s9_augmented_lp.complete_witnesses(self.A, self.bpp))
        sol = s9_augmented_lp.augmented_lp(self.sf, self.A, self.splans_A, W)
        W_A = self.A.plan_sets(self.o, [self.bpp]) if which == '{bp}' else None
        return sol.V_R, self.A.solve(self.bpp, W_A, self.own_A).fun


def evaluate(inst, rules, game, state, V_R):
    """Restricted and original-game values of the iterate; counted work is diverted to a scratch counter."""
    saved = rules.c
    rules.c = rules.value.c = Counters()
    game.counting = False
    try:
        avg, cur = normalized(state[2], game.counts), normalized(state[0], game.counts)
        R = game.best_responses(avg)[inst.o]
        Rc = game.best_responses(cur)[inst.o]
        x, completed = deploy(rules, augmented_behaviour(game, avg, inst.s), inst.bp[inst.s])
        xc, _ = deploy(rules, augmented_behaviour(game, cur, inst.s), inst.bp[inst.s])
        E = best_response(inst.base, x, inst.o)[0]
        E_repo = float(inst.M.best_responses(x, inst.bp[inst.o])[inst.o])
        pol = inst.bpp.copy()
        for k, b in x.items():
            pol[inst.M.row[k], :len(b)] = b
        E_A = s9_augmented_lp.exact_E(inst.sf, inst.s, pol)
        E_cur = best_response(inst.base, xc, inst.o)[0]
    finally:
        rules.c = rules.value.c = saved
        game.counting = True
    ledger = dict(certification=0., missing=E - R, optimization=R - V_R, rival_optimism=inst.V_P - V_R,
                  portfolio=inst.V_P - inst.V_star)
    closure = (E - inst.V_star) - (ledger['certification'] + ledger['missing'] + ledger['optimization']
                                   - ledger['rival_optimism'] + ledger['portfolio'])
    return dict(R_avg=R - V_R, R_cur=Rc - V_R, E_avg=E, E_avg_repo_check=abs(E - E_repo), E_avg_A_check=abs(E - E_A), E_cur=E_cur,
                zero_reach_completed=len(completed), ledger=ledger, ledger_closure=closure)


def run_instance(label, name, s, eps, checkpoints, eq='ours', seed=0, log=print):
    inst = Instance(label, name, s, eps, eq=eq, seed=seed)
    out = []
    for which in ('{bp}', 'complete'):
        V_R, V_R_frontier = inst.V_R(which)
        rules0 = AugmentedRules(inst.F, s, inst.portfolio, inst.witnesses(which))
        V_R_ours = sequence_lp(BaseGame(rules0), s)['value']
        rec = dict(instance=f'{label} s={s} eps={eps}', game=name, searcher=s, eps=eps, eq=eq, seed=seed,
                   witnesses=which,
                   V_R=V_R, V_R_ours=V_R_ours, V_R_A_frontier=V_R_frontier,
                   V_R_agreement=max(abs(V_R - V_R_ours), abs(V_R - V_R_frontier)),
                   blueprint_agreement=inst.blueprint_agreement, V_P=inst.V_P, V_star=inst.V_star,
                   E_bp=inst.E_bp, portfolio_sizes=sorted({len(v) for v in inst.portfolio.values()}),
                   witness_sizes=sorted({len(v) for v in inst.witnesses(which).values()}), runs={})
        for algo in ALGOS:
            rules = AugmentedRules(inst.F, s, inst.portfolio, inst.witnesses(which))
            t0 = time.perf_counter()
            game = AugmentedGame(rules)
            setup = dict(rules.c.as_dict(), seconds=time.perf_counter() - t0, rows=len(game.counts))
            rules.c = rules.value.c = Counters()
            points = []
            clock = [time.perf_counter(), 0.]

            def checkpoint(t, state):
                clock[1] += time.perf_counter() - clock[0]
                ev = evaluate(inst, rules, game, state, V_R)
                points.append(dict(T=t, **ev, counters=rules.c.as_dict(), optimizer_seconds=clock[1]))
                clock[0] = time.perf_counter()
            run(game, algo, max(checkpoints), checkpoints=set(checkpoints), on_checkpoint=checkpoint)
            rec['runs'][algo] = dict(setup=setup, checkpoints=points)
            log(f"{rec['instance']} eq={eq} seed={seed} {which} {algo}: V_R* {V_R:.6f} " + ' '.join(
                f"{p['T']}:{p['R_avg']:.1e}/{p['R_cur']:.1e}" for p in points) +
                f" E {points[-1]['E_avg']:.6f} visits {points[-1]['counters']['history_visits']}")
        out.append(rec)
    return out


def key(r):
    return r['instance'], r.get('eq', 'ours'), r.get('seed', 0), r['witnesses']


def main():
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--games', nargs='*', default=None, help='subset of RPS* KP3 KP13')
    ap.add_argument('--eq', nargs='*', default=['ours', 'c5'], help="blueprint equilibrium vertex: ours, c5")
    ap.add_argument('--seeds', nargs='*', type=int, default=[0])
    ap.add_argument('--extra', action='store_true', help='run the EXTRA instances instead of the c5_proc A ones')
    args = ap.parse_args()
    data = json.loads(OUT.read_text()) if OUT.exists() else dict(instances=[])
    new = []
    for label, name, s, eps, cps in (EXTRA if args.extra else INSTANCES):
        if args.games is not None and label not in args.games:
            continue
        for eq in args.eq:
            for seed in args.seeds:
                new += run_instance(label, name, s, eps, cps, eq=eq, seed=seed)
    done = {key(r) for r in new}
    results = [r for r in data['instances'] if key(r) not in done] + new
    order = {f'{l} s={s} eps={e}': n for n, (l, _, s, e, _) in enumerate(INSTANCES + EXTRA)}
    results.sort(key=lambda r: (key(r)[2], key(r)[1] != 'ours', order[r['instance']], r['witnesses'] != '{bp}'))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(description=__doc__, summary=summary(results), instances=results), indent=1) + '\n')


def summary(results):
    """F69 over every record, and the CFR+ current-iterate failures: R - V_R* of the current iterate above
    CURRENT_TOL at the last checkpoint (the average and PDCFR+'s current iterate given for contrast)."""
    f69, failures = [], []
    for r in results:
        last = {a: run_['checkpoints'][-1] for a, run_ in r['runs'].items()}
        tag = dict(instance=r['instance'], eq=r.get('eq', 'ours'), seed=r.get('seed', 0), witnesses=r['witnesses'],
                   T=last['pdcfr+']['T'])
        if not (r['game'] == 'kuhn13' and r['witnesses'] == 'complete'):
            f69.append(dict(tag, R_avg=last['pdcfr+']['R_avg'], passed=bool(last['pdcfr+']['R_avg'] <= 1e-4)))
        if last['cfr+']['R_cur'] > CURRENT_TOL:
            failures.append(dict(tag, cfr_cur=last['cfr+']['R_cur'], cfr_avg=last['cfr+']['R_avg'],
                                 pdcfr_cur=last['pdcfr+']['R_cur'], pdcfr_avg=last['pdcfr+']['R_avg']))
    return dict(F69=dict(cells=len(f69), passed=int(sum(c['passed'] for c in f69)),
                         max_R_avg=max(c['R_avg'] for c in f69), failed=[c for c in f69 if not c['passed']]),
                cfr_plus_current_failures=failures)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main()
