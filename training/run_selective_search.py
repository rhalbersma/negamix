# SPDX-License-Identifier: BSL-1.0
"""Selective (unbalanced) depth allocation and corrective re-search for native depth-limited search (S3).

A run is a sequence of stages. Each stage runs the native search (unchanged alternating PDCFR+, exact beliefs) for
`--rounds` rounds on the current horizon, deploys the exact profile, evaluates it exactly, then lets an allocation
rule pick one public boundary state and deepens it by one public decision level (`deepen_at`), giving an unbalanced
horizon. The changed horizon is a changed problem; the optimizer state crosses it by `--transfer`:

* cold        restart from the blueprint (no state crosses; the stage measures the horizon itself);
* policy      #67 policy warm start: previous current policy of previously active rows only;
* all         HEURISTIC: regret, average, innovation and clock of every previously active row are kept, although
              their contributions were computed against the previous (approximate) boundary values;
* discount    HEURISTIC: as `all`, then the carried regret, average and innovation are multiplied by --discount;
* average     HEURISTIC: the previous deployed complete-strategy average seeds the new problem (S2).

Allocation rules (`--rule`):
* d2       exact D2 oracle (#84, `d2_oracle.py`) on the deployed profile; a boundary state's score is the largest D2
           over its continuation region (the state and every public state below it); D2 in the prefix is the
           retrospective part and cannot be addressed by deepening;
* reach    the boundary state's public reach under the deployed profile;
* random   uniformly random boundary state (`--seed`);
* uniform  every boundary state deepened at once (balanced levels);
* none     no deepening (a fixed horizon, the control).

Every stage records exact exploitability of the deployed and the current profile, the pinned-root certificate
(KP13/Leduc), the best exactly evaluated deployed incumbent so far, search work, detector work (LP solves, best
responses, wall time) separately, memory (prefix strategic state, continuation oracle, evaluator tables, against
full depth), deterrence diagnostics at the fragile states with forced-entry values, and the D2 profile.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from d2_oracle import D2Oracle
from native_search import contiguous, label, load, uniform
from run_native_search import Certificate, WORK_SUM, loadavg, reference_policy
from search_diagnostics import Diagnostics


def continuation_region(paths, observation):
    base = tuple(paths[observation])
    return [o for o, p in enumerate(paths) if tuple(p)[:len(base)] == base]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('kuhn13', 'leduc', 'ld6'), required=True)
    parser.add_argument('--start', default='d2')
    parser.add_argument('--boundary', choices=('profile', 'nested'), default='profile')
    parser.add_argument('--nested-iterations', type=int, default=256)
    parser.add_argument('--rule', choices=('d2', 'reach', 'random', 'uniform', 'none'), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stages', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=256)
    parser.add_argument('--transfer', choices=('cold', 'policy', 'all', 'discount', 'average'), default='cold')
    parser.add_argument('--discount', type=float, default=0.5)
    parser.add_argument('--d2-every-stage', action='store_true', help='compute D2 at every stage for all rules')
    parser.add_argument('--topology', choices=('procedural', 'materialized'), default='materialized')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    name = args.game
    info = ns.game_info(name)
    paths = info['paths']
    blueprint = uniform(name)
    reference, ref_exploit, _ = reference_policy(name, f'results/native-search/reference/{name}.npz')
    diagnostics = Diagnostics(name, reference)
    oracle = D2Oracle(name) if (args.rule == 'd2' or args.d2_every_stage) else None
    certificate = Certificate(name, blueprint, 2e-9) if name in ('kuhn13', 'leduc') else None
    full_memory = ns.Search(name, 'procedural', 'full', 'profile').memory()
    rng = np.random.default_rng(args.seed)
    horizon = args.start
    previous = None
    totals = {k: 0 for k in WORK_SUM}
    seconds = dict(search=0., stitch=0., exploit=0., certification=0., diagnostics=0.)
    incumbent = None
    rows = []
    with Path(args.output).open('x', buffering=1) as stream:
        for stage in range(args.stages + 1):
            t0 = perf_counter()
            search = ns.Search(name, args.topology, horizon, args.boundary, blueprint=blueprint,
                               nested_iterations=args.nested_iterations)
            carried = []
            if previous is not None and args.transfer != 'cold':
                mode = 'all' if args.transfer == 'discount' else args.transfer
                carried = search.transfer(previous, mode).tolist()
                if args.transfer == 'discount':
                    s = search.state()
                    search.set_state(s['current'], contiguous(s['regret'] * args.discount),
                                     contiguous(s['average'] * args.discount), contiguous(s['innovation'] * args.discount),
                                     s['clock'], s['rounds'])
            search.advance(args.rounds)
            seconds['search'] += perf_counter() - t0
            for k in WORK_SUM:
                totals[k] += search.work()[k]
            t0 = perf_counter()
            deployed = search.stitch_accumulated() if args.boundary == 'nested' else search.stitch(True)
            current = search.stitch(False)
            seconds['stitch'] += perf_counter() - t0
            t0 = perf_counter()
            e_dep, e_cur = ns.exploit(name, deployed), ns.exploit(name, current)
            seconds['exploit'] += perf_counter() - t0
            cert = None
            if certificate is not None:
                t0 = perf_counter()
                cert = certificate(deployed, seconds['search'])
                seconds['certification'] += perf_counter() - t0
            if incumbent is None or e_dep < incumbent['exploit']:
                incumbent = dict(exploit=e_dep, stage=stage, horizon=horizon if isinstance(horizon, str) else list(horizon))
            t0 = perf_counter()
            diag = diagnostics.report(deployed, e_dep, forced=True)
            seconds['diagnostics'] += perf_counter() - t0
            sinfo = search.info()
            boundary = [int(b['observation']) for b in sinfo['boundary']]
            stats = ns.reach_statistics(name, contiguous(deployed))
            d2, failures, scores = None, {}, {}
            if oracle is not None and (args.rule == 'd2' or args.d2_every_stage) and boundary:
                d2, failures = oracle.d2(deployed)
            # allocation
            chosen = []
            if boundary and stage < args.stages:
                if args.rule == 'uniform':
                    chosen = list(boundary)
                elif args.rule == 'random':
                    chosen = [int(rng.choice(boundary))]
                elif args.rule == 'reach':
                    scores = {b: float(stats['public_reach'][b]) for b in boundary}
                    chosen = [max(boundary, key=lambda b: (scores[b], -b))]
                elif args.rule == 'd2':
                    for b in boundary:
                        region = continuation_region(paths, b)
                        vals = [d2[o] for o in region if np.isfinite(d2[o])]
                        scores[b] = float(max(vals)) if vals else 0.
                    chosen = [max(boundary, key=lambda b: (scores[b], -b))]
            prefix_obs = set(int(g) for g in info['groups'][sinfo['active'], 0])
            d2_summary = None
            if d2 is not None:
                finite = np.where(np.isfinite(d2), d2, 0.)
                order = np.argsort(-finite, kind='stable')[:5]
                d2_summary = dict(top=[[int(o), label(name, paths[o]), float(finite[o]),
                                        'prefix' if o in prefix_obs else 'continuation'] for o in order],
                                  prefix_max=float(max((finite[o] for o in prefix_obs), default=0.)),
                                  continuation_max=float(max((finite[o] for o in range(len(paths)) if o not in prefix_obs),
                                                             default=0.)),
                                  failures=failures, vector=[None if not np.isfinite(x) else float(x) for x in d2])
            memory = search.memory()
            persistent = memory['strategic'] + memory['continuation_average']
            work = dict(totals)
            work['total_histories'] = (work['histories'] + work['setup_histories'] + work['continuation_histories']
                                       + work['nested_histories'] + work['provisional_histories'])
            row = dict(schema=3, game=name, start=args.start, boundary_kind=args.boundary, rule=args.rule, seed=args.seed,
                       transfer=args.transfer, rounds_per_stage=args.rounds, nested_iterations=args.nested_iterations,
                       stage=stage, rounds=(stage + 1) * args.rounds,
                       horizon=horizon if isinstance(horizon, str) else list(horizon),
                       prefix_rows=int(sinfo['rows']), boundary_states=boundary, carried_count=len(carried),
                       exploit_deployed=e_dep, exploit_current=e_cur, certificate=cert, incumbent=dict(incumbent),
                       work=work, detector=None if oracle is None else oracle.work(), seconds=dict(seconds),
                       memory=memory, persistent_strategic=persistent, full_strategic=full_memory['strategic'],
                       persistent_fraction=persistent / full_memory['strategic'],
                       d2=d2_summary, scores={str(k): v for k, v in scores.items()}, chosen=chosen,
                       diagnostics=diag, reference_exploit=ref_exploit, loadavg=loadavg())
            print(json.dumps(row), file=stream)
            rows.append(row)
            print(f"{Path(args.output).name} stage {stage} rows {row['prefix_rows']} deployed {1e3 * e_dep:.3f} "
                  f"incumbent {1e3 * incumbent['exploit']:.3f} chosen {chosen} persistent {persistent} "
                  f"detector {None if oracle is None else round(oracle.seconds, 2)}s", flush=True)
            if not boundary or stage == args.stages or args.rule == 'none':
                break
            cut = sorted(int(o) for o in boundary)
            for b in chosen:
                cut = list(ns.deepen_at(name, cut, b))
            previous = search
            horizon = cut
    print(Path(args.output).name, 'done', len(rows), flush=True)


if __name__ == '__main__':
    main()
