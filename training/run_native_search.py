# SPDX-License-Identifier: BSL-1.0
"""Run one native depth-limited recursive search configuration and write a JSONL trace.

A run is one or more horizon stages (`--horizon d2,d4,full` for iterative deepening) with a boundary
(profile = exact fixed blueprint continuation, nested = independently solved continuation equilibrium by
native nested PDCFR+). Between stages the optimizer state is transferred with an explicit provenance rule
(`--reuse`). At each sample the run records exact global exploitability of the stitched average and current
profiles, the pinned-root security certificate (#67's PinnedOracle, when available), complete work counts,
single-core wall time split into search / stitching / certification / diagnostics, the memory split and
deterrence diagnostics at the game's fragile public states.

Timing discipline: run one timed process at a time with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; the native
search is single-threaded. /proc/loadavg is recorded with every sample.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from native_search import contiguous, load, uniform
from search_diagnostics import Diagnostics

WORK_SUM = ('histories', 'setup_histories', 'rows_updated', 'seat_updates', 'boundary_calls', 'boundary_requests',
            'boundary_histories', 'cache_hits', 'continuation_histories', 'nested_solves', 'nested_iterations',
            'nested_histories', 'nested_rows_updated', 'nested_unreached', 'provisional_evaluations',
            'provisional_accepted', 'provisional_histories', 'provisional_wasted', 'adaptive_checks', 'early_accepted',
            'tremble_checks', 'tremble_rejections', 'accepted_error', 'residual_error')


def loadavg():
    try:
        return [float(x) for x in Path('/proc/loadavg').read_text().split()[:3]]
    except OSError:
        return None


KINDS = ('reuse_accepted', 'early_accepted', 'max_satisfied', 'max_exhausted', 'max_untested', 'unreached', 'cache')


def log_summary(search):
    """S5-0: counts of evaluations by outcome and residual-gap statistics (exhausted: maximum reached, gap > tau)."""
    log = search.evaluation_log()
    if not log:
        return None
    kind, gap = np.asarray(log['kind']), np.asarray(log['gap'])
    out = dict(counts={k: int(np.sum(kind == i)) for i, k in enumerate(KINDS)}, evaluations=int(len(kind)))
    for name, sel in (('exhausted', kind == 3), ('untested', kind == 4), ('accepted', (kind == 0) | (kind == 1)),
                      ('satisfied_at_max', kind == 2)):
        g = gap[sel & np.isfinite(gap)]
        out[name] = (dict(max=float(g.max()), q50=float(np.quantile(g, .5)), q90=float(np.quantile(g, .9)),
                          q99=float(np.quantile(g, .99)), mean=float(g.mean())) if len(g) else None)
    return out


def reference_policy(name, path):
    """High-accuracy full-depth native PDCFR+ realization average (cached)."""
    path = Path(path)
    if path.exists():
        with np.load(path) as data:
            return data['policy'], float(data['exploit']), int(data['rounds'])
    ns = load()
    rounds = {'ld6': 3000, 'leduc': 20000, 'kuhn13': 20000, 'kuhn': 20000}[name]
    search = ns.Search(name, 'materialized', 'full', 'profile')
    search.advance(rounds)
    p = search.stitch(True)
    e = ns.exploit(name, p)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, policy=p, exploit=e, rounds=rounds)
    return p, e, rounds


class Certificate:
    """#67's pinned-root security interval (root rows of seat 0 pinned, all descendants free) and the strict
    incumbent replacement rule. Available for KP3, KP13 and Leduc; LD6 is not attempted (Python tree and LP)."""

    def __init__(self, name, blueprint, margin):
        from decision_operators import strict_replacement
        from four_quadrant_cfr import materialized
        from pinned_root_oracle import PinnedOracle
        self.replace = strict_replacement
        self.oracle = PinnedOracle(materialized(name))
        self.margin = margin
        self.incumbent = self.oracle.solve(blueprint, verify=True)
        self.incumbent_policy = blueprint.copy()
        self.first = None

    def __call__(self, candidate, seconds):
        security = self.oracle.solve(candidate, verify=True)
        accepted = bool(self.replace(security.lower, self.incumbent.upper, margin=self.margin))
        if accepted:
            self.incumbent = security
            self.incumbent_policy = candidate.copy()
            if self.first is None:
                self.first = seconds
        v = self.oracle.equilibrium.value
        return dict(pinned_loss=max(0., v - security.value), range_certificate=[security.lower, security.upper],
                    accepted=accepted, incumbent_loss=max(0., v - self.incumbent.value),
                    first_certified_improvement_seconds=self.first)


def samples(rounds, every, extra=()):
    marks = {rounds, *[x for x in extra if 0 < x <= rounds]}
    k = 1
    while k <= rounds:
        marks.add(k)
        k *= 2
    if every:
        marks.update(range(every, rounds + 1, every))
    return sorted(marks)


def run(args):
    ns = load()
    name = args.game
    blueprint = uniform(name)
    if args.blueprint:
        with np.load(args.blueprint) as data:
            blueprint = contiguous(data['policy'])
    reference, reference_exploit, reference_rounds = reference_policy(name, args.reference)
    diagnostics = Diagnostics(name, reference)
    certificate = None
    if name in ('kuhn', 'kuhn13', 'leduc') and not args.no_certificate:
        certificate = Certificate(name, blueprint, args.margin)
    horizons = args.horizon.split(',')
    totals = {k: 0 for k in WORK_SUM}
    deploy_totals = {k: 0 for k in WORK_SUM}
    gap_max = 0.
    clock = dict(search=0., setup=0., stitch=0., certification=0., diagnostics=0., exploit=0.)
    memory_peak = {}
    cumulative = 0
    search = None
    rows = []
    with Path(args.output).open('x', buffering=1) as stream:
        for stage, horizon in enumerate(horizons):
            t0 = perf_counter()
            fresh = ns.Search(name, args.topology, horizon, args.boundary, blueprint=blueprint,
                              nested_iterations=args.nested_iterations, nested_tolerance=args.nested_tolerance,
                              nested_check=args.nested_check, provisional_tolerance=args.provisional_tolerance,
                              adaptive=json.loads(args.adaptive) if args.adaptive else None)
            carried = []
            if search is not None:
                if args.reuse == 'cold':
                    pass
                else:
                    carried = fresh.transfer(search, args.reuse).tolist()
                for k in WORK_SUM:
                    totals[k] += search.work()[k]
                    deploy_totals[k] += search.deploy_work()[k]
                gap_max = max(gap_max, search.work()['nested_gap_max'], search.deploy_work()['nested_gap_max'])
            search = fresh
            clock['setup'] += perf_counter() - t0
            info = search.info()
            done = 0
            for mark in [0] + samples(args.rounds, args.sample_every, (args.resume_at,) if stage == 0 else ()):
                if mark > done:
                    t0 = perf_counter()
                    search.advance(mark - done)
                    clock['search'] += perf_counter() - t0
                    cumulative += mark - done
                    done = mark
                t0 = perf_counter()
                average = search.stitch(True)
                current = search.stitch(False)
                accumulated = search.stitch_accumulated() if hasattr(search, 'stitch_accumulated') else None
                clock['stitch'] += perf_counter() - t0
                t0 = perf_counter()
                br_avg = ns.best_responses(name, average)
                br_cur = ns.best_responses(name, current)
                e_acc = None if accumulated is None else max(0., sum(ns.best_responses(name, accumulated)) / 2)
                clock['exploit'] += perf_counter() - t0
                e_avg, e_cur = max(0., sum(br_avg) / 2), max(0., sum(br_cur) / 2)
                # Primary deployment: the exact complete-strategy average (prefix realization average plus the
                # continuation average accumulated from the solves used by the updates). #67's re-solve at the
                # average prefix ranges ('resolve') is the control. Without a deploying boundary both coincide.
                deployed, e_dep = (accumulated, e_acc) if accumulated is not None else (average, e_avg)
                cert = None
                if certificate is not None:
                    t0 = perf_counter()
                    cert = certificate(deployed, clock['search'] + clock['setup'] + clock['stitch'])
                    clock['certification'] += perf_counter() - t0
                diag = None
                if mark in (0, args.rounds) or (mark & (mark - 1)) == 0:
                    t0 = perf_counter()
                    diag = dict(deployed=diagnostics.report(deployed, e_dep, forced=args.forced),
                                current=diagnostics.report(current, e_cur))
                    if accumulated is not None:
                        diag['resolve'] = diagnostics.report(average, e_avg)
                    clock['diagnostics'] += perf_counter() - t0
                work, deploy = search.work(), search.deploy_work()
                w = {k: totals[k] + work[k] for k in WORK_SUM}
                dw = {k: deploy_totals[k] + deploy[k] for k in WORK_SUM}
                w['nested_gap_max'] = max(gap_max, work['nested_gap_max'])
                w['nested_gap_mean_stage'] = work['nested_gap_mean']
                dw['nested_gap_max'] = max(gap_max, deploy['nested_gap_max'])
                w['total_histories'] = (w['histories'] + w['setup_histories'] + w['continuation_histories']
                                        + w['nested_histories'] + w['provisional_histories'])
                dw['total_histories'] = dw['histories'] + dw['nested_histories']
                memory = search.memory()
                for k, v in memory.items():
                    memory_peak[k] = max(memory_peak.get(k, 0), v)
                row = dict(schema=2, game=name, boundary=args.boundary, topology=args.topology,
                           evaluation_outcomes=log_summary(search) if args.boundary == 'nested' else None,
                           provisional_tolerance=args.provisional_tolerance,
                           nested_iterations=args.nested_iterations, nested_tolerance=args.nested_tolerance,
                           horizons=args.horizon, horizon=horizon, stage=stage, stage_round=mark, rounds=cumulative,
                           reuse=args.reuse, carried_rows=carried if mark == 0 else None,
                           carried_count=len(carried), active_rows=int(info['rows']),
                           boundary_states=len(info['boundary']), boundary_histories=int(info['leaves']),
                           exploit_deployed=e_dep, exploit_resolve=e_avg, exploit_average=e_avg, exploit_current=e_cur,
                           exploit_accumulated=e_acc, continuation_average_bytes=memory['continuation_average'],
                           strategic_bytes=memory['strategic'] + memory['evaluator_strategic'],
                           persistent_bytes=memory['strategic'] + memory['continuation_average'],
                           transient_bytes=memory['evaluator_strategic'] - memory['continuation_average']
                           + memory['evaluator_working'] + memory['working'], adaptive=args.adaptive,
                           best_responses_average=list(br_avg),
                           best_responses_current=list(br_cur), certificate=cert, diagnostics=diag,
                           work=w, deploy_work=dw, seconds=dict(clock), memory=memory, memory_peak=dict(memory_peak),
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                           loadavg=loadavg(), reference_exploit=reference_exploit, reference_rounds=reference_rounds)
                print(json.dumps(row), file=stream)
                rows.append(row)
                if args.verbose:
                    print(f"{args.output} stage {stage} {horizon} r{cumulative}: deployed {e_dep:.4g} resolve {e_avg:.4g} "
                          f"cur {e_cur:.4g} search {clock['search']:.2f}s", flush=True)
                if args.resume_at and mark == args.resume_at and stage == 0:
                    # Exact continuation of the same problem through a complete checkpoint and a fresh object.
                    state = search.state()
                    resumed = ns.Search(name, args.topology, horizon, args.boundary, blueprint=blueprint,
                                        nested_iterations=args.nested_iterations, nested_tolerance=args.nested_tolerance,
                                        nested_check=args.nested_check, provisional_tolerance=args.provisional_tolerance,
                                        adaptive=json.loads(args.adaptive) if args.adaptive else None)
                    resumed.set_state(state['current'], state['regret'], state['average'], state['innovation'],
                                      state['clock'], state['rounds'], evaluator=state['evaluator'], work=state['work'])
                    search = resumed
    last = rows[-1]
    print(Path(args.output).name, last['rounds'], f"deployed {last['exploit_deployed']:.4g}",
          f"resolve {last['exploit_resolve']:.4g}", f"cur {last['exploit_current']:.4g}",
          f"search {last['seconds']['search']:.2f}s", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('kuhn', 'kuhn13', 'leduc', 'ld6'), required=True)
    parser.add_argument('--horizon', required=True, help="'full', 'round', 'd<k>' or a comma-separated ladder")
    parser.add_argument('--boundary', choices=('profile', 'nested'), default='profile')
    parser.add_argument('--topology', choices=('procedural', 'materialized'), default='materialized')
    parser.add_argument('--nested-iterations', type=int, default=256)
    parser.add_argument('--nested-tolerance', type=float, default=0.)
    parser.add_argument('--nested-check', type=int, default=0)
    parser.add_argument('--adaptive', default=None, help='S4 adaptive budget settings as JSON (rule, low, high, check, '
                        'reuse, threshold, tolerance, power, budget, tremble, tremble_tolerance)')
    parser.add_argument('--forced', action='store_true', help='forced-entry deterrence diagnostics')
    parser.add_argument('--provisional-tolerance', type=float, default=0.,
                        help='provisional evaluation before commit: re-evaluate the previous continuation, accept if '
                             'its conditional gap <= tolerance, else re-solve (S3c)')
    parser.add_argument('--reuse', choices=('cold', 'policy', 'compatible', 'all', 'average'), default='cold')
    parser.add_argument('--resume-at', type=int, default=0, help='checkpoint and resume in a fresh object at this round')
    parser.add_argument('--rounds', type=int, default=256, help='rounds per stage')
    parser.add_argument('--sample-every', type=int, default=0)
    parser.add_argument('--blueprint', type=Path)
    parser.add_argument('--reference', default=None)
    parser.add_argument('--margin', type=float, default=2e-9)
    parser.add_argument('--no-certificate', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.reference is None:
        args.reference = f'results/native-search/reference/{args.game}.npz'
    run(args)


if __name__ == '__main__':
    main()
