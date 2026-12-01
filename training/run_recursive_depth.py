"""Reproduce the balanced recursive-search benchmarks. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from decision_operators import strict_replacement
from four_quadrant_cfr import initial, materialized
from generic_neural_tree import best_responses, evaluate, forward
from pinned_root_oracle import PinnedOracle
from recursive_depth import Boundary, DepthProblem, PokerAdapter, RecursiveCFR, Work


def problem(adapter, horizon):
    if horizon == 'full':
        return DepthProblem(adapter)
    if horizon == 'round':
        return DepthProblem(adapter, cut=lambda ctx, _: ctx.state.data[0] == 1)
    return DepthProblem(adapter, int(horizon))


def frozen_policy(source, name, adapter, mapping, kind):
    if source.suffix == '.npz':
        with np.load(source) as payload:
            return payload[kind][np.argsort(mapping)]
    import torch

    from belief_bootstrap_net import public_policy
    from closed_loop_cfr import ClosedLoop, Experiment
    torch.set_num_threads(1)
    with gzip.open(source, 'rb') as stream:
        payload = torch.load(stream, weights_only=False)
    if 'blueprint' in payload:
        from recursive_frozen_value import frozen_policy as decode
        return decode(payload, adapter)
    parameters = {k: v for k, v in payload['cfg'].items() if k in Experiment.__dataclass_fields__}
    parameters['topology'] = 'materialized'
    run = ClosedLoop(Experiment(**parameters))
    net = run.average_net if kind == 'deployed' else run.current_net
    net.load_state_dict(payload[kind])
    with torch.no_grad():
        decoded = public_policy(run.game, net(run.game.features))
    rows = np.array([adapter.game.indices[tuple(group)] for group in run.game.game.groups])
    return decoded[np.argsort(rows)]


def run(args):
    started = perf_counter()
    adapter = PokerAdapter(args.game)
    discovery = adapter.game.generated_edges + 1
    tree = materialized(args.game)
    mapping = np.array([adapter.game.indices[tuple(row)] for row in tree.groups])
    blueprint = initial(adapter.counts, adapter.width)[0]
    if args.blueprint:
        blueprint = frozen_policy(args.blueprint, args.game, adapter, mapping, args.readout)
    neural = None
    if args.mode == 'neural':
        from recursive_frozen_value import FrozenValues
        neural = FrozenValues(args.neural)
    cert_start = perf_counter()
    oracle = PinnedOracle(tree)
    initial_cert = oracle.solve(blueprint[mapping], verify=True)
    cert_seconds = perf_counter() - cert_start
    if args.warmup:
        # Force strategic and exact diagnostic JIT initialization without
        # mutating the measured strategy.
        probe = problem(adapter, 'full')
        RecursiveCFR(probe, Boundary(probe, 'profile', blueprint), blueprint).step()
        best_responses(blueprint[mapping], tree.data)
        started = perf_counter() - cert_seconds
    incumbent = initial_cert
    incumbent_policy = blueprint.copy()
    work_total = Work()
    setup_visits, setup_seconds, reference_seconds = discovery, 0., 0.
    prefix_seconds, stitch_seconds = 0., 0.
    cumulative = 0
    search = None
    rows = []
    first_useful = None
    with args.output.open('x', buffering=1) as stream:
        for stage, horizon in enumerate(args.horizon.split(',')):
            t0 = perf_counter()
            depth = problem(adapter, horizon)
            boundary_mode = args.mode if horizon != 'full' else 'profile'
            boundary = Boundary(depth, boundary_mode, blueprint, args.selector, neural, args.entry_caps and horizon != 'full')
            setup_visits += depth.setup_visits+boundary.setup_visits
            setup_seconds += perf_counter()-t0
            search = (RecursiveCFR(depth, boundary, blueprint) if search is None
                      else search.deepen(depth, boundary, blueprint, args.reuse))
            for tag in range(args.rounds+1):
                if tag:
                    t0 = perf_counter()
                    search.step()
                    prefix_seconds += perf_counter()-t0
                    cumulative += 1
                if (tag in (0, args.rounds) or (tag >= args.sample_every
                                              and (tag % args.sample_every == 0))):
                    b0 = perf_counter()
                    candidate = search.state[0].copy() if tag == 0 else search.strategy()
                    stitch_seconds += perf_counter()-b0
                    # Pin the acting player's root rows only. Both seats'
                    # descendants remain free in the independent security LP.
                    t0 = perf_counter()
                    security = oracle.solve(candidate[mapping], verify=True)
                    accepted = strict_replacement(security.lower, incumbent.upper, margin=args.margin)
                    cert_seconds += perf_counter()-t0
                    if accepted:
                        incumbent = security
                        incumbent_policy = candidate.copy()
                        if first_useful is None:
                            first_useful = perf_counter()-started-reference_seconds
                    seconds = perf_counter()-started-reference_seconds
                    t0 = perf_counter()
                    responses = best_responses(candidate[mapping], tree.data)
                    accepted_br = best_responses(incumbent_policy[mapping], tree.data)
                    q, _ = evaluate(candidate[mapping], forward(candidate[mapping], tree.data), tree.data, oracle.seat)
                    root = oracle.rows
                    legal = np.arange(q.shape[1])[None, :] < tree.counts[root, None]
                    root_gap = np.max(np.max(np.where(legal, q[root], -np.inf), axis=1)
                                      - (candidate[mapping][root]*q[root]).sum(1))
                    reference_seconds += perf_counter()-t0
                    work = {field: getattr(work_total, field)+getattr(search.work, field)
                            for field in work_total.__dataclass_fields__}
                    row = dict(schema=2, game=args.game, mode=boundary_mode, horizon=horizon, stage=stage,
                               stage_round=tag, rounds=cumulative, reuse=args.reuse,
                               initial_pinned_loss=oracle.equilibrium.value-initial_cert.value,
                               pinned_loss=max(0., oracle.equilibrium.value-security.value),
                               incumbent_loss=max(0., oracle.equilibrium.value-incumbent.value),
                               range_certificate=[security.lower, security.upper], accepted=bool(accepted),
                               entry_caps=args.entry_caps, max_cap_slack=max(work_total.cap_slack, search.work.cap_slack),
                               root_profile_residual=float(root_gap),
                               root_row_tv=float(.5*np.abs(candidate[mapping][root]-blueprint[mapping][root]).sum(1).max()),
                               exploitability=max(0., float(responses.sum()/2)),
                               best_responses=responses.tolist(), incumbent_profile_exploitability=max(0., float(accepted_br.sum()/2)),
                               first_certified_improvement_seconds=first_useful, elapsed_seconds=seconds,
                               prefix_seconds=prefix_seconds, suffix_stitch_seconds=stitch_seconds,
                               certification_seconds=cert_seconds, offline_evaluation_seconds=reference_seconds,
                               setup_seconds=setup_seconds, setup_visits=setup_visits,
                               search_visits=work['prefix'], boundary_lp_calls=work['solves'],
                               boundary_calls=work['messages'], boundary_cache_hits=work['cache_hits'], neural_unsupported=work['neural_unsupported'],
                               strategic_bytes=sum(x.nbytes for x in search.state)+search.clock.nbytes,
                               boundary_array_bytes=boundary.array_bytes,
                               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                               preserved_rows=int(np.count_nonzero(search.clock > tag)),
                               blueprint=None if args.blueprint is None else str(args.blueprint))
                    print(json.dumps(row), file=stream)
                    rows.append(row)
            for field in work_total.__dataclass_fields__:
                old, new = getattr(work_total, field), getattr(search.work, field)
                setattr(work_total, field, max(old, new) if field == 'cap_slack' else old+new)
    print(args.output.name, len(rows), rows[-1]['pinned_loss'], rows[-1]['exploitability'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('kuhn', 'kuhn13', 'leduc'), required=True)
    parser.add_argument('--mode', choices=('profile', 'equilibrium', 'neural'), default='equilibrium')
    parser.add_argument('--horizon', required=True)
    parser.add_argument('--reuse', choices=('cold', 'policy', 'compatible'), default='cold')
    parser.add_argument('--entry-caps', action='store_true')
    parser.add_argument('--selector', type=int, choices=(-1, 0, 1), default=0)
    parser.add_argument('--blueprint', type=Path)
    parser.add_argument('--readout', choices=('deployed', 'current'), default='deployed')
    parser.add_argument('--neural', type=Path)
    parser.add_argument('--rounds', type=int, default=128)
    parser.add_argument('--sample-every', type=int, default=16)
    parser.add_argument('--margin', type=float, default=2e-9)
    parser.add_argument('--warmup', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.sample_every < 1 or args.margin < 0:
        parser.error('rounds and sample spacing must be positive, and margin nonnegative')
    if 'round' in args.horizon.split(',') and args.game != 'leduc':
        parser.error('the round boundary is only defined in Leduc')
    if args.entry_caps and args.mode != 'equilibrium':
        parser.error('entry caps require equilibrium leaves')
    if args.mode == 'neural' and not args.neural:
        parser.error('the neural boundary requires --neural')
    run(args)


if __name__ == '__main__':
    main()
