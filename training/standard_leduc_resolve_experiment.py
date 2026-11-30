"""Audit safe Leduc resolving and repeat the frozen-checkpoint comparison. BSL-1.0."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from standard_leduc_resolve import Boundary, Resolver, TOLERANCE
from standard_leduc_search import deploy, kernel_pass, layouts, reach_pass
from standard_leduc_search_experiment import (BUDGETS, INTERMEDIATE, SAVED, evaluate_policy,
                                              nash_grafts, read_checkpoint, score)
from standard_leduc_spectral import behavior, solve
from standard_neural_capacity import Features
from strategic_acceleration import GameChart
from tabular_leduc import best_response


# Signed opponent BR utilities by the seat that owns the tested policy.
def br_against(chart, policy):
    x, y = chart.realization(policy[chart.game.ids].reshape(chart.neutral.shape))
    return np.array([best_response(chart.rows[1], -(chart.transpose @ x)),
                     best_response(chart.rows[0], chart.matrix @ y)])


def unsafe_control(chart, resolver, nash, prior):
    game = chart.game
    c, n, o = resolver.children, resolver.counts, resolver.owners
    nodes = np.arange(game.N)
    exact = game.term.copy()
    kernel_pass(nash, c, n, nodes, o, exact)
    bad, _, *_ = deploy(nash, chart.neutral_tree, .25, 1, c, n, o, game.ids,
                        *layouts(game, 1), exact)
    reach = np.ones((game.N, 2, 3))
    reach_pass(nash, c, n, nodes, o, reach)
    graft = nash_grafts(chart, nash, bad, reach, 1)
    result = score(chart, bad)
    reference = next(r for r in prior['rows'] if r['checkpoint'] == 'nash'
                     and r['depth'] == 1 and r['leaves'] == 'exact'
                     and r['initialization'] == 'warm' and r['iterations'] == 1)
    np.testing.assert_allclose(result['exploit_micro_bb'], reference['exploit_micro_bb'], atol=1e-6)
    np.testing.assert_allclose(graft['off_path_only']['exploit_micro_bb'],
                               result['exploit_micro_bb'], atol=1e-6)
    assert graft['on_path_only']['exploit_micro_bb'] < 1e-6
    return dict(**result, graft=graft)


def audit(chart, resolver, nash):
    game = chart.game
    baseline = br_against(chart, nash)
    values_by_seat = []
    changes = []
    for hero in (0, 1):
        reach, values = resolver.trace(nash, 0, hero, np.ones(3))
        other_reach = resolver.trace(nash, 0, 1-hero, np.ones(3))[0]
        np.testing.assert_allclose(values[0].sum(), baseline[hero], atol=1e-13)
        values_by_seat.append((reach, values))
        scaled = resolver.trace(nash, 0, hero, np.full(3, 5.))[1]
        np.testing.assert_allclose(scaled, values * 5, atol=1e-13)
        for h in game.ids[1:]:
            b = Boundary(reach[h], values[h])
            r2, v2 = resolver.trace(nash, h, hero, b.reach)
            nodes = resolver.subtrees[h]
            np.testing.assert_allclose(r2[nodes], reach[nodes], atol=1e-14)
            np.testing.assert_allclose(v2[nodes], values[nodes], atol=1e-14)
            for depth in (None, 1, 2):
                new, _, _, info = resolver.resolve(nash, h, hero, b, depth)
                assert np.array_equal(new[resolver.owners != hero], nash[resolver.owners != hero])
                assert np.array_equal(new[~resolver.editable(h, hero, depth)],
                                      nash[~resolver.editable(h, hero, depth)])
                br = br_against(chart, new)
                assert np.max(br - baseline) < 1e-11
                if b.reach.sum() == 0.:
                    assert info['status'] == 'skipped' and np.array_equal(new, nash)
                changes.append(dict(root=int(h), hero=hero, depth=depth,
                                    zero_hero=int(np.count_nonzero(b.reach == 0.)),
                                    zero_opponent=int(np.count_nonzero(other_reach[h] == 0.)),
                                    zero_joint=bool(np.sum(chart.deck[h] *
                                                    (b.reach[:, None] * other_reach[h][None, :]
                                                     if hero == 0 else
                                                     other_reach[h][:, None] * b.reach[None, :])) == 0.),
                                    opponent_br_increase_chips=float(br[hero] - baseline[hero]),
                                    **info))
    # A leaf must supply a function of incoming reach when ancestors reweight it.
    gap, game_node = 0., None
    for hero in (0, 1):
        for h in game.ids:
            a = np.array([1., 0., 0.])
            b = np.array([0., .5, .5])
            va = resolver.trace(nash, h, hero, a)[1][h]
            vb = resolver.trace(nash, h, hero, b)[1][h]
            vab = resolver.trace(nash, h, hero, a + b)[1][h]
            assert np.min(va + vb - vab) > -1e-12
            largest = float(np.max(va + vb - vab))
            if largest > gap:
                gap, game_node = largest, (int(h), hero)
    assert gap > 0.
    return dict(individual=changes, continuation_nonadditivity_chips=gap,
                continuation_nonadditivity_root_and_hero=game_node,
                nash_entry_caps=[values[0].tolist() for _, values in values_by_seat])


def configuration(chart, resolver, p, boundaries, depth, budget, init):
    reports, seat_scores, visits = [], [], 0
    baseline = br_against(chart, p)
    inference = 0.
    for hero in (0, 1):
        t = perf_counter()
        p, stats, traversed = resolver.recursive(p, hero, boundaries[hero],
                                                depth, budget, init == 'warm')
        inference += perf_counter() - t
        visits += traversed
        br = br_against(chart, p)
        assert np.max(br - baseline) <= 2e-10, (hero, depth, budget, init, br, baseline)
        if hero == 0:
            assert abs(br[1] - baseline[1]) < 1e-12
        reports.extend(dict(hero=hero, **row) for row in stats)
        seat_scores.append(br.tolist())
    np.testing.assert_allclose(p[chart.game.ids].sum(axis=-1), 1., atol=1e-13)
    assert np.min(p) >= 0. and not np.any(p * (chart.neutral_tree == 0.))
    return dict(depth=depth, budget=budget, initialization=init,
                opponent_br_before_chips=baseline.tolist(),
                opponent_br_after_each_seat_chips=seat_scores,
                local_seconds=inference, node_visits=visits,
                accepted=sum(row['status']=='accepted' for row in reports),
                rejected=sum(row['status']=='fallback' for row in reports),
                skipped=sum(row['status']=='skipped' for row in reports),
                solver_failures=sum(row['status']=='solver_failure' for row in reports),
                changed_before_check=sum(row['candidate_changed'] for row in reports),
                deployed_changes=sum(row['candidate_changed'] and row['status']=='accepted'
                                     for row in reports),
                largest_candidate_excess_chips=max(row['excess_chips'] for row in reports),
                **score(chart, p)), reports


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    chart = GameChart('leduc', include_face=False)
    features = Features(chart)
    resolver = Resolver(chart)
    nash = behavior(chart.game, solve(chart.game), chart.neutral_tree)
    with gzip.open(args.unsafe, 'rt') as stream:
        prior = json.load(stream)
    unsafe = unsafe_control(chart, resolver, nash, prior)
    exact_audit = audit(chart, resolver, nash)
    print('one-seat exact controls passed', flush=True)
    # JIT warmup is outside configuration timing.
    resolver.resolve(nash, int(chart.game.ids[1]), 0,
                     resolver.boundary(nash, int(chart.game.ids[1]), 0), budget=1)
    result = dict(unsafe=unsafe, exact_audit=exact_audit, rows=[], configurations=[],
                  baseline=[], tolerance_chips=TOLERANCE)
    configs = [(d, None, 'lp') for d in (None, 1, 2)]
    configs += [(d, b, init) for d in (None, 1, 2) for b in BUDGETS for init in ('cold', 'warm')]
    result['configurations'] = configs
    archived = [(name, r) for name in (*SAVED, *INTERMEDIATE) for r in ('current', 'average')]
    manifest = json.loads((args.inputs / 'checkpoint-sha256.json').read_text())
    frozen_hashes = {}
    for name in (*SAVED, *INTERMEDIATE):
        cp = args.inputs / f'{name}.pt.gz'
        payload = hashlib.sha256(gzip.decompress(cp.read_bytes())).hexdigest()
        assert payload == prior['checkpoint_payload_sha256'][name]
        if name in SAVED:
            assert payload == manifest[cp.name]
        frozen_hashes[name] = payload
    result['frozen_checkpoint_payload_sha256'] = frozen_hashes
    args.output.mkdir()
    with gzip.open(args.output / 'local-results.jsonl.gz', 'wt') as local:
        for name, readout in [('nash', 'exact'), *archived]:
            if name == 'nash':
                p, inference = nash, 0.
            else:
                p, _, inference = evaluate_policy(read_checkpoint(args.inputs / f'{name}.pt.gz'),
                                                 readout, features)
            base = score(chart, p)
            original = next(row for row in prior['controls'] if row['checkpoint'] == name
                            and row['readout'] == readout)
            np.testing.assert_allclose(base['exploit_micro_bb'], original['exploit_micro_bb'], atol=1e-6)
            t = perf_counter()
            boundaries = [resolver.boundary(p, 0, h) for h in (0, 1)]
            boot_seconds = perf_counter() - t
            result['baseline'].append(dict(checkpoint=name, readout=readout,
                                           blueprint_seconds=inference,
                                           oracle_bootstrap_seconds=boot_seconds, **base))
            for depth, budget, init in configs:
                row, local_reports = configuration(chart, resolver, p, boundaries, depth, budget, init)
                if name == 'nash':
                    assert row['exploit_micro_bb'] < 1e-4, row
                row.update(checkpoint=name, readout=readout,
                           complete_seconds=inference + boot_seconds + row['local_seconds'],
                           delta_micro_bb=row['exploit_micro_bb'] - base['exploit_micro_bb'])
                result['rows'].append(row)
                for log in local_reports:
                    log.update(checkpoint=name, readout=readout, depth=depth,
                               budget=budget, initialization=init)
                    local.write(json.dumps(log, separators=(',', ':'), allow_nan=False) + '\n')
            print(name, readout, base['exploit_micro_bb'],
                  min(r['exploit_micro_bb'] for r in result['rows']
                      if r['checkpoint'] == name and r['readout'] == readout), flush=True)
    for name, digest in frozen_hashes.items():
        assert hashlib.sha256(gzip.decompress((args.inputs / f'{name}.pt.gz').read_bytes())).hexdigest() == digest
    with gzip.open(args.output / 'sweep.json.gz', 'wt') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--unsafe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
