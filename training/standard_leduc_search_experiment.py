"""Frozen-policy Leduc search sweep. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import hashlib
import platform
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
import torch

from standard_leduc_search import cfv, deploy, kernel_pass, layouts, local_solve, reach_pass
from standard_leduc_spectral import behavior, solve
from standard_neural_capacity import Features, SharedFeatureNet, probabilities
from strategic_acceleration import GameChart
from tabular_leduc import best_response


BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128)
SAVED = ('seed-0', 'seed-42', 'seed-43')
INTERMEDIATE = ('step-1', 'step-10', 'step-100', 'step-2000', 'step-10000')
WARM_MASS = 0.25


def read_checkpoint(path):
    with gzip.open(path, 'rb') as stream:
        return torch.load(stream, map_location='cpu', weights_only=True)


def score(chart, p):
    plans = chart.realization(p[chart.game.ids].reshape(chart.neutral.shape))
    matrix = chart.matrix
    x, y = plans
    value = x @ (matrix @ y)
    best = [best_response(chart.rows[0], matrix @ y),
            best_response(chart.rows[1], -(chart.transpose @ x))]
    gain = (np.array(best) - [value, -value]) * 500_000
    return dict(exploit_micro_bb=max(0., float(gain.mean())),
                seat_improvement_micro_bb=gain.tolist())


def evaluate_policy(state, readout, feat):
    ids = feat.chart.game.ids
    net = SharedFeatureNet(state['feature_dim'], state['width'], state['seed'])
    net.load_state_dict(state['model'])
    archived = state['average']
    np.testing.assert_array_equal(net.head.weight.detach().numpy(), archived[:-1].numpy().T)
    np.testing.assert_array_equal(net.head.bias.detach().numpy(), archived[-1].numpy())
    with torch.no_grad():
        weights = state[readout]
        net.head.weight.copy_(weights[:-1].T)
        net.head.bias.copy_(weights[-1])
        x = torch.from_numpy(feat.static[ids])
        mask = torch.from_numpy(feat.mask)
        samples = []
        for _ in range(7):
            start = perf_counter()
            hidden = net.features(x)
            output = probabilities(net.head(hidden).reshape(-1, 3, 3), mask, 'positive')
            samples.append(perf_counter() - start)
    p = np.zeros_like(feat.chart.neutral_tree)
    p[ids, :, :3] = output.numpy()
    return p, hidden.numpy(), median(samples)


def leaf_model(game, ids, hidden, target, deck, width):
    design = np.column_stack((hidden[:, :width], np.ones(len(ids))))
    fit_start = perf_counter()
    weights, _, rank, _ = lstsq(design, target[ids].reshape(-1, 9), lapack_driver='gelsd')
    fit = perf_counter() - fit_start
    samples = []
    values = game.term.copy()
    for _ in range(7):
        start = perf_counter()
        values[ids] = (design @ weights).reshape(-1, 3, 3) * (deck[ids] > 0.)
        samples.append(perf_counter() - start)
    return values, weights, int(rank), fit, median(samples)


def leaf_error(predicted, exact, reaches, ids, deck):
    err = predicted[ids] - exact[ids]
    feasible = deck[ids] > 0.
    ranges = reaches[ids]
    mass = ranges.sum(axis=-1, keepdims=True)
    ranges = np.divide(ranges, mass, out=np.full_like(ranges, 1. / 3), where=mass > 0.)
    # Same six-output conditioning used by local regret updates.
    doubly_conditioned = np.concatenate((
        np.einsum('hrs,hs->hr', err, ranges[:, 1]),
        -np.einsum('hrs,hr->hs', err, ranges[:, 0])), axis=1)
    return dict(coefficient_rmse_chips=float(np.sqrt(np.mean(err[feasible] ** 2))),
                coefficient_max_chips=float(np.max(abs(err[feasible]))),
                cfv_rmse_chips=float(np.sqrt(np.mean(doubly_conditioned ** 2))),
                cfv_max_chips=float(np.max(abs(doubly_conditioned))))


def layout_checks(chart, blueprint, exact, layout, depth):
    game = chart.game
    children, counts = chart.tree[:2]
    neutral = chart.neutral_tree
    nodes, kinds, lengths = layout
    frontier = set()
    for i, root in enumerate(game.ids):
        kept = nodes[i, :lengths[i]]
        codes = kinds[i, :lengths[i]]
        code = dict(zip(kept, codes))

        def verify(h, used):
            actor = game.owner[h]
            if actor >= 0 and used[actor] == depth:
                assert code[h] == -3 and all(c not in code for c in game.ch[h])
                frontier.add(h)
                return
            assert code[h] == actor
            if actor >= 0:
                used = tuple(n + (seat == actor) for seat, n in enumerate(used))
            for child in game.ch[h]:
                verify(child, used)

        verify(root, (0, 0))
        values = exact.copy()
        values[kept[codes > -1]] = 0.
        values[kept[codes == -2]] = 0.
        kernel_pass(blueprint, children, counts, kept, codes, values)
        np.testing.assert_allclose(values[root], exact[root], atol=2e-15, rtol=0.)
        incoming = np.array([[.15, .55, .30], [.1, .2, .7]])
        for seat in range(2):
            pair = values[root] if seat == 0 else -values[root].T
            np.testing.assert_allclose(
                [cfv(values[root], incoming[1-seat], seat, rank) for rank in range(3)],
                pair @ incoming[1-seat], atol=2e-15, rtol=0.)
        # Independently calculate the first root update with frozen uniform or
        # warm continuation on the truncated tree and explicit matrix sums.
        first = game.owner[root]
        for warm in (0., WARM_MASS):
            initial = blueprint if warm else neutral
            trial = exact.copy()
            kernel_pass(initial, children, counts, kept, codes, trial)
            q = np.stack([(trial[c] if first == 0 else -trial[c].T) @ incoming[1-first]
                          for c in game.ch[root]], axis=1)
            p = initial[root, :, :counts[root]]
            new = np.maximum(0., warm * p + q - (q * p).sum(axis=1, keepdims=True))
            total = new.sum(axis=1, keepdims=True)
            expected = np.divide(new, total, out=neutral[root, :, :counts[root]].copy(),
                                 where=total > 0.)
            actual, _, _, _ = local_solve(blueprint, neutral, warm, 1, children, counts,
                                          kept, codes, incoming, exact)
            np.testing.assert_allclose(actual[:, :counts[root]], expected, atol=1e-12, rtol=0.)
    return np.array(sorted(frontier), dtype=int)


def verify_policy(chart, policy, reach, owners, children, counts, nodes):
    ids = chart.game.ids
    np.testing.assert_allclose(policy[ids].sum(axis=-1), 1., atol=1e-14)
    assert np.min(policy) >= 0.
    assert not np.any(policy * (chart.neutral_tree == 0.))
    check = np.zeros_like(reach)
    check[0] = 1.
    reach_pass(policy, children, counts, nodes, owners, check)
    np.testing.assert_array_equal(check, reach)


def nash_grafts(chart, nash, searched, reach, depth):
    """Replace disjoint blueprint rows to locate the first-iteration regression."""
    game = chart.game
    joint = chart.deck * reach[:, 0, :, None] * reach[:, 1, None, :]
    actor_mass = np.where(np.asarray(game.owner)[:, None] == 0,
                          joint.sum(axis=2), joint.sum(axis=1))
    decision = np.asarray(game.owner)[:, None] >= 0
    on_path = decision & (actor_mass > 1e-14)
    public = np.broadcast_to(joint.sum(axis=(1, 2))[:, None] > 1e-14, on_path.shape)
    root = np.broadcast_to(np.arange(game.N)[:, None] == 0, on_path.shape)
    masks = dict(root_only=root, on_path_only=on_path,
                 off_path_only=decision & ~on_path,
                 reached_public_histories=decision & public)
    results = {}
    tv = np.abs(nash - searched).sum(axis=-1) / 2.
    for name, mask in masks.items():
        results[name] = dict(rows=int(mask.sum()), max_tv=float(tv[mask].max()),
                             **score(chart, np.where(mask[:, :, None], searched, nash)))
    return dict(depth=depth, **results)


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    chart = GameChart('leduc', include_face=False)
    features = Features(chart)
    game = chart.game
    children, counts = chart.tree[:2]
    owners = np.asarray(game.owner)
    nodes = np.arange(game.N)
    manifest = json.loads((args.inputs / 'checkpoint-sha256.json').read_text())
    hashes, payload_hashes, states = {}, {}, {}
    for name in (*SAVED, *INTERMEDIATE):
        path = args.inputs / (name + '.pt.gz')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        payload_hashes[name] = hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
        states[name] = read_checkpoint(path)
        if name in SAVED:
            assert payload_hashes[name] == manifest[path.name]
        else:
            assert states[name]['step'] == int(name.split('-')[1])

    # Warm up both exact BRs and the solver before charging inference time.
    score(chart, chart.neutral_tree)
    oracle = behavior(game, solve(game), chart.neutral_tree)
    oracle_exact = game.term.copy()
    kernel_pass(oracle, children, counts, nodes, owners, oracle_exact)
    layout = {1: layouts(game, 1)}
    frontier = {1: layout_checks(chart, oracle, oracle_exact, layout[1], 1)}
    deploy(oracle, chart.neutral_tree, WARM_MASS, 1, children, counts, owners,
           game.ids, *layout[1], oracle_exact)
    print('one-ply validated', flush=True)
    layout[2] = layouts(game, 2)
    frontier[2] = layout_checks(chart, oracle, oracle_exact, layout[2], 2)
    print('two-ply validated', flush=True)

    result = dict(checkpoint_gzip_sha256=hashes, checkpoint_payload_sha256=payload_hashes, budgets=BUDGETS, warm_mass_chips=WARM_MASS,
                  tree_nodes=game.N, decision_nodes=len(game.ids),
                  frontier_counts={d: len(ids) for d, ids in frontier.items()},
                  controls=[], rows=[], nash_exact_warm_one_iteration_grafts=[])
    all_weights = {}
    archived = [(name, r) for name in states for r in ('current', 'average')]
    for name, readout in [*archived, ('nash', 'exact')]:
        state = states[name] if name != 'nash' else states['seed-42']
        p, hidden, policy_time = evaluate_policy(state, readout if name != 'nash' else 'average', features)
        if name == 'nash':
            p = oracle
            policy_time = 0.  # A tabular oracle. Feature costs are charged separately if used.
        base = score(chart, p)
        template = np.empty((game.N, 2, 3))
        template[0] = 1.
        reach_pass(p, children, counts, nodes, owners, template)
        verify_policy(chart, p, template, owners, children, counts, nodes)
        result['controls'].append(dict(checkpoint=name, readout=readout,
                                       step=state['step'] if name != 'nash' else 0,
                                       policy_seconds=policy_time, **base))
        print(name, readout, base['exploit_micro_bb'], flush=True)
        started = perf_counter()
        exact = game.term.copy()
        kernel_pass(p, children, counts, nodes, owners, exact)
        exact_seconds = perf_counter() - started
        plans = chart.realization(p[game.ids].reshape(chart.neutral.shape))
        np.testing.assert_allclose(exact[0].sum(), plans[0] @ (chart.matrix @ plans[1]), atol=2e-14)
        modes = {'exact': (exact, exact_seconds, 0, 0., 0.)}
        for width in (16, state['width']):
            pred, weights, rank, fit, elapsed = leaf_model(game, game.ids, hidden, exact, chart.deck, width)
            key = f'{name}_{readout}_{width}'
            modes[f'neural-{width}'] = (pred, elapsed, rank, fit, width)
            all_weights[key] = weights
        for depth in (1, 2):
            for mode, (values, leaf_seconds, rank, fit, width) in modes.items():
                roots = frontier[depth]
                errors = leaf_error(values, exact, template, roots, chart.deck)
                nash_feature_seconds = 0.
                if name == 'nash' and width:
                    x = torch.from_numpy(features.static[game.ids])
                    start = perf_counter()
                    torch.relu(x @ state['model']['W'] + state['model']['b'])
                    nash_feature_seconds = perf_counter() - start
                for init, warm in (('cold', 0.), ('warm', WARM_MASS)):
                    for budget in BUDGETS:
                        samples = []
                        for _ in range(args.repeats):
                            started = perf_counter()
                            policy, reach, passes, visits, contracts, fallbacks = deploy(
                                p, chart.neutral_tree, warm, budget, children, counts, owners,
                                game.ids, *layout[depth], values)
                            samples.append(perf_counter() - started)
                        elapsed = median(samples)
                        verify_policy(chart, policy, reach, owners, children, counts, nodes)
                        deployed_error = leaf_error(values, exact, reach, roots, chart.deck)
                        started = perf_counter()
                        s = score(chart, policy)
                        evaluation_seconds = perf_counter() - started
                        if name == 'nash' and mode == 'exact' and warm and budget == 1:
                            graft = nash_grafts(chart, p, policy, template, depth)
                            result['nash_exact_warm_one_iteration_grafts'].append(graft)
                        result['rows'].append(dict(
                            checkpoint=name, readout=readout, depth=depth, leaves=mode,
                            initialization=init, iterations=budget, **s,
                            delta_micro_bb=s['exploit_micro_bb'] - base['exploit_micro_bb'],
                            blueprint_seconds=policy_time,
                            leaf_seconds=leaf_seconds + nash_feature_seconds,
                            local_seconds=elapsed, inference_seconds=policy_time + leaf_seconds
                            + nash_feature_seconds + elapsed, evaluation_seconds=evaluation_seconds,
                            exact_setup_nodes=game.N if not width else 0,
                            neural_policy_histories=len(game.ids) if name != 'nash' else 0,
                            neural_feature_histories=len(game.ids) if name != 'nash' or width else 0,
                            neural_leaf_histories=len(game.ids) if width else 0,
                            local_seat_passes=passes, local_node_visits=visits, cfv_dots=contracts,
                            public_reach_nodes=game.N, all_zero_range_fallbacks=fallbacks,
                            leaf_design_rank=rank, leaf_fit_seconds=fit, leaf_fit_width=width,
                            leaf_errors_blueprint=errors, leaf_errors_deployed=deployed_error))
    for name, digest in hashes.items():
        assert hashlib.sha256((args.inputs / (name + '.pt.gz')).read_bytes()).hexdigest() == digest
    result.update(machine=platform.machine(), python_version=platform.python_version(), repeats=args.repeats, torch_threads=torch.get_num_threads(),
                  numpy_version=np.__version__, torch_version=torch.__version__)
    args.output.mkdir()
    with gzip.open(args.output / 'sweep.json.gz', 'wt') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
    np.savez_compressed(args.output / 'value-heads.npz', **all_weights)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', default=3, type=int)
    run(parser.parse_args())
