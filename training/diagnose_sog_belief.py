"""Exact obs 50/53 best-response diagnostics. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_sog_belief import make_agent, RESOLVERS
from generic_neural_tree import best_responses, forward
from published_poker_tree import Leduc
from sog_belief_replay import SEEDS
from sog_nnue_training import LeducNNUEInputs

TARGETS = (50, 53)


def reply(chart, p, seat, observation=None, entry=None):
    """Sequence DP with the hero policy fixed, returning a per-type CFV."""
    tree = chart.game.data
    children, actors, info, chance, payoff, seq, _, parent, counts, seats, _ = tree
    hero = 1-seat
    if observation is None:
        roots, nodes = [0], range(len(actors))
        active = np.ones(len(counts), dtype=bool)
        reach = forward(p, tree)[:, hero]
    else:
        roots = chart.roots[observation]
        nodes = sorted(chart.descendants[observation])
        active = np.zeros(len(counts), dtype=bool)
        active[chart.local_rows[observation]] = True
        reach = np.zeros(len(actors))
        reach[roots] = entry
        for h in nodes:
            for a, child in enumerate(children[h]):
                if child < 0:
                    break
                reach[child] = reach[h]*p[info[h], a] if actors[h] == hero else reach[h]
    q = np.zeros_like(p)
    value = np.zeros(3)
    strategy = p.copy()
    for h in nodes:
        if actors[h] != -1:
            continue
        i, a = seq[seat, h]
        term = (1-2*seat)*chance[h]*reach[h]*payoff[h]
        if i >= 0 and active[i]:
            q[i, a] += term
        else:
            value[chart.types[h, seat]] += term
    for i in range(len(counts)-1, -1, -1):
        if not active[i] or seats[i] != seat:
            continue
        pick = int(np.argmax(q[i, :counts[i]]))
        strategy[i] = 0.
        strategy[i, pick] = 1.
        j, a = parent[i]
        if j >= 0 and active[j]:
            q[j, a] += q[i, pick]
        else:
            value[chart.game.groups[i, 1]] += q[i, pick]
    return value, strategy


def joint(chart, o, reach):
    roots = chart.roots[o]
    mass = chart.chance[roots]*reach[:, 0]*reach[:, 1]
    result = np.zeros((3, 3))
    np.add.at(result, tuple(chart.types[roots].T), mass)
    return (result/result.sum() if result.sum() else result), float(result.sum())


def rank_factors(chart, o, reach):
    ranks = chart.types[chart.roots[o]]
    result = np.zeros((2, 3))
    for seat in (0, 1):
        result[seat, ranks[:, seat]] = reach[:, seat]
        total = result[seat].sum()
        if total > 0.:
            result[seat] /= total
    return result


def compare_belief(chart, o, exact, predicted):
    types = chart.types[chart.roots[o]]
    truth, mass = joint(chart, o, exact)
    pred, _ = joint(chart, o, predicted.T[types, [0, 1]])
    raw = rank_factors(chart, o, exact)
    common = (raw > 0.) & (predicted > 0.)
    log_errors = np.full((2, 3), np.nan)
    log_errors[common] = np.log(predicted[common])-np.log(raw[common])
    return dict(posterior_tv=float(.5*np.abs(truth-pred).sum()) if mass > 0. else None,
                log_ratio_error=[[float(v) if np.isfinite(v) else None for v in x] for x in log_errors],
                exact_zero=(raw == 0.).tolist(), model_zero=(predicted == 0.).tolist(),
                exact_factors=raw.tolist(), model_factors=predicted.tolist(), joint_reach=mass)


def propagated_public(chart, policy, o, belief):
    """Replay the deployed parent-to-child likelihood with a learned parent factor."""
    parent = chart.parent[o]
    parents = chart.roots[parent]
    children, actors, info = chart.game.data[:3]
    reach = np.zeros((len(actors), 2))
    reach[parents] = belief.T[chart.types[parents], [0, 1]]
    for h in sorted(chart.descendants[parent]):
        for a, child in enumerate(children[h]):
            if child < 0:
                break
            reach[child] = reach[h]
            if actors[h] >= 0:
                reach[child, actors[h]] *= policy[info[h], a]
    return rank_factors(chart, o, reach[chart.roots[o]])


def margin(chart, p, o, hero, entry, cap):
    foe = 1-hero
    roots = chart.roots[o]
    cfv, _ = reply(chart, p, foe, o, entry[:, hero])
    mass = np.bincount(chart.types[roots, foe], weights=chart.chance[roots]*entry[:, hero], minlength=3)
    result = np.asarray(cap)-cfv
    return dict(cap=cap, br_cfv_bb=cfv.tolist(), counterfactual_mass=mass.tolist(),
                margin_bb=[float(x/m) if m > 0 else None for x, m in zip(result, mass, strict=True)])


def substitution(chart, p, exact, o, hero):
    seats = chart.game.seats
    rows = chart.local_rows[o]
    rows = rows[seats[rows] == hero]
    before = best_responses(p, chart.game.data)[1-hero]
    result = {}
    for kind, selected in (('subtree', rows), ('descendants_only', np.setdiff1d(rows, chart.nodes[o]))):
        graft = p.copy()
        graft[selected] = exact[selected]
        after = best_responses(graft, chart.game.data)[1-hero]
        result[kind+'_br_gain_mbb'] = float((before-after)*1000.)
        result[kind+'_full_gain_mbb'] = float((chart.score(p)-chart.score(graft))/2.)
    return result


def compare_case(chart, predictor, context, p, exact, observation, trace, reach, replies):
    o = observation
    roots = chart.roots[o]
    learned = np.asarray(predictor.belief_factors(o)).reshape(2, 3)
    root_exact = rank_factors(chart, o, reach[roots])
    inner = learned if context in 'CD' else root_exact
    if context == 'B':
        parent = np.asarray(predictor.belief_factors(int(chart.parent[o]))).reshape(2, 3)
        inner = propagated_public(chart, p, o, parent)
    row = dict(observation=o, deployed_posterior=joint(chart, o, reach[roots])[0].tolist(),
               root=compare_belief(chart, o, reach[roots], learned if context in 'BD' else root_exact),
               inner_control=compare_belief(chart, o, reach[roots], inner), seats=[])
    for hero in (0, 1):
        info = trace.get((hero, o))
        br = replies[1-hero][roots]
        seat = dict(hero=hero, br_reach=joint(chart, o, br)[1],
                    br_posterior=joint(chart, o, br)[0].tolist(),
                    br_learned_control=compare_belief(chart, o, br, learned),
                    **substitution(chart, p, exact, o, hero))
        if info is not None:
            entry, cap = info
            model = learned if context in 'BD' else rank_factors(chart, o, entry)
            seat['resolve_root'] = compare_belief(chart, o, entry, model)
            if cap is not None:
                seat['deterrence'] = margin(chart, p, o, hero, entry, cap)
        row['seats'].append(seat)
    return row


def identifiability(cases, observation):
    entries = []
    for case in cases:
        row = next(r for r in case['targets'] if r['observation'] == observation)
        if row['root']['joint_reach'] > 0.:
            key = [case['context'], case['training_seed'], case['simulations'], case['resolver_seed']]
            entries.append((key, np.asarray(row['deployed_posterior'])))
    if len(entries) < 2:
        return dict(observation=observation, reachable_profiles=len(entries))
    def distance(pair):
        return float(.5*np.abs(pair[0][1]-pair[1][1]).sum())
    a, b = max(itertools.combinations(entries, 2), key=distance)
    return dict(observation=observation, reachable_profiles=len(entries), pair=[a[0], b[0]],
                max_pair_tv=distance((a, b)), worst_case_public_only_tv_lower_bound=.5*distance((a, b)),
                posteriors=[a[1].tolist(), b[1].tolist()])


def identity_report(cases):
    return [dict(pooled=identifiability(cases, o),
                 by_training_seed=[
                     dict(training_seed=seed, **identifiability(
                         [r for r in cases if r['training_seed'] == seed], o))
                     for seed in SEEDS])
            for o in TARGETS]


def run(heads, screen, output):
    torch.set_num_threads(1)
    chart = Leduc()
    inputs = LeducNNUEInputs(chart)
    cases = []
    archives = {key: np.load(screen/f'policies-{key}.npz') for key in 'ABCD'}
    output.mkdir(parents=True, exist_ok=True)
    with (output/'observations.jsonl').open('x') as raw:
        for context, archive in archives.items():
            for seed in SEEDS:
                agent, order = make_agent(context, seed, 512, chart, inputs, heads)
                for budget, resolver in itertools.product((300, 1000), RESOLVERS):
                    key = f'{seed}-{budget}-{resolver}'
                    p, _, recorded = agent.evaluate(budget, resolver, record=True)
                    p = p[order]
                    np.testing.assert_array_equal(p.view(np.uint64), archive[key].view(np.uint64))
                    exact = archives['A'][key]
                    reaches = forward(p, chart.game.data)
                    ref_values = best_responses(p, chart.game.data)
                    replies = []
                    for seat in (0, 1):
                        val, br = reply(chart, p, seat)
                        np.testing.assert_allclose(val.sum(), ref_values[seat], rtol=0., atol=3e-13)
                        replies.append(forward(br, chart.game.data))
                    trace = {}
                    for hero, o, paths, entry, cap, _ in recorded:
                        if o in TARGETS:
                            np.testing.assert_array_equal(paths, [r.path for r in inputs.forests[o]])
                            trace[hero, o] = np.asarray(entry), cap
                    case = dict(context=context, training_seed=seed, simulations=budget, resolver_seed=resolver,
                                exact_mbb=chart.score(p)/2., targets=[
                                    compare_case(chart, agent.network, context, p, exact, o, trace, reaches, replies)
                                    for o in TARGETS])
                    print(json.dumps(case, allow_nan=False), file=raw, flush=True)
                    cases.append(case)
    with (output/'identifiability.json').open('x') as out:
        json.dump(identity_report(cases), out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--heads', type=Path, required=True)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.heads, args.screen, args.output)
