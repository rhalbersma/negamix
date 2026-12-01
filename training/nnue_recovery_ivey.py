"""Frozen-blueprint learned best-response benchmark. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import policy_targets, rollout
from belief_bootstrap_train import inference_seconds, load, model, parameter_count, save
from generic_neural_tree import best_responses, evaluate, forward
from nnue_recovery_hybrids import belief_loss


@njit
def response_policy(p, tree, seat):
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    weighted = np.zeros((len(counts), width))
    reply = p.copy()
    for h in range(len(owners)):
        if owners[h] == -1:
            i, a = seq[seat, h]
            if i >= 0:
                weighted[i, a] += (1 - 2*seat) * chance[h] * reach[h, 1-seat] * payoff[h]
    for i in range(len(counts) - 1, -1, -1):
        if seats[i] != seat:
            continue
        action = np.argmax(weighted[i, :counts[i]])
        reply[i] = 0.
        reply[i, action] = 1.
        j, a = parent[i]
        if j >= 0:
            weighted[j, a] += weighted[i, action]
    return reply


@torch.no_grad()
def deployed(game, net, blueprint, seat, average=False):
    reach = np.ones((len(game.seat), 2, game.channels))
    dense = game.dense(blueprint)
    bags = net.accumulators(game.features).reshape(-1, 512)
    for group, public, transition in zip(game.levels, game.layer_features, game.layer_transitions):
        valid, previous, action, actor = transition
        reach[valid] = reach[previous]
        reach[valid, actor] *= dense[previous, :, action]
        ranges = torch.as_tensor(game.feature_ranges(reach[group]))
        out = net(public, ranges, bags=bags[group])
        p = net.probabilities(out.average if average else out.policy, public.legal).numpy()
        controlled = game.seat[group] == seat
        dense[group[controlled]] = p[controlled]
    return game.rows(dense)


def value(game, p, seat):
    _, v = evaluate(p, forward(p, tree=game.tree), game.tree, 0)
    return (1 - 2 * seat) * v


def train(game, blueprint, seat, seed, budget, path):
    clock = perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = dict(variant='D', width=64, seed=seed, seat=seat, method='ivey-best-response')
    net = model(game, cfg, False)
    response = response_policy(blueprint, game.tree, seat)
    exact = float(best_responses(blueprint, game.tree)[seat])
    if abs(exact - value(game, response, seat)) > 1e-12:
        raise RuntimeError('best-response policy does not attain the independent exact value')
    context = torch.as_tensor(game.feature_ranges(game.inputs(response)))
    target = game.targets(response)
    desired = torch.as_tensor(policy_targets(game, response))
    mask = torch.as_tensor(game.legal[:, None] & (game.seat[:, None, None] == seat))
    mask = mask & torch.as_tensor(game.chance.sum(axis=2 if seat == 0 else 1)[:, :, None] > 0)

    def loss():
        out = net(game.features, context)
        p = (out.policy - desired)[mask].square().mean()
        return p + .02 * belief_loss(out, game, target)

    optimizer = torch.optim.AdamW(net.parameters(), lr=.004)
    for _ in range(budget):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()
    quasi = torch.optim.LBFGS(net.parameters(), max_iter=budget // 2, history_size=12,
                              line_search_fn='strong_wolfe')
    calls = 0

    def closure():
        nonlocal calls
        quasi.zero_grad(set_to_none=True)
        objective = loss()
        objective.backward()
        calls += 1
        return objective

    quasi.step(closure)
    p = deployed(game, net, blueprint, seat)
    achieved = value(game, p, seat)
    original = value(game, blueprint, seat)
    stats = dict(iteration=budget, steps=budget, lbfgs_evaluations=calls, elapsed=perf_counter() - clock,
                 blueprint_seat_value=original, exact_response=exact, learned_response=achieved,
                 exact_gain=exact - original, learned_gain=achieved - original,
                 approximation_gap=max(0., exact - achieved), parameters=parameter_count(net),
                 inference_seconds=inference_seconds(game, net))
    # Retain the final optimizer's state for this supervised Ivey experiment.
    save(path, net, quasi, cfg, stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blueprint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--steps', type=int, default=768)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    game = Benchmark('leduc')
    snapshot = load(args.blueprint)
    net = model(game, snapshot['cfg'], True)
    net.load_state_dict(snapshot['net'])
    blueprint = rollout(game, net, True)[0]
    precision = game.exploit(blueprint)
    if precision >= 1e-3:
        raise ValueError('the frozen blueprint has not passed the 1 mBB/hand benchmark')
    for seat in (0, 1):
        name = f'ivey-{snapshot["cfg"]["seed"]}-{seat}-{args.seed}'
        stats = train(game, blueprint, seat, args.seed, args.steps, args.output/f'{name}.pt.gz')
        evidence = dict(blueprint=args.blueprint.name, blueprint_exploit=precision, seat=seat, **stats)
        (args.output/f'{name}.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
        print(json.dumps(evidence), flush=True)


if __name__ == '__main__':
    main()
