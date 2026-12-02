"""Replay the archived Leduc identifiability witnesses. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from diagnose_sog_belief import joint, rank_factors
from evaluate_sog_belief import make_agent
from generic_neural_tree import forward
from negamix_cpp import replay_policy_beliefs
from published_poker_tree import Leduc
from sog_nnue_training import LeducNNUEInputs

ARCHIVE = Path('results/sog-native-learned-belief')
HEADS = ARCHIVE/'heads'
STATES = {'E': 48, 'H': 10, 'L': 6}


def lineage(chart, observation):
    ancestors = [observation]
    while chart.parent[ancestors[-1]] >= 0:
        ancestors.append(int(chart.parent[ancestors[-1]]))
    return ancestors[::-1]


def path_likelihoods(chart, paths, policy, line):
    steps = []
    for p, q in zip(line[:-1], line[1:], strict=True):
        action = paths[q][len(paths[p])]
        steps.append((int(chart.public_seats[p]), policy[chart.nodes[p], action].tolist()))
    return steps


def posterior(chart, observation, factors):
    types = chart.types[chart.roots[observation]]
    return joint(chart, observation, np.asarray(factors).reshape(2, 3).T[types, [0, 1]])[0]


def tv(a, b):
    return float(.5*np.abs(a-b).sum())


def witness(chart, paths, archives, network, row):
    observation = row['observation']
    line = lineage(chart, observation)
    if len(line) < 2:
        raise ValueError('witness must have a public parent')
    parent = line[-2]
    history = posterior(chart, observation, network.belief_factors(observation))
    cases, jobs = [], []
    for (context, seed, budget, resolver), old in zip(row['pair'], row['posteriors'], strict=True):
        policy = archives[context][f'{seed}-{budget}-{resolver}']
        reach = forward(policy, chart.game.data)
        truth, mass = joint(chart, observation, reach[chart.roots[observation]])
        np.testing.assert_allclose(truth, old, rtol=0., atol=2e-15)
        steps = path_likelihoods(chart, paths, policy, line)
        roots = [rank_factors(chart, o, reach[chart.roots[o]]).ravel().tolist() for o in line[:-1]]
        jobs.extend(zip(roots, (steps[i:] for i in range(len(steps))), strict=True))
        seat, likelihood = steps[-1]
        parent_joint, _ = joint(chart, parent, reach[chart.roots[parent]])
        cases.append(dict(truth=truth, reach=mass, last_actor=seat, last_likelihood=likelihood,
                          public_action_probability=float(parent_joint.sum(axis=1-seat)@likelihood),
                          parent=posterior(chart, observation, roots[-1]),
                          likelihood=posterior(chart, observation, replay_policy_beliefs(
                              [([1.]*6, steps[-1:])], 'E')[0])))
    result = dict(observation=observation, pair=row['pair'], start_observations=line[:-1],
                  exact_pair_tv=tv(*(c['truth'] for c in cases)), history_pair_tv=0.,
                  history_errors=[tv(history, c['truth']) for c in cases],
                  parent_only_errors=[tv(c['parent'], c['truth']) for c in cases],
                  likelihood_only_errors=[tv(c['likelihood'], c['truth']) for c in cases],
                  last_likelihoods=[c['last_likelihood'] for c in cases],
                  public_action_probabilities=[c['public_action_probability'] for c in cases])
    for method in STATES:
        projected = [posterior(chart, observation, f) for f in replay_policy_beliefs(jobs, method)]
        n = len(line)-1
        errors = [[tv(f, cases[i]['truth']) for f in projected[n*i:n*(i+1)]] for i in (0, 1)]
        if method == 'E':
            assert max(map(max, errors)) < 2e-15, errors
        result[method] = dict(errors_by_start=errors, pair_tv=tv(projected[0], projected[n]))
    return result, jobs


def profile_errors(chart, paths, archives, networks):
    jobs, labels, truths, cases = [], [], [], []
    for context, archive in archives.items():
        for key in archive.files:
            seed, budget, resolver = map(int, key.split('-'))
            p = archive[key]
            reaches = forward(p, chart.game.data)
            for o, roots in enumerate(chart.roots):
                exact, mass = joint(chart, o, reaches[roots])
                if not mass:
                    continue
                line = lineage(chart, o)
                start = rank_factors(chart, line[0], reaches[chart.roots[line[0]]])
                jobs.append((start.ravel().tolist(), path_likelihoods(chart, paths, p, line)))
                labels.append((seed, o))
                truths.append(exact)
                cases.append(dict(context=context, training_seed=seed, simulations=budget,
                                  resolver_seed=resolver, observation=o, public_reach=mass))
    learned = {(seed, o): posterior(chart, o, net.belief_factors(o))
               for seed, net in networks.items() for o in range(len(chart.roots))}
    projected = {method: replay_policy_beliefs(jobs, method) for method in STATES}
    options = {method: [posterior(chart, o, f) for (_, o), f in zip(labels, batches, strict=True)]
               for method, batches in projected.items()}
    options['D'] = [learned[key] for key in labels]
    errors = {}
    for method, predicted in options.items():
        err = np.array([tv(a, b) for a, b in zip(truths, predicted, strict=True)])
        errors[method] = dict(profile_observation_cases=len(truths), mean_tv=float(err.mean()),
                              p95_tv=float(np.quantile(err, .95)), max_tv=float(err.max()))

    worst = max(range(len(truths)), key=lambda i: tv(truths[i], options['L'][i]))
    root, steps = jobs[worst]
    prefixes = [(root, steps[:i]) for i in range(len(steps)+1)]
    tail = dict(**cases[worst], exact_posterior=truths[worst].tolist(),
                coarse_posterior=options['L'][worst].tolist(), likelihoods=steps,
                exact_prefix_factors=replay_policy_beliefs(prefixes, 'E'),
                coarse_prefix_factors=replay_policy_beliefs(prefixes, 'L'))

    obs = np.array([o for _, o in labels], dtype=np.int64)
    sources = np.array([seed for seed, _ in labels])
    factors = {method: np.asarray(raw).reshape(-1, 2, 3) for method, raw in projected.items()}
    head_errors = {}
    for method in ('H', 'L', 'D'):
        values, policies = [], []
        for seed, net in networks.items():
            selected = sources == seed
            v, p = net.infer_batch(obs[selected], factors['E'][selected])
            q, r = net.infer_batch(obs[selected], factors['E' if method == 'D' else method][selected],
                                   learned=(method == 'D'))
            values.extend(np.abs(v-q).ravel())
            policies.extend(.5*np.abs(p-r).sum(axis=-1).ravel())
        head_errors[method] = dict(value_mae_bb=float(np.mean(values)),
                                   value_max_error_bb=float(np.max(values)),
                                   policy_mean_tv=float(np.mean(policies)),
                                   policy_max_tv=float(np.max(policies)))
    return errors, head_errors, tail


def run():
    torch.set_num_threads(1)
    chart = Leduc()
    inputs = LeducNNUEInputs(chart)
    paths = inputs.procedural.game.paths
    models = {seed: make_agent('D', seed, 512, chart, inputs, HEADS)[0].network for seed in (0, 42)}
    archives = {key: np.load(ARCHIVE/'screen'/f'policies-{key}.npz') for key in 'ABCD'}
    rows, jobs = [], []
    for group in json.loads((ARCHIVE/'diagnostics'/'identifiability.json').read_text()):
        for source in [group['pooled'], *group['by_training_seed']]:
            seed = source['pair'][0][1]
            row, work = witness(chart, paths, archives, models[seed], source)
            rows.append(row)
            jobs.extend(work)
    timings = {}
    batch = jobs*80
    for method, size in STATES.items():
        durations = []
        for _ in range(7):
            start = perf_counter()
            replay_policy_beliefs(batch, method)
            durations.append(perf_counter()-start)
        timings[method] = dict(state_bytes=size, ns_per_path=1e9*median(durations)/len(batch),
                               repeats=len(durations), paths_per_repeat=len(batch))
    errors, head_errors, tail = profile_errors(chart, paths, archives, models)
    return dict(witnesses=rows, belief_errors=errors, frozen_head_errors=head_errors, coarse_tail=tail,
                replay_timing_with_binding=timings)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    with opt.output.open('x') as out:
        json.dump(run(), out, indent=2)
        out.write('\n')
