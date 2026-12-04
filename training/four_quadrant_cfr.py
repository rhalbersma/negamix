"""Exhaustive materialized CFR and procedural parity. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from cfr_optimizer import SCHEDULES, advance, apply_seat, state_from
from generic_leduc_games import load_game
from generic_neural_tree import best_responses, policy
from kuhn13_uniform import kuhn13
from ld6 import LD6Procedural, LiarDiceProcedural, LiarDiceRules, ld4, ld6
from negamix_implicit import ImplicitGame


GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc')
ALGORITHMS = ('cfr+', 'pdcfr+')
THRESHOLDS = (('100-mbb', 1e-1), ('10-mbb', 1e-2), ('1-mbb', 1e-3),
              ('100-ubb', 1e-4), ('10-ubb', 1e-5), ('1-ubb', 1e-6))
# LD6 is outside GAMES, whose six entries the neural harnesses label one by one.
EXACT_GAMES = GAMES + ('ld6', 'lp3', 'lp13', 'ld4')
NATIVE_THRESHOLDS = (('1e-2', 1e-2), ('1e-3', 1e-3), ('1e-4', 1e-4),
                     ('1e-5', 1e-5), ('1e-6', 1e-6))


class Kuhn13Procedural(ImplicitGame):
    """Use wider history IDs for the 156-outcome private deal."""
    path_radix = 256


class LP13Procedural(ImplicitGame):
    """Keep 169 root deals and up to 13 later chance outcomes in 64-bit path IDs."""
    wide_deal_root = True


def materialized(name):
    if name == 'ld4':
        return ld4()
    if name == 'ld6':
        return ld6()
    return kuhn13() if name == 'kuhn13' else load_game(name)


def procedural(name):
    if name == 'ld4':
        return LiarDiceProcedural(LiarDiceRules(4, fixed_deal=True))
    if name == 'ld6':
        return LD6Procedural()
    if name == 'kuhn13':
        return Kuhn13Procedural(name)
    if name == 'lp13':
        return LP13Procedural(name)
    return ImplicitGame(name)


def thresholds(name):
    return NATIVE_THRESHOLDS if name in ('ld4', 'ld6') else THRESHOLDS


def initial(counts, width):
    return state_from(policy(np.zeros((len(counts), width)), counts),
                      regret_mass=0.)


def exploit(strategy, tree):
    return max(0., float(best_responses(strategy, tree).sum()) / 2.)


def save(path, game, state, rounds, method):
    p, regret, average, innovation = state
    np.savez_compressed(path, iteration=rounds, method=method, current=p, regret=regret,
                        average=average, innovation=innovation, deployed=policy(average, game.counts),
                        groups=game.groups, counts=game.counts, seats=game.seats)


def tabular_run(name, method, max_iterations, output, max_seconds=None):
    started = perf_counter()
    game = materialized(name)
    tree = game.data
    state = initial(game.counts, tree[-1])
    schedule = SCHEDULES[method]
    arrays = {id(a): a for a in (*tree, game.groups, game.observations) if isinstance(a, np.ndarray)}
    if not all(a.flags.c_contiguous for a in arrays.values()):
        raise ValueError('materialized representation requires contiguous arrays')
    topology_bytes = sum(a.nbytes for a in arrays.values())
    strategic_bytes = sum(a.nbytes for a in state)
    setup = perf_counter() - started
    # Compile on zero updates so warmup cannot modify the initial state.
    warmup = perf_counter()
    advance(state, tree, schedule, 0, 0)
    initial_exploit = exploit(state[0], tree)
    warmup = perf_counter() - warmup
    # The initial evaluation is a complete reach pass and two terminal scans.
    begun = perf_counter()
    milestones = []
    remaining = list(thresholds(name))
    trace = [dict(iteration=0, average=initial_exploit)]
    curve = [initial_exploit]       # every round's deployed exploitability
    training_seconds = evaluation_seconds = 0.
    for iteration in range(1, max_iterations + 1):
        clock = perf_counter()
        advance(state, tree, schedule, iteration - 1, iteration)
        training_seconds += perf_counter() - clock
        clock = perf_counter()
        score = exploit(policy(state[2], game.counts), tree)
        evaluation_seconds += perf_counter() - clock
        curve.append(score)
        if (iteration & (iteration - 1)) == 0:
            trace.append(dict(iteration=iteration, average=score))
        while remaining and score < remaining[0][1]:
            label, level = remaining.pop(0)
            sample = dict(label=label, threshold=level, iteration=iteration, average=score,
                          seconds=perf_counter() - started, seconds_after_warmup=perf_counter() - begun,
                          training_history_passes=4 * iteration,
                          evaluation_history_passes=3 * (iteration + 1),
                          training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                          training_history_visits=4 * iteration * len(tree[1]),
                          evaluation_history_visits=3 * (iteration + 1) * len(tree[1]),
                          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            save(output / (label + '.npz'), game, state, iteration, method)
            milestones.append(sample)
        if not remaining:
            break
        if max_seconds is not None and perf_counter() - begun > max_seconds:
            break
    if trace[-1]['iteration'] != iteration:
        trace.append(dict(iteration=iteration, average=score))
    save(output / 'final.npz', game, state, iteration, method)
    np.savez_compressed(output / 'curve.npz', average=np.asarray(curve))
    result = dict(game=name, optimizer=method, max_iterations=max_iterations,
                  history_nodes=len(tree[1]), history_edges=int(np.count_nonzero(tree[0] >= 0)),
                  infosets=len(game.counts), topology_bytes=topology_bytes-game.observations.nbytes,
                  feature_bytes=game.observations.nbytes,
                  strategic_bytes=strategic_bytes, setup_seconds=setup, warmup_seconds=warmup,
                  milestones=milestones, unreached=[label for label, _ in remaining],
                  final_iteration=iteration, final_average=score, max_seconds=max_seconds,
                  training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  trace=trace)
    (output / 'run.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'{name} {method}: {iteration} rounds, final {score:.8g}', flush=True)


def procedural_round(game, state, schedule, iteration, observe=None):
    p = state[0]
    for seat in (0, 1):
        q = np.zeros_like(p)

        def visit(ctx, reach):
            actor = ctx.state.actor
            if actor == -1:
                return ctx.state.payoff / game.rules.units
            info = game.info(ctx) if actor >= 0 else -1
            edges = game.edges(ctx)
            contributions = [0.] * len(edges)
            # Reverse DFS matches the order of the array kernel's CFV adds.
            # Sum each node's action contributions in the original slot order.
            for action in range(len(edges) - 1, -1, -1):
                child = game.child(ctx, action, edges[action])
                if actor == -2:
                    probability = child.chance / ctx.chance
                    value = visit(child, reach)
                else:
                    probability = p[info, action]
                    mass = reach[actor] * probability
                    next_reach = (mass, reach[1]) if actor == 0 else (reach[0], mass)
                    value = visit(child, next_reach)
                    if actor == seat:
                        q[info, action] += (1 - 2*seat) * ctx.chance * reach[1-seat] * value
                contributions[action] = probability * value
            total = 0.
            for contribution in contributions:
                total += contribution
            return total

        root_value = visit(game.root, (1., 1.))
        # Perfect recall makes own reach a property of the own parent sequence.
        own = np.ones(len(game.counts))
        for i, (parent, action) in enumerate(game.parent_seq):
            if parent >= 0:
                own[i] = own[parent] * p[parent, action]
        weighted = p * own[:, None]
        apply_seat(*state, q, weighted, game.counts, game.seats, seat,
                   schedule.kind, schedule.alpha, schedule.beta, schedule.gamma,
                   schedule.damping, iteration, iteration)
        if observe is not None:
            observe(iteration, seat, root_value, q, weighted, state)

def parity(name, method, max_iterations):
    explicit = materialized(name)
    implicit = procedural(name)
    mapping = np.array([implicit.indices[tuple(row)] for row in explicit.groups])
    np.testing.assert_array_equal(explicit.counts, implicit.counts[mapping])
    np.testing.assert_array_equal(explicit.seats, implicit.seats[mapping])
    a = initial(explicit.counts, explicit.data[-1])
    b = initial(implicit.counts, implicit.width)
    left = SCHEDULES[method]
    checks = {1, 2, 17, 64, max_iterations}
    result = []
    time_q1 = time_q2 = 0.
    training_edges = evaluation_edges = 0
    for t in range(1, max_iterations + 1):
        start = perf_counter()
        advance(a, explicit.data, left, t - 1, t)
        time_q1 += perf_counter() - start
        start = perf_counter()
        before = implicit.generated_edges
        procedural_round(implicit, b, left, t)
        training_edges += implicit.generated_edges - before
        time_q2 += perf_counter() - start
        if t in checks:
            errors = [float(np.max(np.abs(x - y[mapping]))) for x, y in zip(a, b)]
            average_a = policy(a[2], explicit.counts)
            average_b = policy(b[2], implicit.counts)
            br_a = best_responses(average_a, explicit.data)
            before = implicit.generated_edges
            br_b = implicit.best_responses(average_b)
            evaluation_edges += implicit.generated_edges - before
            bitwise = [bool(np.array_equal(x.view(np.uint64), y[mapping].view(np.uint64)))
                       for x, y in zip(a, b)]
            result.append(dict(iteration=t, max_errors=dict(zip(
                ('current', 'regret', 'average', 'innovation'), errors)),
                bitwise=dict(zip(('current', 'regret', 'average', 'innovation'), bitwise)),
                seat_values_bitwise=bool(np.array_equal(br_a.view(np.uint64), br_b.view(np.uint64))),
                seat_values_q1=br_a.tolist(), seat_values_q2=br_b.tolist(),
                q1_seconds=time_q1, q2_seconds=time_q2,
                q2_training_edges=training_edges, q2_evaluation_edges=evaluation_edges,
                q1_training_passes=4*t, q2_training_passes=2*t))
    return dict(game=name, optimizer=method, max_iterations=max_iterations, checks=result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('tabular', 'parity'))
    parser.add_argument('--game', choices=EXACT_GAMES, default='leduc')
    parser.add_argument('--method', choices=ALGORITHMS, required=True)
    parser.add_argument('--iterations', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, help='tabular wall-clock cap after warmup')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('iterations must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == 'tabular':
        tabular_run(args.game, args.method, args.iterations, args.output, args.max_seconds)
    else:
        results = parity(args.game, args.method, args.iterations)
        (args.output / 'parity.json').write_text(json.dumps(results, indent=2) + '\n')
        print(args.game, args.method, results['checks'][-1], flush=True)


if __name__ == '__main__':
    main()
