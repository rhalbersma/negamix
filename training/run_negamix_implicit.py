"""Frozen-checkpoint search costs and independent exact safety checks. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
import tracemalloc
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses, policy
from negamix_implicit import ImplicitGame
from negamix_implicit_search import ImplicitSearch
from negamix_incremental_search import IncrementalSearch
from negamix_trajectory_probe import hand as explicit_hand
from run_generic_negamix import assumptions
from run_negamix_nested import frozen_states, lines, load, metric, summarize_slice


def write(stream, item):
    stream.write(json.dumps(item, allow_nan=False, separators=(',', ':')) + '\n')


def measure(function):
    start = perf_counter()
    result = function()
    return result, perf_counter() - start


def implicit_hand(search, rng, depth, budget):
    game = search.game
    ctx = game.root
    start = perf_counter()
    decisions = []
    while ctx.state.actor != -1:
        edges = game.edges(ctx)
        if ctx.state.actor == -2:
            prob = np.array([mass for mass, _ in edges])
        else:
            i = game.info(ctx)
            observation = int(game.groups[i, 0])
            result, elapsed = measure(lambda: search.run(depth, budget, root=observation,
                                                          nested=False))
            decisions.append(dict(observation=observation, seconds=elapsed))
            # The realized private rank selects the row only after resolving
            # the entire public forest.
            prob = result[i, :len(edges)]
        action = int(rng.choice(len(edges), p=prob / prob.sum()))
        ctx = game.child(ctx, action, edges[action])
    return dict(decisions=decisions, seconds=perf_counter() - start,
                payoff=ctx.state.payoff / game.rules.units)


def inputs(game, name, directory):
    for tag, blueprint in assumptions(game, name):
        for algo in ('cfr+', 'dcfr'):
            yield dict(game=name, optimizer=algo, seed=0, stage=tag, step=0, kind='average',
                       neural_seconds=0., row_inference_seconds=0.), blueprint
    for run in load(directory / f'{name}-raw.json.gz'):
        if not run['neural']:
            continue
        source = directory / f"{run['tag']}.npz"
        for stage, step, kind, blueprint, batch, one in frozen_states(game, run, source, False):
            yield dict(game=name, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                       step=step, kind=kind, neural_seconds=batch, row_inference_seconds=one), blueprint


def references(directory, game):
    result = {}
    if directory is not None:
        for record in lines(directory / f'{game}-policy.jsonl.gz'):
            key = tuple(record[k] for k in ('optimizer', 'seed', 'stage', 'kind'))
            measures = dict(micro=record['exploit_micro'], seconds=record['complete_seconds'])
            result.setdefault(key, {})[f"pr34-{record['method']}-{record['phase']}"] = measures
            result[key].update(record.get('reference', {}))
    return result


def compare(reference, graph, blueprint, key, mode, factory, topology, refs, stream, hands):
    session, setup = measure(factory)
    original = best_responses(blueprint, reference.data)
    current = original
    elapsed = setup + topology['seconds'] + key['neural_seconds']
    state_bytes = blueprint.nbytes
    for phase in (1, 2):
        before = None if graph is None else graph.generated_edges
        book = getattr(session, 'book_work', {}).copy()
        counts = getattr(getattr(session, 'table', None), 'stats', {}).copy()
        p, seconds = measure(lambda: session.run(2, 4))
        elapsed += seconds
        successors = None if before is None else graph.generated_edges - before
        independent, verify = measure(lambda: best_responses(p, reference.data))
        change = independent - current
        assert np.all(independent <= original + session.ledger + 2e-13)
        assert np.all(independent <= current + session.ledger + 2e-13)
        current = independent
        if key['stage'].startswith('nash'):
            assert metric(current) < 1.
        raw_bytes = sum(s.bytes for s in session.raw.values())
        delta = {k: v - counts.get(k, 0)
                 for k, v in getattr(getattr(session, 'table', None), 'stats', {}).items()}
        write(stream, dict(**key, mode=mode, phase=phase, load=topology, setup_seconds=setup,
                           update_seconds=seconds, complete_seconds=elapsed, verify_seconds=verify,
                           br=independent.tolist(), br_change=change.tolist(),
                           baseline_micro=metric(original), exploit_micro=metric(current),
                           generated_edges=successors, working_array_bytes=session.working_bytes,
                           incumbent_bytes=state_bytes, optimizer_array_bytes=raw_bytes,
                           cache_retained_bytes=getattr(getattr(session, 'table', None), 'used', 0),
                           cache=delta, references=refs, policy=p.tolist(),
                           blocks={k: v - book.get(k, 0) for k, v in
                                   getattr(session, 'book_work', {}).items()},
                           **summarize_slice(list(session.log))))
        session.log.clear()
    if key['stage'] != 'frozen-final' or key['kind'] != 'average':
        return
    session, setup = measure(factory)
    rng = np.random.default_rng(key['seed'])
    for k in range(2):
        before = None if graph is None else graph.generated_edges
        observation = (explicit_hand(session, rng) if graph is None else
                       implicit_hand(session, rng, 2, 4))
        successors = None if before is None else graph.generated_edges - before
        deployed = best_responses(session.incumbent, reference.data)
        assert np.all(deployed <= original + session.ledger + 2e-13)
        write(hands, dict(**key, mode=mode, hand=k, setup_seconds=setup,
                          adapter_seconds=topology['seconds'], load=topology,
                          exploit_micro=metric(deployed), generated_edges=successors,
                          working_array_bytes=session.working_bytes,
                          cache_retained_bytes=getattr(getattr(session, 'table', None), 'used', 0),
                          **observation))
        session.log.clear()


def memory(name, policy, constructor, graph_constructor, mode, output):
    # Trace separately so exact enumeration and Python allocation tracking
    # never affect the wall-clock results.
    tracemalloc.start()
    try:
        g = graph_constructor()
        session = constructor(g, policy)
        session.run(2, 4)
        persistent, peak = tracemalloc.get_traced_memory()
        del session
        tracemalloc.reset_peak()
        session = constructor(g, policy)
        rng = np.random.default_rng(42)
        if isinstance(g, ImplicitGame):
            implicit_hand(session, rng, 2, 4)
        else:
            explicit_hand(session, rng)
        online_persistent, online_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    write(output, dict(game=name, mode=mode, complete_traced_peak_bytes=peak,
                       complete_traced_retained_bytes=persistent,
                       hand_traced_peak_bytes=online_peak,
                       hand_traced_retained_bytes=online_persistent))


def topology(explicit, explicit_seconds, implicit, implicit_seconds):
    x = dict(seconds=explicit_seconds, histories=len(explicit.data[1]),
             static_topology_array_bytes=sum(a.nbytes for a in explicit.data[:7]),
             static_strategic_array_bytes=sum(a.nbytes for a in explicit.data[7:10]))
    y = dict(seconds=implicit_seconds, histories=0, static_topology_array_bytes=0,
             static_public_labels=len(implicit.paths), cold_generated_edges=implicit.generated_edges,
             static_strategic_array_bytes=sum(a.nbytes for a in (
                 implicit.parent_seq, implicit.counts, implicit.seats, implicit.groups,
                 implicit.occurrences)))
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, choices=GAMES_ORDER)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--cache', action='store_true')
    args = parser.parse_args()
    name = args.game
    ref, explicit_seconds = measure(lambda: load_game(name))
    graph, implicit_seconds = measure(lambda: ImplicitGame(name))
    x, y = topology(ref, explicit_seconds, graph, implicit_seconds)
    neutral = policy(np.zeros((len(ref.counts), ref.data[-1])), ref.counts)
    # JIT warmup is separate from application cold-start setup.
    IncrementalSearch(ref, neutral, incremental=False, directions=False).run(2, 2)
    ImplicitSearch(graph, neutral, incremental=True).run(2, 2)
    args.output.mkdir(parents=True, exist_ok=True)
    tag = 'cache' if args.cache else 'implicit'
    opts = [('explicit', False, False), ('implicit', False, False),
            ('implicit-blocks', False, True), ('implicit-directions', True, False),
            ('implicit-combined', True, True)]
    if args.cache:
        from negamix_transposition import BoundedSearch
        opts = [(f'{policy}-{limit}', policy, limit) for limit in (0, 16384, 65536, 262144)
                for policy in (('lru',) if limit == 0 else ('lru', 'fifo'))]
    archived = references(args.references, name)
    with gzip.open(args.output / f'{name}-{tag}-policy.jsonl.gz', 'wt') as stream, \
         gzip.open(args.output / f'{name}-{tag}-hands.jsonl.gz', 'wt') as hands, \
         (args.output / f'{name}-{tag}-memory.jsonl').open('w') as mem:
        for key, blueprint in inputs(ref, name, args.inputs):
            if args.cache and (key['kind'] != 'average' or key['seed'] not in (0, 42)):
                continue
            if key['stage'] == 'frozen-final':
                gkey = tuple(key[k] for k in ('optimizer', 'seed', 'stage', 'kind'))
                reports = archived.get(gkey, {})
            else:
                reports = {}
            rng = np.random.default_rng(int(key['seed']) + int(key['step']))
            for slot in rng.permutation(len(opts)):
                mode, first, second = opts[slot]
                params = dict(optimizer=key['optimizer'], scouting=False)
                if args.cache:
                    def create(g, p):
                        return BoundedSearch(g, p, policy=first, capacity=second,
                                             incremental=True, trace_limit=1024, **params)
                elif mode == 'explicit':
                    def create(g, p):
                        return IncrementalSearch(g, p, directions=False, incremental=False,
                                                 **params)
                else:
                    def create(g, p):
                        return ImplicitSearch(g, p, directions=first, incremental=second, **params)
                if not args.cache and first and (
                        key['seed'] != 0 or key['kind'] != 'average'):
                    continue
                g = graph if mode != 'explicit' else ref
                compare(ref, graph if mode != 'explicit' else None, blueprint, key, mode,
                        lambda: create(g, blueprint), y if mode != 'explicit' else x,
                        reports, stream, hands)
            if args.cache and key['stage'] == 'frozen-final' and key['seed'] == 0 \
                    and key['optimizer'] == 'cfr+':
                for capacity in (0, 65536, 262144):
                    memory(name, blueprint, lambda g, p: BoundedSearch(
                        g, p, policy='lru', capacity=capacity, incremental=True),
                        lambda: ImplicitGame(name), f'lru-{capacity}', mem)
            elif not args.cache and key['stage'] == 'frozen-final' and key['kind'] == 'average' \
                    and key['seed'] == 0 and key['optimizer'] == 'cfr+':
                memory(name, blueprint, lambda g, p: IncrementalSearch(
                    g, p, incremental=False, directions=False), lambda: load_game(name),
                    'explicit', mem)
                for incremental in (False, True):
                    memory(name, blueprint, lambda g, p: ImplicitSearch(
                        g, p, incremental=incremental), lambda: ImplicitGame(name),
                        'implicit-blocks' if incremental else 'implicit', mem)
            print(name, key['optimizer'], key['stage'], key['seed'], key['kind'], flush=True)


if __name__ == '__main__':
    main()

