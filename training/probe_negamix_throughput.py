"""Profile matched explicit and implicit workloads. BSL-1.0."""

import argparse
from collections import defaultdict
import cProfile
import gzip
from pathlib import Path
import pstats

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy
from negamix_incremental_search import IncrementalSearch
from negamix_implicit import ImplicitGame
from negamix_throughput import LocalGame, LocalSearch
from negamix_transposition import BoundedSearch
from negamix_trajectory_probe import hand as explicit_hand
from run_negamix_implicit import implicit_hand, inputs, measure, write
from run_negamix_nested import summarize_slice, metric


def profile(call):
    clock = cProfile.Profile()
    clock.runcall(call)
    summary = defaultdict(float)
    names = defaultdict(int)
    for (fname, _, name), (primitive, count, own, cumulative, _) in pstats.Stats(clock).stats.items():
        fname = Path(fname).name
        if fname == 'negamix_rules.py' and name == 'edges':
            category = 'rules_successors'
        elif name in ('child', 'decode', 'children') and fname == 'negamix_implicit.py':
            category = 'transition_and_identifiers'
        elif name in ('forest', 'replay', 'successors', 'feed', 'forest_lookup', 'accept_child'):
            category = 'compatible_contexts'
        elif name in ('info', 'info_key', '_inside', 'ancestor_reach', 'entry_sequences'):
            category = 'strategic_indexing'
        elif name in ('layout', 'walk', 'prefix', 'generator_input'):
            category = 'prefix_reconstruction'
        elif name in ('digest', 'update') and ('boundary' in fname or 'hash' in fname):
            category = 'hashing'
        elif name in ('zeros', 'empty', 'full', 'array', 'asarray', 'copy', '__init__', 'size',
                       'retained_bytes') and ('num' in fname or fname in ('~', '<string>',
                                                                         'negamix_transposition.py')):
            category = 'allocation_and_accounting'
        elif name in ('contribution', 'model', 'make_local_map', 'build_model', 'assemble',
                      'terminal_rows', 'terminals', 'frontier', 'combine'):
            category = 'response_map'
        elif name in ('optimize', 'strategic_step', 'policy', 'generator'):
            category = 'optimizer_wrapper'
        elif name in ('inherit', 'ray', 'validate', 'response', 'replace', 'witness', 'message'):
            category = 'certificate_wrapper'
        elif name in ('value', 'leaf_values', 'recurse'):
            category = 'continuation_backup'
        else:
            category = 'other'
        summary[category] += own
        names[f'{fname}:{name}'] += count
    return dict(cpu_tottime=dict(summary), calls=dict(names))


def suite(name, explicit, root, stream):
    base = load_game(name)
    neutral = policy(np.zeros((len(base.counts), base.data[-1])), base.counts)
    methods = ('explicit', 'pr36-stream', 'local-stream', 'pr36-blocks', 'local-blocks')
    if name == 'leduc':
        methods += ('restricted', 'projected-first', 'projected-material')
    if explicit:
        cases = [(key, p) for key, p in inputs(base, name, root)
                 if key['kind'] == 'average' and key['seed'] in (0, 42)]
    else:
        cases = [(dict(game=name, seed=42, stage='synthetic', optimizer='cfr+', kind='average'),
                  policy(np.random.default_rng(42).random(neutral.shape), base.counts))]

    def build(mode, p, algo, observe=False):
        if mode == 'explicit':
            return IncrementalSearch(base, p, directions=False, incremental=False, optimizer=algo)
        local = mode.startswith('local') or mode in ('restricted', 'projected-first',
                                                       'projected-material')
        graph = (LocalGame if local else ImplicitGame)(name)
        block = 'blocks' in mode
        direction = mode in ('restricted', 'projected-first', 'projected-material')
        options = dict(incremental=block, directions=direction, optimizer=algo,
                       capacity=262144 if block else 0, trace_limit=1024)
        if local:
            return LocalSearch(graph, p, observe=observe,
                               projected_first={'projected-first': 0.,
                                                'projected-material': 1e-8}.get(mode), **options)
        return BoundedSearch(graph, p, **options)

    for mode in methods:
        build(mode, neutral, 'cfr+').run(2, 4)
    for key, p in cases:
        safety = best_responses(p, base.data)
        order = np.random.default_rng(key['seed']).permutation(len(methods))
        for index in order:
            mode = methods[index]
            run, startup = measure(lambda: build(mode, p, key['optimizer']))
            nested = mode not in ('restricted', 'projected-first', 'projected-material') or \
                key['stage']=='frozen-final'
            for phase in (1, 2):
                run.log.clear()
                before = getattr(run.game, 'generated_edges', 0)
                changes, elapsed = measure(lambda: run.run(2, 4, nested=nested))
                raw = best_responses(changes, base.data)
                assert np.all(raw <= safety + run.ledger + 2e-13)
                logs = list(run.log)
                m = summarize_slice(logs)
                extra = {k: sum(r.get(k, 0) for r in logs) for k in (
                    'projected_trial', 'projected_accept', 'projected_seconds',
                    'projected_responses', 'direction_lp_calls', 'direction_seconds')}
                write(stream, dict(mode=mode, **key, section='policy', phase=phase,
                                   seconds=elapsed, cold_setup=startup, exploit_micro=metric(raw),
                                   edges=getattr(run.game, 'generated_edges', 0)-before,
                                   policy=changes.tolist(), **m, **extra))
            if key['stage'] != 'frozen-final' or key['seed'] != 0:
                continue
            run = build(mode, p, key['optimizer'])
            rng = np.random.default_rng(42)
            for trial in range(3):
                hand = explicit_hand(run, rng) if mode=='explicit' else implicit_hand(run, rng, 2, 4)
                write(stream, dict(mode=mode, **key, section='hand', trial=trial,
                                   exploit_micro=metric(best_responses(run.incumbent, base.data)),
                                   **hand))
    selected = next(((k, p) for k, p in cases if k['stage']=='frozen-final'), cases[0])
    _, p = selected
    for mode in methods[:5]:
        run = build(mode, p, 'cfr+')
        result = profile(lambda: run.run(2, 4))
        write(stream, dict(game=name, mode=mode, section='profile', **result))

    for capacity in (0, 16384, 262144, 8388608):
        for workload in ('scan', 'repeat-boundary'):
            game = LocalGame(name)
            node = min(5, len(game.paths)-1)
            run = LocalSearch(game, p, incremental=True, capacity=capacity, observe=True,
                              trace_limit=0)
            for i, depth in enumerate((2, 2, 1, 2)):
                begin = dict(run.table.categories)
                stats = run.table.stats.copy()
                blocks = run.book_work.copy()
                time_before = game.generated_edges
                run.run(depth, 4, root=-1 if workload=='scan' else node,
                        nested=workload=='scan')
                cats = {':'.join(k): v-begin.get(k, 0) for k, v in run.table.categories.items()}
                generic = {k: v-stats[k] for k, v in run.table.stats.items()}
                write(stream, dict(game=name, section='locality', mode='local-blocks',
                                   capacity=capacity, workload=workload, phase=i, depth=depth,
                                   reasons=cats, edges=game.generated_edges-time_before,
                                   working_bytes=run.working_bytes, **generic,
                                   blocks={k: v-blocks[k] for k, v in run.book_work.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES_ORDER, required=True)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.output, 'wt') as stream:
        suite(args.game, args.inputs is not None, args.inputs, stream)


if __name__ == '__main__':
    main()

