"""Scaling measurements for the rule-generated and explicit backends. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
import tracemalloc
from time import perf_counter

import numpy as np

from generic_neural_cfr import advance, initial
from generic_neural_tree import best_responses, evaluate, forward, policy
from negamix_incremental_search import IncrementalSearch
from negamix_scaling_games import CASES, Targets, explicit_reference
from negamix_throughput import LocalGame, LocalSearch
from negamix_trajectory_probe import hand as explicit_hand
from run_negamix_implicit import implicit_hand, measure, write
from run_negamix_nested import summarize_slice, metric


GUARD = 2e-13


def training(game, state, start, end):
    dummy = np.empty((0, 0))
    return advance(*state, game.data, game.groups, dummy, dummy, False,
                   start, end, False, 1.5, .5, 1, 42, 0, 0., GUARD)[:2]


def matched(game, state, start, seconds):
    clock = perf_counter()
    last, step = state, start
    while perf_counter() - clock < seconds and step < start + 50000:
        now = training(game, last, step, step + 1)
        if perf_counter() - clock > seconds:
            break
        last, step = now, step + 1
    elapsed = perf_counter() - clock
    result = best_responses(policy(last[1], game.counts), game.data)
    return dict(train_micro=metric(result), train_iterations=step-start,
                train_evaluated_seat_traversals=2*(step-start), train_wall=elapsed,
                train_censored=step >= start + 50000)


def run_case(name, make_rules, output):
    ref, explicit_setup = measure(lambda: explicit_reference(make_rules()))
    x, implicit_setup = measure(lambda: LocalGame(make_rules()))
    np.testing.assert_array_equal(x.groups, ref.groups)
    np.testing.assert_array_equal(x.parent_seq, ref.data[7])
    infos, width = len(ref.counts), ref.data[-1]
    description = dict(game=name, histories=len(ref.data[1]), infos=infos, width=width,
                       public=len(x.paths))
    starter = initial(ref, False, None, None, 42, True)
    training(ref, starter, 0, 1)  # JIT warmup is separate from application work.
    state, blueprint_setup = measure(lambda: training(ref, starter, 0, 64))
    p = policy(state[1], ref.counts)
    original = best_responses(p, ref.data)
    backup = np.zeros_like(p)
    before = x.generated_edges
    value, implicit_backup_time = measure(lambda: x.value(x.root, p, backup))
    expqs, exp_backup_time = measure(
        lambda: [evaluate(p, forward(p, ref.data), ref.data, s) for s in (0, 1)])
    for seat in (0, 1):
        mask = ref.seats == seat
        np.testing.assert_allclose(backup[mask], expqs[seat][0][mask], atol=2e-14, rtol=0.)
        np.testing.assert_allclose(value, expqs[seat][1], atol=2e-14, rtol=0.)
    np.testing.assert_allclose(x.best_responses(p), original, atol=2e-14, rtol=0.)
    write(output, dict(**description, section='cfv', implicit_seconds=implicit_backup_time,
                       explicit_seconds=exp_backup_time, implicit_edges=x.generated_edges-before
                       -(len(ref.data[1])-1), two_seat=True,
                       explicit_topology_bytes=sum(a.nbytes for a in ref.data[:7]),
                       implicit_topology_bytes=0, blueprint_seconds=blueprint_setup,
                       strategic_array_bytes=sum(a.nbytes for a in (
                           x.groups, x.parent_seq, x.counts, x.seats, x.occurrences, x._ranks))))
    modes = ['explicit', 'implicit']
    if isinstance(x.rules, Targets):
        modes.extend(('board-history-key', 'board-physical-key'))
    comparisons = {}
    for mode in modes:
        graph, adapter_seconds = x, implicit_setup
        if mode.startswith('board-'):
            game = x.rules
            graph, adapter_seconds = measure(lambda: LocalGame(Targets(
                game.squares, game.depth, game.types, memoize=True,
                merge=mode == 'board-physical-key')))
            graph.rules.templates.cache_clear()
        if mode == 'explicit':
            adapter_seconds = explicit_setup
            def setup():
                return IncrementalSearch(ref, p, incremental=False, directions=False)
        else:
            def setup():
                return LocalSearch(graph, p, incremental=False, capacity=262144,
                                   trace_limit=max(2048, 4*len(graph.paths)))
        warmup = setup()
        warmup.run(2, 4)
        warmup.run(2, 4, nested=False)
        del warmup
        for label, kwargs in (('root-two', dict(nested=False)),
                              ('complete-two', dict(nested=True))):
            if mode.startswith('board-'):
                graph.rules.templates.cache_clear()
            s, sess_time = measure(setup)
            for phase in (1, 2):
                start = getattr(s.game, 'generated_edges', 0)
                c = getattr(getattr(s, 'table', None), 'stats', {}).copy()
                cache = graph.rules.templates.cache_info() if mode.startswith('board-') else None
                got, elapsed = measure(lambda: s.run(2, 4, **kwargs))
                measured = best_responses(got, ref.data)
                assert np.all(measured <= original + s.ledger + GUARD)
                compare = (label, phase)
                if mode == 'explicit':
                    comparisons[compare] = got
                np.testing.assert_allclose(got, comparisons[compare], atol=2e-12, rtol=0.)
                now = graph.rules.templates.cache_info() if cache is not None else None
                summary = summarize_slice(list(s.log))
                write(output, dict(**description, section='search', mode=mode,
                                   workload=label, phase=phase, seconds=elapsed,
                                   adapter_seconds=adapter_seconds, session_seconds=sess_time,
                                   baseline_micro=metric(original), exploit_micro=metric(measured),
                                   edges=getattr(s.game, 'generated_edges', 0)-start,
                                   working_bytes=s.working_bytes,
                                   incumbent_bytes=p.nbytes,
                                   optimizer_bytes=sum(st.bytes for st in s.raw.values()),
                                   disposable_bytes=getattr(getattr(s, 'table', None), 'used', 0),
                                   table={k: v-c[k] for k, v in
                                          getattr(getattr(s, 'table', None), 'stats', {}).items()},
                                   physical_hits=0 if now is None else now.hits-cache.hits,
                                   physical_misses=0 if now is None else now.misses-cache.misses,
                                   physical_entries=0 if now is None else now.currsize,
                                   **summary))
                s.log.clear()
        if mode.startswith('board-'):
            graph.rules.templates.cache_clear()
        s, sess_time = measure(setup)
        rng = np.random.default_rng(42)
        for i in range(2):
            start = getattr(s.game, 'generated_edges', 0)
            if mode == 'explicit':
                hand = explicit_hand(s, rng)
            else:
                hand = implicit_hand(s, rng, 2, 4)
            generated = getattr(s.game, 'generated_edges', 0)-start
            score = best_responses(s.incumbent, ref.data)
            assert np.all(score <= original+s.ledger+GUARD)
            budget = hand['seconds'] + (adapter_seconds+sess_time if i == 0 else 0.)
            # Search carries its incumbent across hands; the training replay
            # receives the same cumulative time allowance, from the frozen
            # tabular state on both sides.
            total = budget if i == 0 else total + budget
            matching = matched(ref, state, 64, total)
            write(output, dict(**description, section='hand', mode=mode, trial=i,
                               baseline_micro=metric(original), exploit_micro=metric(score),
                               budget_seconds=total, edges=generated, **matching, **hand))
            s.log.clear()
        if mode in ('explicit', 'implicit') and name in ('leduc-r3-cap2', 'leduc-r5-cap2',
                'dice-f4-b8', 'board-s5-d4-h3', 'board-s5-d4-perfect'):
            tracemalloc.start()
            try:
                local_game = (explicit_reference(make_rules()) if mode=='explicit' else
                              LocalGame(make_rules()))
                measured = (IncrementalSearch(local_game, p, incremental=False, directions=False)
                            if mode=='explicit' else LocalSearch(local_game, p, capacity=262144,
                            trace_limit=1024))
                measured.run(2, 4, nested=False)
                retained, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            write(output, dict(**description, section='memory', mode=mode,
                               traced_peak=peak, traced_retained=retained))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, choices=(*CASES, 'all'))
    parser.add_argument('--output', type=Path, required=True)
    arg = parser.parse_args()
    cases = CASES if arg.game == 'all' else {arg.game: CASES[arg.game]}
    if arg.game == 'all':
        arg.output.mkdir(parents=True, exist_ok=True)
    for name, factory in cases.items():
        path = arg.output / (name + '.jsonl.gz') if arg.game == 'all' else arg.output
        with gzip.open(path, 'wt') as stream:
            run_case(name, factory, stream)
        print(name, flush=True)


if __name__ == '__main__':
    main()

