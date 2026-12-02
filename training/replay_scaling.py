# SPDX-License-Identifier: BSL-1.0
"""S5a: exact historical replay of the complete-strategy continuation average, storage and time scaling.

Three ways to deploy the exact realization-weighted average of the continuations actually used, all bitwise equal:
* oracle      the materialized continuation average (S2), Theta(rows below the horizon) stored;
* log replay  (R1) every fresh nested solve (state, raw ranges, iterations) and every accumulation event (round, seat,
              state, the solve whose continuation was used, the seat's range) is logged; deployment re-runs the logged
              solves (a reused continuation points to its originating solve) and accumulates in the original order;
* re-run      (R2) nothing extra is stored; deployment re-runs the whole deterministic search from the start with the
              accumulator on (optionally for one queried boundary state only).

Stored bytes are measured from the native accounting: prefix optimizer state, the last continuation policy per
boundary state (needed by the search itself when it reuses continuations), the oracle, the replay log, and the checkpoint
(the evaluator state including the log).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from native_search import load

CONFIGS = [('kuhn', 'd1', (16, 64, 256, 1024)), ('kuhn13', 'd1', (16, 64, 256, 1024)), ('kuhn13', 'd2', (16, 64, 256, 1024)),
           ('leduc', 'd2', (16, 64, 256, 1024)), ('leduc', 'round', (16, 64, 256, 1024)), ('leduc', 'd4', (16, 64, 256, 1024)),
           ('ld6', 'd4', (4, 8, 16, 32))]


def run(ns, game, horizon, marks):
    iterations = 32 if game == 'ld6' else 256
    low, check = (4, 4) if game == 'ld6' else (16, 16)
    kw = dict(nested_iterations=iterations,
              adaptive=dict(rule=0, low=low, check=check, tolerance=1e-2, replay_log=True))
    search = ns.Search(game, 'materialized', horizon, 'nested', **kw)
    info = ns.game_info(game)
    rows_total = len(info['counts'])
    full = ns.Search(game, 'procedural', 'full', 'profile').memory()['strategic']
    out, done, search_seconds = [], 0, 0.
    for mark in marks:
        t0 = perf_counter()
        search.advance(mark - done)
        search_seconds += perf_counter() - t0
        done = mark
        oracle = search.stitch_accumulated()
        t0 = perf_counter()
        replayed = search.stitch_replay()
        replay_seconds = perf_counter() - t0
        r = search.replay_info()
        m = search.memory()
        st = search.state()
        sinfo = search.info()
        below = rows_total - sinfo['rows']
        policies = below * info['width'] * 8  # last continuation policy per boundary state (reuse)
        out.append(dict(game=game, horizon=horizon, rounds=mark, rows=rows_total, rows_below=below,
                        boundary_states=len(sinfo['boundary']), parity=oracle.tobytes() == replayed.tobytes(),
                        prefix_strategic=m['strategic'], continuation_policies=policies, oracle=r['oracle_bytes'],
                        replay_log=r['log_bytes'], solves=r['solves'], updates=r['updates'],
                        checkpoint_evaluator=int(st['evaluator'].nbytes), full_strategic=full,
                        replay_seconds=replay_seconds, replay_nested_histories=r['work']['nested_histories'],
                        search_seconds=search_seconds, search_work=search.work()['nested_histories'] + search.work()['histories'],
                        replay_scratch=r['scratch_bytes'], transient_solver_tables=m['evaluator_strategic'] - m['continuation_average']))
        x = out[-1]
        print(f"{game} {horizon} r{mark}: parity {x['parity']} log {x['replay_log']} oracle {x['oracle']} "
              f"policies {x['continuation_policies']} prefix {x['prefix_strategic']} checkpoint {x['checkpoint_evaluator']} "
              f"replay {replay_seconds:.3f}s search {search_seconds:.3f}s", flush=True)
    # query-time re-run (R2) for one boundary state, at the last mark
    q = ns.Search(game, 'materialized', horizon, 'nested', **dict(kw, adaptive=dict(kw['adaptive'], replay_log=False)))
    nb = len(q.info()['boundary'])
    q.set_accumulation([1 if k == 0 else 0 for k in range(nb)])
    t0 = perf_counter()
    q.advance(marks[-1])
    query_seconds = perf_counter() - t0
    out[-1]['query_rerun_seconds'] = query_seconds
    out[-1]['query_accumulator_bytes'] = q.replay_info()['accumulated_allocated_bytes']
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    rows = []
    for game, horizon, marks in CONFIGS:
        rows += run(ns, game, horizon, marks)
        Path(args.output).write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
