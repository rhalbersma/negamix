"""Log-budget test-time root search scaling. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses, policy
from negamix_throughput import LocalGame
from pinned_root_controller import Controller, RootSearch
from pinned_root_oracle import PinnedOracle
from probe_pinned_root import result
from run_negamix_implicit import inputs, measure, write
from run_negamix_nested import metric


def run(name, folder, stream, max_power):
    explicit = load_game(name)
    oracle = PinnedOracle(explicit)
    neutral = policy(np.zeros((len(explicit.counts), explicit.data[-1])), explicit.counts)
    # Exercise exact full, shallow, and selective solver paths before timing.
    search = RootSearch(LocalGame(name), neutral, capacity=262144)
    warm = Controller(search)
    for mode in ('adaptive', 'uniform-two', 'uniform-full'):
        warm.step(4, mode)
    for key, p in inputs(explicit, name, folder):
        if key['stage']=='frozen-final' and (key['seed']!=0 or
                (key['kind']=='current' and name not in ('kuhn','leduc'))):
            continue
        if key['stage'].startswith('nash') and key['optimizer']!='cfr+':
            continue
        br = best_responses(p, explicit.data)
        base = result(oracle, p)
        write(stream, dict(**key, mode='direct', total_effort=0,
                           seconds=key['row_inference_seconds'], **base))
        for mode, cap in (('adaptive', 262144), ('adaptive-zero-cache', 0),
                          ('adaptive-stop', 262144), ('uniform-full', 262144),
                          ('uniform-two', 262144), ('uniform-one', 262144)):
            source, setup = measure(lambda: LocalGame(name))
            s, startup = measure(lambda: RootSearch(source, p, capacity=cap, trace_limit=0,
                                                    optimizer=key['optimizer']))
            construction_edges = source.generated_edges
            c, init = measure(lambda: Controller(s, stop=1e-6 if mode=='adaptive-stop' else 0.,
                                                scouts=mode.startswith('adaptive')))
            online = key['neural_seconds']+setup+startup+init
            startup_leaf = s.work.leaf_edges
            startup_map = s.work.map_edges
            previous = 0
            passes, prefix_nodes = 0, 0
            for total in (2**k for k in range(max_power+1)):
                increment = total-previous
                before = source.generated_edges
                method = ('adaptive' if mode.startswith('adaptive') else
                          'strategic-only' if mode=='uniform-one' else mode)
                data, interval = measure(lambda: c.step(increment, method))
                online += interval
                record = result(oracle, c.witness, br, s.ledger)
                assert record['loss_micro'] <= data['bound']*1e6+1e-4
                if key['stage'].startswith('nash'):
                    assert record['loss_micro'] < 1.
                raw_loss = None
                raw_exploit = None
                if data['action']=='full':
                    raw_loss = oracle.loss(c.full)[0]*1e6
                    raw_exploit = metric(best_responses(c.full, explicit.data))
                passes += data.get('prefix_passes', 0)
                prefix_nodes += data['prefix_histories']*data.get('prefix_passes', 0)
                write(stream, dict(**key, mode=mode, total_effort=total, seconds=online,
                                   spent_seconds=interval, setup_seconds=setup+startup+init,
                                   successor_edges=source.generated_edges-construction_edges,
                                   phase_successor_edges=source.generated_edges-before,
                                   construction_edges=construction_edges,
                                   full_raw_loss_micro=raw_loss, full_raw_exploit_micro=raw_exploit,
                                   leaf_edges=s.work.leaf_edges, map_edges=s.work.map_edges,
                                   initial_leaf_edges=startup_leaf, initial_map_edges=startup_map,
                                   passes_total=passes, prefix_nodes_total=prefix_nodes,
                                   cache_bytes=s.table.used,
                                   optimizer_bytes=sum(st.bytes for st in s.raw.values()),
                                   **record, **data))
                previous = total
                if data['action']=='stop':
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=(*GAMES_ORDER, 'all'), required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-power', type=int, default=10)
    args = parser.parse_args()
    if not 0 <= args.max_power <= 18:
        parser.error('max-power must be in [0, 18]')
    args.output.mkdir(parents=True, exist_ok=True)
    for name in GAMES_ORDER if args.game=='all' else (args.game,):
        with gzip.open(args.output/f'{name}.jsonl.gz', 'wt') as stream:
            run(name, args.inputs, stream, args.max_power)
        print(name, flush=True)


if __name__ == '__main__':
    main()

