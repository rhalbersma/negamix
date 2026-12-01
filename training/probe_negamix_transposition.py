"""Measure locality controls for complete-pass cache thrashing. BSL-1.0."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses
from negamix_implicit import ImplicitGame
from negamix_transposition import BoundedSearch
from run_negamix_implicit import implicit_hand, inputs, measure, write
from run_negamix_nested import metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True)
    arg = parser.parse_args()
    explicit, graph = load_game('leduc'), ImplicitGame('leduc')
    only = [(key, p) for key, p in inputs(explicit, 'leduc', arg.inputs)
            if key['stage']=='frozen-final' and key['kind']=='average' and key['seed']==0]
    with gzip.open(arg.output, 'wt') as stream:
        for key, p in only:
            original = best_responses(p, explicit.data)
            # Charge warmed kernels consistently as in the paired sweep.
            BoundedSearch(graph, p, capacity=0, incremental=True).run(2, 4)
            workloads = [(capacity, workload, 8)
                         for capacity in (0, 16384, 65536, 262144)
                         for workload in ('hands', 'repeat-boundary')]
            workloads.extend((capacity, 'complete-pass', 3)
                             for capacity in (0, 262144, 1048576, 4194304))
            for capacity, workload, trials in workloads:
                s = BoundedSearch(graph, p, capacity=capacity, trace_limit=0,
                                  optimizer=key['optimizer'], incremental=True)
                rng = np.random.default_rng(42)
                for trial in range(trials):
                    edges = graph.generated_edges
                    start = s.table.stats.copy()
                    if workload == 'hands':
                        _, seconds = measure(lambda: implicit_hand(s, rng, 2, 4))
                    elif workload == 'repeat-boundary':
                        _, seconds = measure(lambda: s.run(2, 4, root=5, nested=False))
                    else:
                        _, seconds = measure(lambda: s.run(2, 4))
                    verified = best_responses(s.incumbent, explicit.data)
                    assert np.all(verified <= original + s.ledger + 2e-13)
                    write(stream, dict(capacity=capacity, workload=workload, trial=trial,
                                       optimizer=key['optimizer'], seconds=seconds,
                                       exploit_micro=metric(verified), retained=s.table.used,
                                       high_water=s.table.high_water,
                                       edges=graph.generated_edges-edges,
                                       **{k: v-start[k] for k, v in s.table.stats.items()}))


if __name__ == '__main__':
    main()

