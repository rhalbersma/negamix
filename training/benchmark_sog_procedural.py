"""Reproduce the exact procedural traversal differential. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from test_sog_procedural import agents, root_audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    a, b, mapping, paths = agents()
    root_audit(a, b, mapping, paths, 0, 0, 0, 1)
    with opt.output.open('x') as out:
        for depth in (0, 1):
            for hero in (0, 1):
                for seed in (0, 42):
                    for budget in (16, 33, 100):
                        result = root_audit(a, b, mapping, paths, depth, seed, hero, budget)
                        print(json.dumps(result), file=out, flush=True)
        for budget in (0, 5, 17, 33):
            for seed in (0, 42):
                t = perf_counter()
                left, work = a.evaluate(budget, seed)
                mat_seconds = perf_counter()-t
                t = perf_counter()
                right, other = b.evaluate(budget, seed)
                proc_seconds = perf_counter()-t
                np.testing.assert_array_equal(left, right[mapping])
                assert work.resolves == other.resolves
                assert work.visits == other.history_visits
                assert work.queries == other.boundary_queries
                assert work.expansion == other.expansion_visits
                print(json.dumps(dict(deployment=True, seed=seed, simulations=budget,
                                      exploitability=a.chart.score(left), exact_policy=True,
                                      history_visits=work.visits, expansion_visits=work.expansion,
                                      boundary_queries=work.queries, materialized_seconds=mat_seconds,
                                      procedural_seconds=proc_seconds,
                                      materialized_layout_bytes=a.chart.structure_bytes,
                                      procedural_static_history_bytes=b.chart.static_history_bytes)),
                      file=out, flush=True)


if __name__ == '__main__':
    main()
