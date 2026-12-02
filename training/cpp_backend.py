# SPDX-License-Identifier: BSL-1.0
"""Drop-in Python adapters for the compiled C++ strategic backend (`cpp/`, module `negamix_cpp`).

* `CppBackend` replaces `closed_loop_graph.MaterializedBackend` / `ProceduralBackend` in
  `closed_loop_cfr.ClosedLoop` (topologies 'cpp-procedural' and 'cpp-materialized'). The strategic
  state is the same four float64 arrays in the Python row order, updated in place, so checkpoints
  move between Python and C++ unchanged.
* `CppBenchmark` replaces `belief_bootstrap_game.Benchmark` / `procedural_benchmark.ProceduralBenchmark` /
  `ld6_benchmark.LD6Benchmark` for the three-headed loop: public tables, reach, posteriors and exact
  belief/value/CFV targets come from C++; features and tokens from the exported public chart.

The extension module is looked up in $NEGAMIX_CPP_BUILD, then in cpp/build/<preset> of this
repository (gcc-release first). Build it with `cmake --preset gcc-release && cmake --build --preset
gcc-release` from `cpp/`.
"""

import importlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ('gcc-release', 'clang-release', 'gcc-debug', 'clang-debug')


def load():
    """Import `negamix_cpp`, adding its build directory to sys.path if needed."""
    try:
        return importlib.import_module('negamix_cpp')
    except ImportError:
        pass
    candidates = [os.environ['NEGAMIX_CPP_BUILD']] if os.environ.get('NEGAMIX_CPP_BUILD') else []
    candidates += [str(ROOT / 'cpp' / 'build' / preset) for preset in PRESETS]
    for directory in candidates:
        if any(Path(directory).glob('negamix_cpp*')):
            sys.path.insert(0, directory)
            return importlib.import_module('negamix_cpp')
    raise ImportError('negamix_cpp is not built; run cmake --preset gcc-release && '
                      'cmake --build --preset gcc-release in cpp/')


def contiguous(p):
    return np.ascontiguousarray(p, dtype=np.float64)


class CppBackend:
    """`advance`, `exploit`, `best_responses` and pass counters as in closed_loop_graph's backends."""

    def __init__(self, name, chart_path=None, topology='cpp-procedural', schedule='pdcfr+'):
        if topology not in ('cpp-procedural', 'cpp-materialized'):
            raise ValueError('topology must be cpp-procedural or cpp-materialized')
        module = load()
        self.native = module.Game(name, topology.removeprefix('cpp-'))
        self.materialized = topology == 'cpp-materialized'
        self.passes_per_round = 4 if self.materialized else 2
        self.passes_per_exploit = 3 if self.materialized else 1
        self.schedule = schedule
        info = self.native.info()
        self.info = info
        if chart_path is not None:
            from closed_loop_graph import PublicChart
            self.game = PublicChart(chart_path, name)
        else:
            from belief_bootstrap_game import Benchmark
            from ld6_public import LD6Public
            self.game = LD6Public() if name == 'ld6' else Benchmark(name)
        groups = self.game.game.groups
        if not (np.array_equal(info['groups'], groups) and np.array_equal(info['counts'], self.game.game.counts)
                and np.array_equal(info['seats'], self.game.game.seats)):
            raise ValueError('C++ information-set rows differ from the public chart rows')
        self.counts = self.game.game.counts
        self.topology_array_bytes = info['topology_bytes']
        self.discovery_edges = info['edges']
        self._edges = 0

    def advance(self, state, start, end, observe=None):
        if observe is None:
            self.native.advance(*state, start, end, self.schedule)
        else:
            for t in range(start + 1, end + 1):
                for seat in (0, 1):
                    root, q, weighted = self.native.seat_step(*state, t, seat, self.schedule)
                    observe(t, seat, root, q, weighted, state)
        if not self.materialized:
            self._edges += 2 * (end - start) * self.discovery_edges

    def best_responses(self, p):
        if not self.materialized:
            self._edges += self.discovery_edges
        return self.native.best_responses(contiguous(p))

    def exploit(self, p):
        if not self.materialized:
            self._edges += self.discovery_edges
        return self.native.exploit(contiguous(p))

    @property
    def generated_edges(self):
        return self._edges


class CppBenchmark:
    """The public-state interface of `Benchmark` / `LD6Benchmark` with targets computed in C++."""

    def __init__(self, name, chart_path, topology='cpp-procedural'):
        from belief_bootstrap_game import Benchmark
        from closed_loop_graph import PublicChart
        module = load()
        self.native = module.Game(name, topology.removeprefix('cpp-'))
        chart = PublicChart(chart_path, name)
        self.name = name
        self.channels, self.width = chart.channels, chart.width
        self.game = chart.game
        self.row_obs, self.row_rank = chart.row_obs, chart.row_rank
        self.seat, self.tokens, self.legal, self.features = chart.seat, chart.tokens, chart.legal, chart.features
        tables = self.native.public_tables()
        if tables['channels'] != self.channels or not np.array_equal(tables['seat'], self.seat):
            raise ValueError('C++ public tables differ from the public chart')
        self.tables = tables
        self.matrix = tables['matrix']
        self.ntypes = tables['ntypes']
        self.chance, self.prior = tables['chance'], tables['prior']
        self.parent, self.depth = tables['parent'], tables['depth']
        self.cfv_mask, self.scale = tables['cfv_mask'], tables['scale']
        self.valid = self.chance > 0
        self.levels = [np.flatnonzero(self.depth == d) for d in range(self.depth.max() + 1)]
        self.independent_chance = tables['factored']
        if self.independent_chance:
            self.chance_factors = tables['chance_factors']
            self.type_prefix = tables['type_prefix']
        self.dense = Benchmark.dense.__get__(self)
        self.rows = Benchmark.rows.__get__(self)
        self.feature_ranges = Benchmark.feature_ranges.__get__(self)

    def inputs(self, p):
        return self.native.inputs(contiguous(p))

    def posterior(self, reach):
        return self.native.posterior(contiguous(reach))

    def posterior_factors(self, reach):
        return self.native.posterior_factors(contiguous(reach))

    def targets(self, p, reach=None):
        from belief_bootstrap_game import Targets
        t = self.native.targets(contiguous(p), None if reach is None else contiguous(reach))
        return Targets(t['joint'], t['fallback'], t['reachable'], t['weight'], t['value'], t['cfv'],
                       t['cfv_mask'], t['conditional'], t['opponent_mass'])
