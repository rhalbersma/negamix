# SPDX-License-Identifier: BSL-1.0
"""Python side of the native depth-limited recursive search (`cpp/include/negamix/search`, module `negamix_search`).

All heavy loops are native. This module loads the extension, drives the external (Python-supplied) typed
boundary, and wraps #67's sequence-form continuation LP (`recursive_leaf_oracle.ContinuationLP`) as an offline
external oracle for parity tests and small comparisons. Labels of public states are taken from
`training/tabular_offpath.py` on branch claude/mmd-offpath (same authors, BSL-1.0), copied here unchanged.
"""

import importlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ('gcc-release', 'clang-release', 'gcc-debug', 'clang-debug')
GAMES = ('kuhn', 'kuhn13', 'leduc', 'ld6', 'three-type')


def load():
    """Import `negamix_search`, adding its build directory to sys.path if needed."""
    try:
        return importlib.import_module('negamix_search')
    except ImportError:
        pass
    candidates = [os.environ['NEGAMIX_CPP_BUILD']] if os.environ.get('NEGAMIX_CPP_BUILD') else []
    candidates += [str(ROOT / 'cpp' / 'build' / preset) for preset in PRESETS]
    for directory in candidates:
        if any(Path(directory).glob('negamix_search*')):
            sys.path.insert(0, directory)
            return importlib.import_module('negamix_search')
    raise ImportError('negamix_search is not built; run cmake --preset gcc-release && '
                      'cmake --build --preset gcc-release in cpp/')


def uniform(name):
    info = load().game_info(name)
    legal = np.arange(info['width'])[None, :] < info['counts'][:, None]
    return np.ascontiguousarray(legal / legal.sum(1, keepdims=True))


def contiguous(p):
    return np.ascontiguousarray(p, dtype=np.float64)


def external_round(search, evaluate):
    """One alternating round with a Python typed evaluator: evaluate(request, seat) -> (v0, v1)."""
    search.begin_round()
    for seat in (0, 1):
        requests = search.prepare(seat)
        search.finish(seat, [tuple(contiguous(v) for v in evaluate(r, seat)) for r in requests])


class LPOracle:
    """#67's exact continuation LP as an external typed evaluator (offline oracle).

    The request's per-type ranges become #67's per-history entry reaches (history order and type order are the
    same depth-first first-appearance order), and #67's own solution cache and message arithmetic are used, so a
    native search driven by this oracle reproduces #67's equilibrium-mode RecursiveCFR."""

    def __init__(self, name, horizon, blueprint=None, selector=0):
        from recursive_depth import Boundary, PokerAdapter, Work
        from run_recursive_depth import problem
        self.adapter = PokerAdapter(name)
        spec = horizon[1:] if horizon.startswith('d') else horizon
        self.problem = problem(self.adapter, spec)
        if blueprint is None:
            blueprint = uniform(name)
        self.boundary = Boundary(self.problem, 'equilibrium', blueprint, selector)
        self.work = Work()
        paths = load().game_info(name)['paths']
        self.keys = {o: tuple(paths[o]) for o in range(len(paths))}

    def reach(self, request):
        model = self.boundary.models[self.keys[request['observation']]]
        return np.stack([request['range0'][model.entry[:, 0]], request['range1'][model.entry[:, 1]]], axis=1)

    def solve(self, request):
        key = self.keys[request['observation']]
        return self.boundary.solution(key, self.reach(request), self.work)

    def __call__(self, request, seat):
        result = self.solve(request)
        out = []
        for s in (0, 1):
            vector, mass = result.deviation[s], result.mass[s]
            out.append(np.divide(vector, mass, out=np.zeros_like(vector), where=mass > 0))
        return out


def leduc_label(path):
    """Readable public path of Leduc: k check, r raise, c call, f fold, |X| board rank (tabular_offpath.py)."""
    out, owing, checked, rnd, raises, ranks = [], False, False, 0, 0, 'JQK'
    for sym in path:
        if rnd == 0 and len(out) and out[-1] == 'end0':
            out[-1] = '|%s|' % ranks[sym]
            rnd, owing, checked, raises = 1, False, False, 0
            continue
        if owing:
            name = 'fcr'[sym]
        else:
            name = 'kr'[sym]
        out.append(name)
        if name == 'r':
            owing, raises, checked = True, raises + 1, False
        elif name == 'c' or (name == 'k' and checked):
            if rnd == 0:
                out.append('end0')
            owing = False
        elif name == 'k':
            checked = True
    return ''.join(x for x in out if x != 'end0')


def ld6_label(path):
    """LD6 public path: claims as digits, accept as 'a' (tabular_offpath.py)."""
    return ''.join('a' if sym == 0 else str(sym) for sym in path)


def label(name, path):
    return {'leduc': leduc_label, 'ld6': ld6_label}.get(name, lambda p: str(tuple(p)))(path)
