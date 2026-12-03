# SPDX-License-Identifier: BSL-1.0
"""Mia: search over the turn graph (depth-limited, per public decision) and the Mia network adapter interface.

Turn states (c, n) form a DAG (mia_parity.states, backward order); a turn's successors are (m, j + 1) for every
non-top claim m > c and throw j < n. A search invocation at turn `key` solves the turns within `depth` turn levels of
it (key itself is level 0) in the DAG's backward order with native PDCFR+ (cpp-ext MiaTurn, fresh state, `iterations`
rounds) against continuations from the turns solved so far; turns at level `depth` are frontier turns valued by an
evaluator (scalar value to their roller). Every turn reachable from a turn is already a direct successor (claims only
rise, throws only fall), so depth 1 is the only proper depth limit and depth >= 2 is the full reachable graph. `depth=None` is the full graph (no evaluator): exactly
mia_parity.native_equilibrium.

Optionally a network supplies a candidate profile per turn, used only if its exact local exploitability (the turn's
best-response gap at the invocation's continuations, cash units) is <= tau; otherwise the turn is solved.

`deploy()` runs one invocation per turn state (every turn entry is a public decision) and certifies the deployed
profile by the global best-response interval over the DAG (lower <= game value <= upper; exploitability =
(upper - lower) / 2), the controller's `best_response_interval` semantics.

Network adapter interface (`MiaNetwork`): a frozen Mia network exported with the controller's code
(`mia_export.py`): `profile()` (decoded reduced profile per turn state) and `value(key)` (value head at the turn's
first roller row, expected over the roll, cash units). The adapter only reads exported outputs; inference parity with
another backend would compare against the exported weights.
"""

import time

import numpy as np

import mia_parity as mp

TOP = mp.TOP
FACES = (31, 32, 41, 42, 43, 51, 52, 53, 54, 61, 62, 63, 64, 65, 11, 22, 33, 44, 55, 66, 21)
Q = np.array([1. if f//10 == f % 10 else 2. for f in FACES])/36


def successors(key):
    c, n = key
    return {(m, j) for m in range(c + 1, TOP) for j in range(1, n + 1)}


class MiaNetwork:
    def __init__(self, path, context='own'):
        with np.load(path) as data:
            self.data = {k: data[k] for k in data.files}
        self.context = context
        self.keys = [tuple(int(v) for v in k) for k in self.data['states']]
        self.index = {k: i for i, k in enumerate(self.keys)}

    def profile(self):
        return {k: (self.data[f'{self.context}/{k[0]}/{k[1]}/sender'], self.data[f'{self.context}/{k[0]}/{k[1]}/receiver'])
                for k in self.keys}

    def value(self, key):
        return float(Q @ self.data[f'{self.context}/roller_values'][self.index[key]])


class ExactValues:
    """An evaluator from known turn values (e.g. the controller's LP equilibrium, or a solved graph)."""

    def __init__(self, values):
        self.values = dict(values)

    def value(self, key):
        return float(self.values[key])


class MiaGraphSearch:
    def __init__(self, evaluator=None, depth=None, iterations=256, tau=1e-2, network=None, module=None):
        if depth is not None and evaluator is None:
            raise ValueError('a depth-limited search needs an evaluator for its frontier turns')
        self.module = module or mp.ext()
        self.evaluator, self.depth, self.iterations, self.tau = evaluator, depth, iterations, tau
        self.candidates = network.profile() if network is not None else None
        self.order = {k: i for i, k in enumerate(mp.states())}
        self.log = []

    def region(self, key):
        """Turns solved by an invocation at `key` and the frontier turns valued by the evaluator."""
        if self.depth is None:
            inside, frontier = {key}, set()
            stack = [key]
            while stack:
                for s in successors(stack.pop()):
                    if s not in inside:
                        inside.add(s)
                        stack.append(s)
            return inside, frontier
        inside, level = {key}, {key}
        for _ in range(self.depth - 1):
            level = {s for k in level for s in successors(k)} - inside
            inside |= level
        frontier = {s for k in inside for s in successors(k)} - inside
        return inside, frontier

    def solve_turn(self, key, values):
        c, n = key
        game = self.module.mia_turn(c, n, np.ascontiguousarray(mp.continuation(c, n, values)))
        info = game.info()
        if self.candidates is not None:
            sender, receiver = self.candidates[key]
            policy = mp.tree_policy(game, sender, receiver, TOP - c)
            b = game.best_responses(policy)
            if (b[0] + b[1])/2 <= self.tau:
                return policy, game, 'network'
        rows, w = len(info['counts']), info['width']
        state = [np.zeros((rows, w)) for _ in range(4)]
        for i, k in enumerate(info['counts']):
            state[0][i, :k] = 1./k
        game.advance(*state, 0, self.iterations, 'pdcfr+')
        return mp.normalize(state[2], info['counts']), game, 'solve'

    def invoke(self, key):
        t0 = time.perf_counter_ns()
        inside, frontier = self.region(key)
        values = {k: self.evaluator.value(k) for k in frontier}
        policies, sources = {}, {}
        for k in sorted(inside, key=self.order.get):
            policies[k], game, sources[k] = self.solve_turn(k, values)
            values[k] = float(game.seat_values(policies[k], 0)[0])
        c, n = key
        b = game.best_responses(policies[key])          # the last solved turn is `key` (backward order)
        record = dict(key=key, turns=len(inside), frontier=len(frontier), local=[float(-b[1]), float(b[0])],
                      value=values[key], network=sum(v == 'network' for v in sources.values()),
                      ns=time.perf_counter_ns() - t0)
        self.log.append(record)
        return policies[key], record

    def deploy(self):
        """One invocation per turn state; the deployed profile's certified global interval."""
        if self.depth is None:                                  # the full graph: one backward pass serves every turn
            t0 = time.perf_counter_ns()
            r = mp.native_equilibrium(self.iterations, self.module) if self.candidates is None else None
            if r is not None:
                return dict(lower=r['lower'], upper=r['upper'], policies=r['policies'], invocations=1,
                            ns=time.perf_counter_ns() - t0)
        policies = {}
        for key in mp.states():
            policies[key], _ = self.invoke(key)
        lower, upper = {}, {}
        for key in mp.states():
            c, n = key
            upper[key] = float(self.module.mia_turn(c, n, np.ascontiguousarray(mp.continuation(c, n, lower)))
                               .best_responses(policies[key])[0])
            lower[key] = float(-self.module.mia_turn(c, n, np.ascontiguousarray(mp.continuation(c, n, upper)))
                               .best_responses(policies[key])[1])
        return dict(lower=lower[mp.START], upper=upper[mp.START], policies=policies, invocations=len(policies),
                    ns=sum(r['ns'] for r in self.log))
