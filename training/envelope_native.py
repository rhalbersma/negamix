# SPDX-License-Identifier: BSL-1.0
"""C5 envelope certificates integrated into native depth-limited search (LP3 = Leduc first).

Spec: docs/c5-followups.md (research/c-series d6465c6, PR #95) section 2 (trunk max-sum) and section 3 (range-robust
per-history caps, the sublinear envelope, validity conditions 3.3); the closed-form envelope and its guards are
`c5_caps_native.envelope` (agent 2's reimplementation, this branch).

What is certified. For a decision profile sigma = (trunk policy, one continuation per frontier public state) and an
exploiter seat d, the exploiter's best-response value BR_d(sigma) (seat-d units, counterfactual at the root). NC =
BR_0 + BR_1. BR_d is a max-sum over d's trunk information-set tree whose leaves are
  * at a frontier state b and exploiter type t: V_{b,t}(w_b), the exact typed best-response CFV of type t against the
    defender's continuation at b, a function of the defender's entry reach w_b (convex, homogeneous of degree 1);
  * terminals inside the trunk: chance x defender reach x payoff.

Three arms per decision and seat:
  (a) full traversal: the engine's exact best responses on the complete profile (cost: 2 x game histories);
  (b) depth-limited, no envelopes: exact typed BR values at every frontier state (Local.check) + the trunk max-sum;
      equals (a) (tested);
  (c) depth-limited with envelopes: per frontier state and exploiter type a range-robust cap (per-defender-type points
      kappa and the certification point (w0, V(w0)), closed-form sublinear envelope), reused while VALID:
        V1  the defender's continuation at b is unchanged since certification (compared bitwise);
        V2  the cap is evaluated at the current defender reach w_b (recomputed every decision);
        V3  no stored trunk or sibling value is reused: the trunk max-sum is recomputed every decision.
      An invalid cap is refused and re-certified (conservative rule; no transport policy: that is C6). The decision is
      ACCEPTED iff V_hat_d <= V_ref_d + eps, V_ref_d being the exact value at the last exact evaluation; a rejected
      decision falls back to arm (b) (cost counted) and rebases V_ref_d.
Costs are history visits reported by the engine (Local.check) or counted here (trunk max-sum), plus wall time.

C6 interface (not implemented): `CapStore.valid(b, d, sigma)` is where a transport policy would decide to keep a cap
across a defender change (e.g. by a drift bound); here it is exactly V1.
"""

import ctypes
from dataclasses import dataclass, field
import time

import numpy as np

from c5_caps_native import envelope


class Setting:
    """A native game cut at a horizon: frontier states, continuation rows, entry sequences, trunk tree, terminals."""

    def __init__(self, module, game, horizon):
        self.module, self.game, self.horizon = module, game, horizon
        info = module.game_info(game)
        self.counts = np.asarray(info['counts'])
        self.seats = np.asarray(info['seats'])
        self.parents = np.asarray(info['parents'])
        self.groups = np.asarray(info['groups'])
        self.paths = [tuple(p) for p in info['paths']]
        self.width = int(info['width'])
        self.n = len(self.counts)
        self.histories = int(info['histories'])
        probe = module.Search(game, 'procedural', horizon, 'external').info()
        self.trunk = np.asarray(probe['active'], bool)
        self.boundary = probe['boundary']
        self.local = module.Local(game, horizon)
        self.rows = [np.asarray(r['rows']) for r in self.local.rows()]
        self.obs = [int(b['observation']) for b in self.boundary]
        self.index = {p: o for o, p in enumerate(self.paths)}
        self.row_of = {(int(o), int(c)): i for i, (o, c) in enumerate(self.groups)}
        self.symbols = [list(x) for x in info['symbols']]
        self.nchan = {}
        for o, _ in self.groups:
            self.nchan[int(o)] = self.nchan.get(int(o), 0) + 1
        self.entries = [[self._entries(k, s) for s in (0, 1)] for k in range(len(self.boundary))]
        term = module.terminals(game)
        below = set(int(r) for rows in self.rows for r in rows)
        self.terminals = []        # (chance x payoff, sequence chain per seat) of terminals inside the trunk
        for h in range(len(term['chance'])):
            chains = []
            for s in (0, 1):
                row, a = (int(v) for v in term['seq'][h, s])
                chain = []
                while row >= 0:
                    chain.append((row, a))
                    row, a = (int(v) for v in self.parents[row])
                chains.append(chain)
            if not any(r in below for chain in chains for r, _ in chain):
                self.terminals.append((float(term['chance'][h]*term['payoff'][h]), chains))
        self.children = [{}, {}]
        for i in np.flatnonzero(self.trunk):
            p = tuple(int(v) for v in self.parents[i])
            if p[0] >= 0 and self.trunk[p[0]]:
                self.children[self.seats[i]].setdefault(p, []).append(int(i))
        self.roots = [[int(i) for i in np.flatnonzero(self.trunk) if self.seats[i] == s
                       and not (self.parents[i][0] >= 0 and self.trunk[self.parents[i][0]])] for s in (0, 1)]

    def _entries(self, k, s):
        """Seat s's last own trunk sequence (row, action index) for every boundary type of state k, by a walk along
        the public path. Actions are mapped from path symbols through the engine's per-observation symbol lists.
        Channels may refine along the path (LD6 rolls): an ancestor observation with n_c channels holds the coarse
        channel ch // (n_b / n_c) of a boundary channel ch among n_b (mixed-radix, first roll most significant;
        validated by the trunk max-sum reproducing the engine's best responses, tested). Earlier own sequences
        follow from the engine's parent pointers."""
        path = self.paths[self.obs[k]]
        fine = self.boundary[k][f'channels{s}']
        out = []
        for ch in fine:
            last = None
            for cut in range(len(path)):
                a = self.index.get(path[:cut])
                if a is None or a not in self.nchan or self.seats[self.row_of[(a, 0)]] != s:
                    continue
                n_c = self.nchan[a]
                if len(fine) % n_c:
                    raise ValueError('channel refinement is not a mixed-radix prefix')
                row = self.row_of.get((a, int(ch)//(len(fine)//n_c)))
                if row is not None:
                    last = (row, self.symbols[a].index(path[cut]))
            out.append(last)
        return out

    def ranges(self, trunk_policy, k):
        """Entry ranges (x0, x1) of state k: products of the trunk policy along each type's own sequence chain."""
        out = []
        for s in (0, 1):
            x = np.ones(len(self.entries[k][s]))
            for t, seq in enumerate(self.entries[k][s]):
                row, a = seq if seq is not None else (-1, -1)
                while row >= 0:
                    x[t] *= trunk_policy[row, a]
                    row, a = (int(v) for v in self.parents[row])
            out.append(x)
        return out

    def range_steps(self, k):
        """Multiplications along the entry chains of state k (the cost of `ranges`, counted as node visits)."""
        n = 0
        for s in (0, 1):
            for seq in self.entries[k][s]:
                row = seq[0] if seq is not None else -1
                while row >= 0:
                    n += 1
                    row = int(self.parents[row][0])
        return n

    def raw_mass(self, k, x0, x1):
        b = self.boundary[k]
        c, t0, t1 = np.asarray(b['chance']), np.asarray(b['type0']), np.asarray(b['type1'])
        return np.bincount(t0, c*x1[t1], minlength=len(x0)), np.bincount(t1, c*x0[t0], minlength=len(x1))

    def exact(self, k, x0, x1, cont):
        """Exact typed BR CFVs of both seats at state k (raw ranges) and the visits of the check."""
        chk = self.local.check(self.obs[k], np.ascontiguousarray(x0), np.ascontiguousarray(x1),
                               np.ascontiguousarray(cont))
        m0, m1 = self.raw_mass(k, x0, x1)
        return (np.asarray(chk['values0'])*m0, np.asarray(chk['values1'])*m1), int(chk['histories'])

    def trunk_value(self, d, trunk_policy, leaf):
        """max-sum over seat d's trunk plans. leaf[(k, t)] = value of exploiter type t at state k (counterfactual).
        Defender and chance enter through the leaf values and the terminal weights. Returns (value, visits)."""
        seq = {}
        for k in range(len(self.boundary)):
            for t, e in enumerate(self.entries[k][d]):
                if (k, t) in leaf:
                    seq[e] = seq.get(e, 0.) + leaf[(k, t)]
        sign = 1. if d == 0 else -1.
        for cu, chains in self.terminals:
            w = cu*sign
            for row, a in chains[1 - d]:
                w *= trunk_policy[row, a]
            e = chains[d][0] if chains[d] else None
            seq[e] = seq.get(e, 0.) + w
        visits = [0]
        memo = {}

        def value(i):
            if i not in memo:
                visits[0] += 1
                memo[i] = max(seq.get((i, a), 0.) + sum(value(c) for c in self.children[d].get((i, a), ()))
                              for a in range(self.counts[i]))
            return memo[i]
        return seq.get(None, 0.) + sum(value(i) for i in self.roots[d]), visits[0] + len(self.terminals)


# --------------------------------------------------------------------------------------------- native memory
class Alloc:
    """Live-byte peaks from the counting allocator of #112 (tools/alloc_counter, loaded with LD_PRELOAD and
    PYTHONMALLOC=malloc: engine C++ allocations, NumPy buffers and Python objects). Inactive when not preloaded."""

    def __init__(self):
        try:
            lib = ctypes.CDLL(None)
            self.current, self.peak = lib.negamix_alloc_current, lib.negamix_alloc_peak
            self.reset = lib.negamix_alloc_reset_peak
            self.current.restype = self.peak.restype = ctypes.c_longlong
            self.active = True
        except AttributeError:
            self.active = False
        self.process_peak = 0

    def start(self):
        if not self.active:
            return None
        base = self.current()
        self.process_peak = max(self.process_peak, self.peak())
        self.reset()
        return base

    def stop(self, base):
        """Peak live bytes above `base` since `start` (None when inactive)."""
        if not self.active:
            return None
        top = self.peak()
        self.process_peak = max(self.process_peak, top)
        return top - base


ALLOC = Alloc()


# --------------------------------------------------------------------------------------------- caps
class CapStore:
    """Range-robust caps per (state, exploiter seat): kappa[t, h] (exploiter type t, defender type h, defender reach
    e_h), the certification point w0 (defender entry reach) and V(w0) per exploiter type, and the defender's
    continuation rows they were certified under."""

    def __init__(self, setting):
        self.s = setting
        self.caps = {}

    def defender_rows(self, k, d, cont):
        return np.ascontiguousarray(cont[self.s.seats[self.s.rows[k]] == 1 - d]).tobytes()

    def valid(self, k, d, cont):
        """V1, and the C6 plug-in point: a transport policy would decide here; the conservative rule refuses."""
        c = self.caps.get((k, d))
        return c is not None and c['defender'] == self.defender_rows(k, d, cont)

    def certify(self, k, d, x0, x1, cont, at=None):
        """kappa by nh unit-range checks, plus the certification point (x0, x1). `at` = exact typed values of both
        seats at (x0, x1) already known (from the search's own check or solve): that check is then not repeated."""
        s = self.s
        b = s.boundary[k]
        nd, nh = b['types'][d], b['types'][1 - d]
        kappa = np.zeros((nd, nh))
        visits = 0
        for h in range(nh):
            unit = np.eye(nh)[h]
            r = (np.ones(nd), unit) if d == 0 else (unit, np.ones(nd))
            vals, n = s.exact(k, r[0], r[1], cont)
            kappa[:, h] = vals[d]
            visits += n
        if at is None:
            vals, n = s.exact(k, x0, x1, cont)
            visits += n
        else:
            vals = at
        w0 = (x1 if d == 0 else x0).copy()
        self.caps[(k, d)] = dict(kappa=kappa, w0=w0, v0=vals[d].copy(), defender=self.defender_rows(k, d, cont),
                                 decisions=0, range_changes=0, last_w=w0.copy(), born=None)
        return visits

    def value(self, k, d, w):
        c = self.caps[(k, d)]
        return np.array([envelope(c['kappa'][t], c['w0'], c['v0'][t], w)[0] for t in range(len(c['v0']))])

    def bytes(self):
        return sum(8*(c['kappa'].size + c['w0'].size + c['v0'].size) for c in self.caps.values())


# --------------------------------------------------------------------------------------------- decisions
def profile_of(setting, trunk_policy, conts):
    p = np.zeros((setting.n, setting.width))
    for i in range(setting.n):
        p[i, :setting.counts[i]] = trunk_policy[i, :setting.counts[i]] if setting.trunk[i] else 1./setting.counts[i]
    for k, cont in enumerate(conts):
        p[setting.rows[k]] = cont
    return p


@dataclass
class Ledger:
    variant: str = 'guarded'
    decisions: int = 0
    accepted: list = field(default_factory=lambda: [0, 0])
    rejected: list = field(default_factory=lambda: [0, 0])
    reused: int = 0
    refused: int = 0             # caps refused by V1 (then re-certified)
    certifications: int = 0
    visits: dict = field(default_factory=lambda: dict(full=0, exact=0, envelope=0, certification=0, fallback=0,
                                                     exact_trunk=0, fallback_trunk=0, ranges=0))
    seconds: dict = field(default_factory=lambda: dict(full=0., exact=0., envelope=0.))
    peaks: dict = field(default_factory=lambda: dict(full=0, exact=0, envelope=0))   # native live-byte peaks
    slack: list = field(default_factory=list)
    lifetimes: list = field(default_factory=list)   # (reuses, range changes, rounds alive) of each cap when refused
    violations: int = 0          # V_hat < exact BR (a cap that is not an upper bound)
    unsafe: int = 0              # accepted although exact BR > V_ref + eps
    records: list = field(default_factory=list)

    def net(self):
        """Visits avoided by arm (c) against arm (b), net of certification and fallbacks."""
        v = self.visits
        return v['exact'] - (v['envelope'] + v['certification'] + v['fallback'])

    def net_integrated(self):
        """The same when arm (b) takes its frontier values from the search's own output (Local.solve and the S4 check
        return the exact typed BR values at the deployed continuation and ranges): arm (b) then costs only its trunk
        max-sums, so this is <= -certification <= 0 by construction."""
        v = self.visits
        return v['exact_trunk'] - (v['envelope'] + v['certification'] + v['fallback_trunk'])


VARIANTS = ('guarded',      # V1-V3 enforced (the conservative rule)
            'stale-cap',    # V1 violated: a cap is kept after the defender's continuation changed
            'old-reach',    # V2 violated: caps evaluated at their certification reach w0, not the current reach
            'degree-1',     # range-robustness dropped: typed BR conditional values at w0 times the current mass
            'stale-leaf')   # V3 violated: last decision's leaf values reused at states whose continuation is unchanged
JOINT = 'stale-cap+old-reach+stale-leaf'   # all three section 3.3 conditions dropped together


def certify_decision(setting, store, trunk_policy, conts, v_ref, eps, ledger, check_full=True, variant='guarded',
                     memo=None, round_=None):
    """All three arms for one decision; updates the store and the ledger; returns (full, exact, V_hat, accepted,
    new v_ref). `round_` is the outer round of the decision (default: the decision count; one decision per round in
    every trajectory here). `variant` drops one validity condition on purpose (adversarial regressions); `memo`
    carries the previous decision's leaves for 'stale-leaf'. Several variants combine with '+' (e.g. JOINT)."""
    s = setting
    drops = set(variant.split('+')) - {'guarded'}
    assert drops <= set(VARIANTS), variant
    nb = len(s.boundary)
    # Entry ranges: needed by arms (b) and (c) (not by (a)); their cost is charged to both, in visits and seconds.
    t0 = time.perf_counter()
    ranges = [s.ranges(trunk_policy, k) for k in range(nb)]
    range_seconds = time.perf_counter() - t0
    range_cost = sum(s.range_steps(k) for k in range(nb))
    ledger.visits['ranges'] += range_cost
    ledger.decisions += 1
    now = ledger.decisions if round_ is None else round_
    # (a) full traversal
    t0 = time.perf_counter()
    mem = ALLOC.start()
    full = None
    if check_full:
        br = s.module.best_responses(s.game, profile_of(s, trunk_policy, conts))
        full = (float(br[0]), float(br[1]))
        ledger.visits['full'] += 2*s.histories
    ledger.seconds['full'] += time.perf_counter() - t0
    if mem is not None:
        ledger.peaks['full'] = max(ledger.peaks['full'], ALLOC.stop(mem))
    # (b) exact depth-limited
    t0 = time.perf_counter()
    mem = ALLOC.start()
    exact_vals, exact_cost = [], 0
    for k in range(nb):
        vals, n = s.exact(k, ranges[k][0], ranges[k][1], conts[k])
        exact_vals.append(vals)
        exact_cost += n
    exact, trunk_cost = [], range_cost
    for d in (0, 1):
        v, n = s.trunk_value(d, trunk_policy, {(k, t): exact_vals[k][d][t] for k in range(nb)
                                               for t in range(len(exact_vals[k][d]))})
        exact.append(v)
        trunk_cost += n
    exact_cost += trunk_cost
    ledger.visits['exact'] += exact_cost
    ledger.visits['exact_trunk'] += trunk_cost
    ledger.seconds['exact'] += time.perf_counter() - t0 + range_seconds
    if mem is not None:
        ledger.peaks['exact'] = max(ledger.peaks['exact'], ALLOC.stop(mem))
    # (c) envelopes
    t0 = time.perf_counter()
    mem = ALLOC.start()
    ledger.visits['envelope'] += range_cost
    vhat, accepted = [], []
    new_ref = list(v_ref)
    fallback = False
    for d in (0, 1):
        leaf, nvis = {}, 0
        for k in range(nb):
            w = ranges[k][1 - d]
            valid = store.valid(k, d, conts[k])
            if 'stale-cap' in drops and (k, d) in store.caps:
                valid = True
            if 'stale-leaf' in drops and memo is not None and (k, d) in memo and memo[(k, d)][0] == \
                    store.defender_rows(k, d, conts[k]):
                for t, v in enumerate(memo[(k, d)][1]):
                    leaf[(k, t)] = v
                continue
            if valid:
                cap = store.caps[(k, d)]
                ledger.reused += 1
                cap['decisions'] += 1
                if not np.array_equal(w, cap['last_w']):
                    cap['range_changes'] += 1
                    cap['last_w'] = w.copy()
            else:
                if (k, d) in store.caps:
                    old = store.caps[(k, d)]
                    ledger.refused += 1
                    ledger.lifetimes.append((old['decisions'], old['range_changes'], now - old['born']))
                ledger.visits['certification'] += store.certify(k, d, ranges[k][0], ranges[k][1], conts[k])
                store.caps[(k, d)]['born'] = now
                ledger.certifications += 1
            cap = store.caps[(k, d)]
            if 'old-reach' in drops:
                vals = store.value(k, d, cap['w0'])
            elif 'degree-1' in drops:
                m = s.raw_mass(k, *ranges[k])[d]
                m0 = s.raw_mass(k, *((ranges[k][0], cap['w0']) if d == 0 else (cap['w0'], ranges[k][1])))[d]
                vals = np.where(m0 > 0, cap['v0']/np.where(m0 > 0, m0, 1.), 0.)*m
            else:
                vals = store.value(k, d, w)
            for t, v in enumerate(vals):
                leaf[(k, t)] = v
            if memo is not None:
                memo[(k, d)] = (store.defender_rows(k, d, conts[k]), [leaf[(k, t)] for t in range(len(vals))])
        v, n = s.trunk_value(d, trunk_policy, leaf)
        nvis += n
        ledger.visits['envelope'] += nvis
        vhat.append(v)
        if v_ref[d] is not None and v <= v_ref[d] + eps:
            accepted.append(True)
            ledger.accepted[d] += 1
            if exact[d] > v_ref[d] + eps + 1e-12:
                ledger.unsafe += 1
        else:
            accepted.append(False)
            ledger.rejected[d] += 1
            fallback = True
            new_ref[d] = exact[d]
        if v < exact[d] - 1e-12:
            ledger.violations += 1
        ledger.slack.append(v - exact[d])
    if fallback:                     # the exact value of a rejected decision costs arm (b)
        ledger.visits['fallback'] += exact_cost - range_cost        # the ranges are already computed
        ledger.visits['fallback_trunk'] += trunk_cost - range_cost
    ledger.seconds['envelope'] += time.perf_counter() - t0 + range_seconds
    if mem is not None:
        ledger.peaks['envelope'] = max(ledger.peaks['envelope'], ALLOC.stop(mem))
    ledger.records.append(dict(exact=exact, vhat=vhat, accepted=accepted, full=full))
    return full, exact, vhat, accepted, new_ref


# --------------------------------------------------------------------------------------------- trajectories
def trajectory(module, game, horizon, rounds, tau=1e-2, iterations=256, check=16, trunk='average', resolve=False,
               work=None):
    """Decisions from a native depth-limited search: after every outer round, the trunk policy (the PDCFR+ average
    or current iterate, normalized) and one continuation per frontier state. A continuation is held while it passes
    the exact check at the new entry ranges (gap <= tau, the S4 stored-continuation rule) and re-solved otherwise
    (fixed rule); with resolve=True every decision re-solves (per-decision re-search). Yields (round, trunk_policy,
    continuations, resolved flags). `work`, if a list, receives per round the frontier visits of the dynamics
    themselves: (nested-solve histories of the re-solves plus the held-continuation checks, regret rows updated by
    the re-solves)."""
    s = Setting(module, game, horizon)
    search = module.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations,
                           adaptive=dict(rule=0, low=check, check=check, tolerance=tau, commitments=True))
    conts = [None]*len(s.boundary)
    for r in range(1, rounds + 1):
        search.advance(1)
        st = search.state()
        raw = st['average'] if trunk == 'average' else st['current']
        tp = np.zeros((s.n, s.width))
        for i in range(s.n):
            c = s.counts[i]
            z = raw[i, :c].sum()
            tp[i, :c] = raw[i, :c]/z if z > 0 else 1./c
        resolved, visits, rows = [], 0, 0
        for k in range(len(s.boundary)):
            x0, x1 = s.ranges(tp, k)
            keep = False
            if conts[k] is not None and not resolve:
                chk = s.local.check(s.obs[k], x0, x1, np.ascontiguousarray(conts[k]))
                visits += int(chk['histories'])
                keep = not np.isfinite(chk['gap']) or chk['gap'] <= tau
            if not keep:
                sol = s.local.solve(s.obs[k], x0, x1, iterations, tau, check)
                conts[k] = np.asarray(sol['policy'])
                # every history counter of the solve (boundary_histories as in work_accounting.WORK; 0 for Local)
                visits += sum(int(sol['work'][key]) for key in ('histories', 'setup_histories', 'boundary_histories',
                                                                'nested_histories', 'continuation_histories',
                                                                'provisional_histories'))
                rows += int(sol['work']['nested_rows_updated'])
            resolved.append(not keep)
        if work is not None:
            work.append((visits, rows))
        yield r, tp, [c.copy() for c in conts], resolved
