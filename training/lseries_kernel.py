"""G-L0/3a exact-leaf ReBeL subgame kernel on LD4. SPDX-License-Identifier: BSL-1.0.

Independent implementation (no upstream code is copied). Upstream semantics are cited by file and line of
facebookresearch/rebel @ 7960a42 and documented in docs/l-series/rebel-audit.md.

Components (docs/l-series/pipeline-skeleton.md section 3):

* ``PublicTree``: the LD4 public tree, derived from the pinned, immutable ``ld6.LiarDiceRules(4, fixed_deal=True)``
  (Codex's LD4 module, read-only).  Types are own dice 0..3 (channel = die - 1).  ``chance[h0, h1]`` is the
  absolute deal probability, 1/16.  ``U[n]`` is the player-0 payoff matrix of a terminal public node.
* ``Subgame``: the public nodes below a root within a horizon in plies.  Decision nodes at the horizon are leaves.
* ``BeliefUpdater``: raw own-reach ranges, ``child`` multiplies the actor's range by its action probability.
* ``Solver``: alternating CFR-D on a subgame with schedules ``lcfr-upstream`` (subgame_solving.cc:538-650) and
  ``cfr_optimizer.SCHEDULES``.  ``profile(t)`` is the profile after t half-steps; ``played(t)`` (t < T) is the
  profile that half-step t + 1 evaluated, recorded at evaluation time.
* ``ExactLeafOracle``: sequence-form LP of the leaf subgame (HiGHS); the leaf value of each own type is its
  counterfactual best-response value against the opponent's LP equilibrium strategy (#135: own types with zero
  reach but positive rival mass get best-response values, never equilibrium-play values).  Mass M = 0 is masked.
* Samplers ``upstream_inclusive``, ``played_only`` and ``linear_even``.

Values are counterfactual and unnormalized: v_i[h] = sum_o chance[h, o] r_opp[o] u_i(h, o), in seat-i units.
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from cfr_optimizer import SCHEDULES, discount
from ld6 import LiarDiceRules, actions
from negamix_rules import State

REGRET_FLOOR = 1e-80          # upstream kRegretSmoothingEps
HANDS = 4


def digest(profile):
    h = hashlib.sha256()
    for n in sorted(profile):
        h.update(np.int64(n).tobytes())
        h.update(np.ascontiguousarray(profile[n]).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- public tree

class PublicTree:
    def __init__(self):
        self.rules = rules = LiarDiceRules(HANDS, fixed_deal=True)
        self.hands = HANDS
        self.chance = np.full((HANDS, HANDS), rules.roll ** 2)
        self.public, self.actor, self.children, self.U = [], [], [], []
        self.parent, self.parent_action, self.depth = [], [], []

        def add(public, actor, parent, action, depth):
            n = len(self.public)
            self.public.append(public)
            self.actor.append(actor)
            self.children.append([])
            self.U.append(None)
            self.parent.append(parent)
            self.parent_action.append(action)
            self.depth.append(depth)
            return n

        def walk(public, actor, parent, action, depth):
            n = add(public, actor, parent, action, depth)
            for a, label in enumerate(actions(public, HANDS, True)):
                if label == 'doubt':
                    t = add(public + ('doubt',), -1, n, a, depth + 1)
                    U = np.zeros((HANDS, HANDS))
                    for h0 in range(HANDS):
                        for h1 in range(HANDS):
                            state = State(actor, public, ((h0 + 1,), (h1 + 1,)))
                            edge = list(rules.fixed_edges(state, False))[a][1]
                            assert edge.actor == -1
                            U[h0, h1] = edge.payoff
                    self.U[t] = U
                    self.children[n].append(t)
                else:
                    self.children[n].append(walk(public + (label,), 1 - actor, n, a, depth + 1))
            return n

        walk((), 0, -1, -1, 0)
        self.actor = np.asarray(self.actor)
        self.obs = np.array([rules.observations[p] if a >= 0 else -1 for p, a in zip(self.public, self.actor)])
        self.node_of_obs = {int(o): n for n, o in enumerate(self.obs) if o >= 0}

    def __len__(self):
        return len(self.public)

    def subtree(self, root):
        out, stack = [], [root]
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(reversed(self.children[n]))
        return out


class Subgame:
    """Public nodes below ``root`` within ``horizon`` plies (None: full depth), in preorder."""

    def __init__(self, tree, root, horizon=None):
        self.tree, self.root, self.horizon = tree, root, horizon
        base = tree.depth[root]
        self.nodes, self.decisions, self.leaves, self.terminals = [], [], [], []
        stack = [root]
        while stack:
            n = stack.pop()
            self.nodes.append(n)
            if tree.actor[n] < 0:
                self.terminals.append(n)
            elif horizon is not None and tree.depth[n] - base >= horizon:
                self.leaves.append(n)
            else:
                self.decisions.append(n)
                stack.extend(reversed(tree.children[n]))
        self.is_leaf = set(self.leaves)


# ---------------------------------------------------------------- beliefs and traversal

class BeliefUpdater:
    """Raw own-reach ranges: b'_actor = b_actor * sigma(a | .); the other range is unchanged."""

    def __init__(self, tree):
        self.tree = tree

    def root(self):
        return np.ones((2, self.tree.hands))

    def child(self, ranges, node, action, sigma_node):
        out = ranges.copy()
        out[self.tree.actor[node]] = ranges[self.tree.actor[node]] * sigma_node[:, action]
        return out


def reaches(sub, ranges, profile):
    """Own reach of every subgame node for both seats."""
    tree = sub.tree
    reach = {sub.root: np.asarray(ranges, dtype=float).copy()}
    for n in sub.nodes:
        if n not in profile:
            continue
        actor = tree.actor[n]
        for a, c in enumerate(tree.children[n]):
            r = reach[n].copy()
            r[actor] = r[actor] * profile[n][:, a]
            reach[c] = r
    return reach


def terminal_values(tree, n, reach, seat, terminal='exact'):
    """Counterfactual terminal values.  'upstream_float' reproduces upstream's float32 cast of the win
    probability (subgame_solving.cc:785, compute_expected_terminal_values :80-98); parity only."""
    C, U = tree.chance, tree.U[n]
    if terminal == 'exact':
        if seat == 0:
            return (C * U) @ reach[1]
        return -((C * U).T @ reach[0])
    # compute_win_probability: believed_counts by own-match count, cumulative from the top, cast to float
    bid = tree.public[n][-2]
    quantity, face = divmod(bid - 1, HANDS)
    matches = [int(d + 1 in (face + 1, HANDS)) for d in range(HANDS)]
    rival = reach[1 - seat]
    counts = [0., 0., 0.]
    for o in range(HANDS):
        counts[matches[o]] += rival[o]
    for k in (1, 0):
        counts[k] += counts[k + 1]
    total = 0.
    for o in range(HANDS):
        total += rival[o]
    bidder = 1 - tree.actor[tree.parent[n]]
    sign = 1. if seat == bidder else -1.
    out = np.empty(HANDS)
    for h in range(HANDS):
        left = max(0, quantity + 1 - matches[h])
        win = float(np.float32(counts[left])) if left < 3 else 0.
        out[h] = sign * (win * 2 - total)
    return out * C[0, 0]


def ordered_sum(columns):
    """Left-to-right sum of a list of arrays (upstream accumulation order, independent of numpy pairwise sums)."""
    total = columns[0].copy()
    for c in columns[1:]:
        total = total + c
    return total


def traverse(sub, reach, profile, seat, leaf_values=None, mode='onpolicy', terminal='exact'):
    """Counterfactual values of ``seat`` at every node; q[n] at seat's decision nodes.

    mode 'onpolicy' follows ``profile`` for both seats; mode 'br' maximizes over seat's own actions per type."""
    tree = sub.tree
    v, q = {}, {}
    for n in reversed(sub.nodes):
        if tree.actor[n] < 0:
            v[n] = terminal_values(tree, n, reach[n], seat, terminal)
        elif n in sub.is_leaf:
            v[n] = leaf_values[n]
        else:
            columns = [v[c] for c in tree.children[n]]
            if tree.actor[n] == seat:
                q[n] = np.stack(columns, axis=1)
                if mode == 'br':
                    v[n] = q[n].max(axis=1)
                else:
                    v[n] = ordered_sum([columns[a] * profile[n][:, a] for a in range(len(columns))])
            else:
                v[n] = ordered_sum(columns)
    return v, q


def uniform_profile(sub):
    H = sub.tree.hands
    return {n: np.full((H, len(sub.tree.children[n])), 1. / len(sub.tree.children[n])) for n in sub.decisions}


# ---------------------------------------------------------------- exact leaf oracle

class ExactLeafOracle:
    """Exact leaf values by a sequence-form LP of the full-depth leaf subgame.

    Ranges are normalized before the LP (range invariance, I3); counterfactual values are rescaled by the
    opponent's total mass M.  With M = 0 the conditional value is undefined: values are 0 and ``masked`` is set."""

    version = 'oracle:lp-highs/br-vs-lp-equilibrium/v1'

    def __init__(self, tree):
        self.tree = tree
        self.calls = 0
        self.structures = {}

    def structure(self, root):
        if root in self.structures:
            return self.structures[root]
        tree = self.tree
        sub = Subgame(tree, root)
        seqs = [{(): 0}, {(): 0}]
        infosets = [[], []]
        last = {root: [(), ()]}        # own parent sequence key per seat and hand-free key (node, action)
        for n in sub.nodes:
            if tree.actor[n] < 0:
                continue
            s = tree.actor[n]
            for a, c in enumerate(tree.children[n]):
                key = (n, a)
                seqs[s][key] = len(seqs[s])
                nxt = list(last[n])
                nxt[s] = key
                last[c] = nxt
            infosets[s].append(n)
        terms = [(t, last[t]) for t in sub.terminals]
        self.structures[root] = out = (sub, seqs, infosets, terms, last)
        return out

    def solve(self, root, b0, b1):
        """LP equilibrium (behavioural, per hand) of the leaf subgame with normalized beliefs."""
        tree = self.tree
        sub, seqs, infosets, terms, last = self.structure(root)
        H = tree.hands
        n0, n1 = H * len(seqs[0]), H * len(seqs[1])

        def index(s, h, key):
            return h * len(seqs[s]) + seqs[s][key]

        rows, cols, vals = [], [], []
        for t, (k0, k1) in terms:
            W = tree.chance * tree.U[t] * np.outer(b0, b1)
            for h0 in range(H):
                for h1 in range(H):
                    if W[h0, h1] != 0.:
                        rows.append(index(0, h0, k0))
                        cols.append(index(1, h1, k1))
                        vals.append(W[h0, h1])
        A = coo_matrix((vals, (rows, cols)), shape=(n0, n1)).tocsr()

        def constraints(s):
            r, c, v = [], [], []
            row = 0
            for h in range(H):
                r.append(row); c.append(index(s, h, ())); v.append(1.)
                row += 1
                for n in infosets[s]:
                    r.append(row); c.append(index(s, h, last[n][s])); v.append(-1.)
                    for a in range(len(tree.children[n])):
                        r.append(row); c.append(index(s, h, (n, a))); v.append(1.)
                    row += 1
            rhs = np.zeros(row)
            rhs[[k * (1 + len(infosets[s])) for k in range(H)]] = 1.
            return coo_matrix((v, (r, c)), shape=(row, H * len(seqs[s]))).tocsr(), rhs

        E, e = constraints(0)
        F, f = constraints(1)
        # player 0: max f.z  s.t.  F^T z - A^T x <= 0, E x = e, x >= 0
        nz = F.shape[0]
        res0 = linprog(np.concatenate([np.zeros(n0), -f]),
                       A_ub=hstack([-A.T, F.T]).tocsr(), b_ub=np.zeros(n1),
                       A_eq=hstack([E, coo_matrix((E.shape[0], nz))]).tocsr(), b_eq=e,
                       bounds=[(0, None)] * n0 + [(None, None)] * nz, method='highs')
        # player 1: min e.w  s.t.  A y - E^T w <= 0, F y = f, y >= 0
        nw = E.shape[0]
        res1 = linprog(np.concatenate([np.zeros(n1), e]),
                       A_ub=hstack([A, -E.T]).tocsr(), b_ub=np.zeros(n0),
                       A_eq=hstack([F, coo_matrix((F.shape[0], nw))]).tocsr(), b_eq=f,
                       bounds=[(0, None)] * n1 + [(None, None)] * nw, method='highs')
        if res0.status != 0 or res1.status != 0:
            raise RuntimeError(f'leaf LP failed: {res0.message} / {res1.message}')
        plans = (res0.x[:n0], res1.x[:n1])
        profile = {}
        for s in (0, 1):
            for n in infosets[s]:
                k = len(tree.children[n])
                sigma = np.empty((H, k))
                for h in range(H):
                    parent = plans[s][index(s, h, last[n][s])]
                    x = np.array([max(0., plans[s][index(s, h, (n, a))]) for a in range(k)])
                    sigma[h] = x / x.sum() if parent > 1e-12 and x.sum() > 0. else 1. / k
                profile[n] = sigma
        return sub, profile, -res0.fun, res1.fun

    def __call__(self, node, r0, r1):
        """Counterfactual leaf values (v0, v1) and the per-type masks (M_0(h) == 0, M_1(h) == 0)."""
        self.calls += 1
        m0, m1 = r0.sum(), r1.sum()
        C = self.tree.chance
        # per-type rival mass M_0(h) = sum_o C[h, o] r1[o] and M_1(h) = sum_o C[o, h] r0[o]; masked where zero
        masked = (C @ r1 <= 0., C.T @ r0 <= 0.)
        H = self.tree.hands
        if m0 <= 0. and m1 <= 0.:
            return np.zeros(H), np.zeros(H), masked
        b0 = r0 / m0 if m0 > 0. else np.full(H, 1. / H)
        b1 = r1 / m1 if m1 > 0. else np.full(H, 1. / H)
        sub, profile, _, _ = self.solve(node, b0, b1)
        out = []
        for s, mass in ((0, m1), (1, m0)):
            if mass <= 0.:
                out.append(np.zeros(H))
                continue
            belief = np.stack([b0, b1])
            v, _ = traverse(sub, reaches(sub, belief, profile), profile, s, mode='br')
            out.append(mass * v[node])
        return out[0], out[1], masked


# ---------------------------------------------------------------- solver

@dataclass
class SolverRecord:
    played_digest: list = field(default_factory=list)       # digest of the profile each half-step evaluated
    root_values: list = field(default_factory=list)         # (seat, v[root]) per half-step


class Solver:
    """Alternating CFR-D on a subgame.  Half-step j (1-based) updates seat (j - 1) % 2."""

    def __init__(self, sub, ranges, schedule='lcfr-upstream', oracle=None, regret_mass=.1, keep_profiles=True,
                 terminal='exact'):
        self.terminal = terminal
        self.sub, self.tree = sub, sub.tree
        self.ranges = np.asarray(ranges, dtype=float)
        self.schedule = schedule
        self.oracle = oracle
        self.t = 0
        self.steps = [0, 0]
        self.sigma = uniform_profile(sub)
        self.record = SolverRecord()
        self.mean = [np.zeros(self.tree.hands), np.zeros(self.tree.hands)]
        if schedule == 'lcfr-upstream':
            self.regret = {n: np.zeros_like(p) for n, p in self.sigma.items()}
            reach = reaches(sub, self.ranges, self.sigma)
            # sum_strategies starts as the reach-weighted uniform strategy (subgame_solving.cc:517-518)
            self.total = {n: reach[n][self.tree.actor[n]][:, None] * p for n, p in self.sigma.items()}
        else:
            self.spec = SCHEDULES[schedule]
            self.regret = {n: regret_mass * p for n, p in self.sigma.items()}
            self.total = {n: np.zeros_like(p) for n, p in self.sigma.items()}
        self.keep_profiles = keep_profiles
        self.profiles = [self.snapshot()]

    def snapshot(self):
        return {n: p.copy() for n, p in self.sigma.items()}

    def leaf_values(self, reach, seat):
        out = {}
        for n in self.sub.leaves:
            v0, v1, _ = self.oracle(n, reach[n][0], reach[n][1])
            out[n] = v0 if seat == 0 else v1
        return out

    def evaluate(self, seat):
        reach = reaches(self.sub, self.ranges, self.sigma)
        self.record.played_digest.append(digest(self.sigma))
        leaves = self.leaf_values(reach, seat) if self.sub.leaves else None
        v, q = traverse(self.sub, reach, self.sigma, seat, leaves, terminal=self.terminal)
        self.record.root_values.append((seat, v[self.sub.root].copy()))
        return reach, v, q

    def half_step(self):
        seat = self.t % 2
        reach, v, q = self.evaluate(seat)
        n_steps = self.steps[seat]
        root = v[self.sub.root]
        # linear running mean, alpha = 2 / (n + 2) (subgame_solving.cc:579-588)
        self.mean[seat] = self.mean[seat] + (root - self.mean[seat]) * (2. / (n_steps + 2))
        mine = [n for n in self.sub.decisions if self.tree.actor[n] == seat]
        if self.schedule == 'lcfr-upstream':
            for n in mine:
                self.regret[n] += q[n]               # two separate accumulations, as upstream (:556-563)
                self.regret[n] -= v[n][:, None]
                p = np.maximum(self.regret[n], REGRET_FLOOR)
                self.sigma[n] = p / ordered_sum(list(p.T))[:, None]
            new = reaches(self.sub, self.ranges, self.sigma)
            factor = (n_steps + 1) / (n_steps + 2)
            for n in mine:
                self.regret[n] *= factor
                self.total[n] = self.total[n] * factor + new[n][seat][:, None] * self.sigma[n]
        else:
            self.apply_schedule(mine, seat, reach, v, q)
        self.steps[seat] += 1
        self.t += 1
        if self.keep_profiles:
            self.profiles.append(self.snapshot())

    def apply_schedule(self, mine, seat, reach, v, q):
        """cfr_optimizer.apply_seat with round clock k = ceil(t / 2) for both seats."""
        s = self.spec
        k = self.t // 2 + 1
        fade = ((k - 1.) / k) ** s.gamma
        positive = 1. if s.kind == 0 else discount(k - 1, s.alpha, s.damping)
        negative = discount(k - 1, s.beta, 1.) if s.kind == 1 else positive
        predicted = discount(k, s.alpha, s.damping) if s.kind == 3 else 1.
        for n in mine:
            p, r = self.sigma[n], self.regret[n]
            self.total[n] = fade * self.total[n] + p * reach[n][seat][:, None]
            gain = q[n] - (p * q[n]).sum(axis=1, keepdims=True)
            running = np.where(r >= 0., positive, negative) * r + gain
            r = running if s.kind == 1 else np.maximum(0., running)
            if s.kind == 3:
                running = predicted * r + gain
            new = np.maximum(0., running)
            mass = new.sum(axis=1, keepdims=True)
            self.regret[n] = r
            self.sigma[n] = np.where(mass > 0., new / np.where(mass > 0., mass, 1.), 1. / new.shape[1])

    def run(self, T):
        for _ in range(T):
            self.half_step()
        return self

    def average(self):
        out = {}
        for n, s in self.total.items():
            m = ordered_sum(list(s.T))[:, None]
            out[n] = np.where(m > 0., s / np.where(m > 0., m, 1.), 1. / s.shape[1])
        return out

    def profile(self, t):
        """Profile after t half-steps, 0 <= t <= T (t = T was never evaluated)."""
        return self.profiles[t]

    def played(self, t):
        """The profile half-step t + 1 evaluated, 0 <= t < T."""
        if not 0 <= t < self.t:
            raise IndexError('played(t) is defined for 0 <= t < T only')
        return self.profiles[t]

    def value_target(self, weights='linear'):
        """Weighted mean of played root values per seat; 'linear' is upstream's 2/(n+2) running mean."""
        out = []
        for seat in (0, 1):
            vals = [v for s, v in self.record.root_values if s == seat]
            w = np.arange(1, len(vals) + 1, dtype=float) if weights == 'linear' else np.ones(len(vals))
            out.append(np.tensordot(w, np.asarray(vals), axes=1) / w.sum())
        return out


# ---------------------------------------------------------------- iteration samplers

class IterationSampler:
    """'upstream_inclusive': t ~ U{0..T} (recursive_solving.cc:168-169, parity);
    'played_only': t ~ U{0..T-1} (research control);
    'linear_even': upstream eval, t = i over even i < T with weight i/2 + 1."""

    def __init__(self, name):
        if name not in ('upstream_inclusive', 'played_only', 'linear_even'):
            raise ValueError(name)
        self.name = name

    def weights(self, T):
        if self.name == 'upstream_inclusive':
            w = np.ones(T + 1)
        elif self.name == 'played_only':
            w = np.r_[np.ones(T), 0.]
        else:
            w = np.zeros(T + 1)
            w[0:T:2] = np.arange(0, T, 2) / 2 + 1
        return w / w.sum()

    def draw(self, T, rng):
        return int(rng.choice(T + 1, p=self.weights(T)))
