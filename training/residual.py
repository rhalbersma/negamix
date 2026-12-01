"""Safe residual refinement of a frozen blueprint's root policy.

SPDX-License-Identifier: BSL-1.0.

Loss convention as in pinned_root.py: phi(p) is the opponent's best attainable
payoff once the resolving seat's root rows are pinned to p and all later play
is optimal; Delta(p) = phi(p) - phi*. F(x) is the opponent's best-response
payoff against a complete strategy x of the seat, so F(x) >= phi(x[root]).

Contents:

* Generators: candidate streams started from the blueprint. Warm CFR+/DCFR
  (regret pseudomass), statistics-preserving CFR (the blueprint enters the
  optimizer as a prior with an iteration count and an averaging weight), and
  behavioral magnetic mirror descent with the blueprint as a fixed or moving
  magnet.
* Safe subgame resolving: Resolve and Maxmargin gadgets (Burch et al. 2014;
  Brown and Sandholm 2017) for the subgames below the root decision, with exact
  margin checks of the resolved strategy in the original game.
* Complete-strategy versus pinned-root safety: the depth-limited root re-solve
  against the frozen blueprint continuation.
* Deployment rules for the three questions of docs/residual-refinement.md:
  strict certified replacement, anchored tolerance, a signed slack ledger,
  absolute tolerance, chord (trust-region) mixtures and rowwise assembly.
* Fixtures: exact Nash controls, injected rare root errors, per-type losses.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from numba import njit

from generic_neural_tree import Node, best_responses, compile_tree, forward
import negamix_nested as nn
from pinned_root import behavior, pin_game, root_rows, security_lp
from root_decision import Stream


# ------------------------------------------------------------- primitives

@njit
def cf_values(tree, p, seat):
    """Reach-weighted counterfactual action values of `seat` (own perspective) and infoset cf reach."""
    children, owners, info, chance, payoff, _, _, _, counts, _, width = tree
    n = len(owners)
    reach = np.ones(n)
    for h in range(n):
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            reach[c] = reach[h]*(p[info[h], a] if owners[h] == 1-seat else 1.)
    values = np.zeros(n)
    q = np.zeros((len(counts), width))
    cfr = np.zeros(len(counts))
    for h in range(n-1, -1, -1):
        if owners[h] == -1:
            values[h] = payoff[h]
            continue
        total = 0.
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            if owners[h] == -2:
                total += chance[c]/chance[h]*values[c]
            else:
                total += p[info[h], a]*values[c]
                if owners[h] == seat:
                    q[info[h], a] += (1-2*seat)*chance[h]*reach[h]*values[c]
        if owners[h] == seat:
            cfr[info[h]] += chance[h]*reach[h]
        values[h] = total
    return q, cfr


@njit
def counterfactual_br(p, tree, seat):
    """Per-infoset counterfactual best-response values of `seat` against the other seat in p.

    Returns (value, mass): value[I] is reach-weighted (chance times the other
    seat's reach), mass[I] the matching normaliser, so value/mass is the
    conditional best-response value at I in `seat`'s own payoff.
    """
    _, owners, info, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    weighted = np.zeros((len(counts), width))
    mass = np.zeros(len(counts))
    for h in range(len(owners)):
        if owners[h] == seat:
            mass[info[h]] += chance[h]*reach[h, 1-seat]
        if owners[h] != -1:
            continue
        i, a = seq[seat, h]
        if i >= 0:
            weighted[i, a] += (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
    value = np.zeros(len(counts))
    for i in range(len(counts)-1, -1, -1):
        if seats[i] != seat:
            continue
        v = np.max(weighted[i, :counts[i]])
        value[i] = v
        j, a = parent[i]
        if j >= 0:
            weighted[j, a] += v
    return value, mass


def opponent_value(game, profile, seat=0):
    return float(best_responses(profile, game.data)[1-seat])


def nash_profile(game):
    """Exact equilibrium profile from the two sequence-form LPs (uniform off-path)."""
    width, counts = game.data[-1], game.counts
    out = np.zeros((len(counts), width))
    for i in range(len(counts)):
        out[i, :counts[i]] = 1./counts[i]
    for seat in (0, 1):
        out = behavior(game, seat, security_lp(game, seat).plan, out)
    return out


def phi(game, rows, p, seat=0):
    """Exact phi of pinning `rows` of `seat` to profile p (LP oracle)."""
    return security_lp(pin_game(game, seat, rows, p).game, seat).value


def type_losses(game, p, star, seat=0, rows=None, mode='marginal'):
    """Per-private-type root losses (one LP per root row).

    mode 'alone': Delta of pinning only row i to p, all other rows optimal.
    mode 'marginal': phi(p) - phi(p with row i freed): what repairing row i
    alone, keeping the other rows of p, would recover. Neither is additive:
    other rows can compensate an error ('alone' may be 0 while Delta > 0).
    """
    rows = root_rows(game, seat) if rows is None else rows
    if mode == 'alone':
        return np.array([phi(game, [r], p, seat) - star for r in rows])
    full = phi(game, rows, p, seat)
    return np.array([full - phi(game, [s for s in rows if s != r], p, seat) if len(rows) > 1 else full - star
                     for r in rows])


def root_ancestor(game, seat, rows):
    """Root row index (into `rows`) above each infoset of the seat; -1 if none."""
    parents, seats = game.data[7], game.seats
    pos = {int(r): k for k, r in enumerate(rows)}
    top = np.full(len(seats), -1, dtype=np.int64)
    for i in range(len(seats)):
        if seats[i] != seat:
            continue
        j = parents[i][0]
        top[i] = pos.get(int(i), -1) if j < 0 else top[j]
    return top


def assemble(top, base, other, chosen):
    """Seat profile taking the subtrees of the chosen root rows from `other` and the rest from `base`.

    Valid because the seat's treeplex is a product over its root rows: the
    result is a complete strategy whose root rows are base/other row by row.
    """
    out = base.copy()
    mask = np.isin(top, np.asarray(list(chosen), dtype=np.int64))
    out[mask] = other[mask]
    return out


def mix(game, seat, p0, p1, t):
    """Realization-space mixture (1-t) x0 + t x1 of the seat's strategies, as a behavior profile."""
    args = (game.seats, game.data[7], game.counts, game.data[-1], seat)
    x = (1.-t)*nn.realization(p0, *args) + t*nn.realization(p1, *args)
    return behavior(game, seat, x, p0 if t < .5 else p1)


# --------------------------------------------------------------- fixtures

def worst_actions(game, star, seat=0, rows=None):
    """Delta of each pure root action of each root row (other rows optimal)."""
    rows = root_rows(game, seat) if rows is None else rows
    width = game.data[-1]
    table = np.full((len(rows), width), np.nan)
    for k, r in enumerate(rows):
        for a in range(game.counts[r]):
            p = np.zeros((len(game.counts), width))
            p[r, a] = 1.
            table[k, a] = phi(game, [r], p, seat) - star
    return table


def corrupt(blueprint, rows, table, kind, mass=.05, which=None):
    """Inject a root error at the row whose worst pure action is costliest.

    kind 'flip': that row becomes its worst pure action (a blunder);
    kind 'leak': `mass` of that row moves to its worst action (a rare error).
    """
    k = int(np.nanargmax(np.nanmax(table, axis=1))) if which is None else which
    a = int(np.nanargmax(table[k]))
    out = blueprint.copy()
    r = rows[k]
    e = np.zeros_like(out[r])
    e[a] = 1.
    out[r] = e if kind == 'flip' else (1.-mass)*out[r] + mass*e
    return out, k, a


# ------------------------------------------------------------- generators

class CFRGen:
    """Full-depth CFR+/DCFR started from the blueprint.

    seed='pseudo': regret pseudomass .1 times the blueprint, fresh averages
    (the PR #37 warm start). seed='prior': the blueprint enters as the state of
    an optimizer that has already run `prior` iterations: row step counters
    start at `prior`, the average holds the blueprint with the matching
    linear (CFR+) or quadratic (DCFR) cumulative weight times its own reach,
    and regrets are the blueprint scaled by sqrt(prior) times the payoff range
    times the row's counterfactual reach. seed='cold': uniform start.
    """

    def __init__(self, game, blueprint, optimizer='cfr+', seed='pseudo', prior=64):
        self.game, self.optimizer = game, optimizer
        self.stream = Stream(game, blueprint, optimizer)
        if seed == 'cold':
            self.stream.start = blueprint.copy()
            self.cold = True
        if seed == 'prior':
            st = nn.LocalState.empty(blueprint.shape)
            live = self.stream.layout.live
            parents = game.data[7]
            mass = np.ones(len(game.counts))
            for i in live:
                j, a = parents[i]
                mass[i] = mass[j]*blueprint[j, a] if j >= 0 else 1.
            weight = prior*(prior+1)/2 if optimizer == 'cfr+' else prior*(prior+1)*(2*prior+1)/6
            scale = np.sqrt(prior)*float(np.max(np.abs(game.data[4])))
            cfr = np.zeros(len(game.counts))
            for s in (0, 1):
                _, c = cf_values(game.data, blueprint, s)
                cfr[game.seats == s] = c[game.seats == s]
            st.rowsteps[live] = prior
            st.weights[live] = weight*mass[live]
            st.average[live] = st.weights[live, None]*blueprint[live]
            st.regrets[live] = scale*np.maximum(cfr[live, None], 1e-9)*blueprint[live]   # floor keeps zero-reach rows
            self.stream.state = st
        self.seed = seed

    @property
    def visits(self):
        return self.stream.visits

    def run(self, iterations):
        if self.seed == 'cold' and self.stream.state is None:
            cur, avg, self.stream.state = nn.local_optimize(
                self.game, self.stream.layout, self.stream.start, self.stream.fixed, iterations,
                self.optimizer == 'dcfr', False, None)
            self.stream.current, self.stream.average = cur, avg
            self.stream.chunks += 1
            work = 2*iterations*len(self.stream.layout.nodes)
            self.stream.visits += work
            return work
        return self.stream.run(iterations)

    @property
    def witness(self):
        return self.stream.average


class MMDGen:
    """Behavioral magnetic mirror descent (Sokota et al. 2023) with a blueprint magnet.

    Per information set, alternating seats:
        pi <- normalize[(pi * rho^(alpha eta) * exp(eta Q))^(1/(1+alpha eta))],
    with Q the conditional counterfactual action values. magnet='blueprint'
    keeps rho at the (smoothed) blueprint: a KL-regularised, blueprint-relative
    objective whose fixed point is a regularised equilibrium, not Nash.
    magnet='moving' resets rho to the current iterate every `period`
    iterations (a proximal-point scheme). The witness is the last iterate.
    eta is in units of the payoff range.
    """

    def __init__(self, game, blueprint, eta=.5, alpha=.1, magnet='blueprint', period=16, smooth=1e-2):
        self.game = game
        counts = game.counts
        self.mask = np.zeros(blueprint.shape, dtype=bool)
        for i in range(len(counts)):
            self.mask[i, :counts[i]] = True
        uniform = np.where(self.mask, 1./counts[:, None], 0.)
        self.rho = (1.-smooth)*blueprint + smooth*uniform
        p = np.where(self.mask, np.maximum(blueprint, 1e-12), 0.)
        self.p = p/p.sum(axis=1, keepdims=True)
        self.eta = eta/float(np.max(np.abs(game.data[4])))
        self.alpha, self.magnet, self.period, self.smooth = alpha, magnet, period, smooth
        self.uniform = uniform
        self.t = 0
        self.visits = 0

    def run(self, iterations):
        g, eta, alpha = self.game, self.eta, self.alpha
        for _ in range(iterations):
            for seat in (0, 1):
                q, cfr = cf_values(g.data, self.p, seat)
                rows = np.flatnonzero((g.seats == seat) & (cfr > 0.))
                Q = q[rows]/cfr[rows, None]
                with np.errstate(divide='ignore'):
                    logit = (np.log(self.p[rows]) + alpha*eta*np.log(self.rho[rows]) + eta*Q)/(1.+alpha*eta)
                logit = np.where(self.mask[rows], logit, -np.inf)
                logit -= logit.max(axis=1, keepdims=True)
                w = np.exp(logit)
                self.p[rows] = w/w.sum(axis=1, keepdims=True)
            self.t += 1
            if self.magnet == 'moving' and self.t % self.period == 0:
                self.rho = (1.-self.smooth)*self.p + self.smooth*self.uniform
        work = 2*iterations*len(g.data[1])
        self.visits += work
        return work

    @property
    def witness(self):
        return self.p


def generator(game, blueprint, name):
    """Named generator configurations used by the experiments."""
    if name in ('cfr+', 'dcfr'):
        return CFRGen(game, blueprint, name)
    if name in ('cfr+-prior', 'dcfr-prior'):
        return CFRGen(game, blueprint, name.split('-')[0], 'prior')
    if name == 'cfr+-cold':
        return CFRGen(game, blueprint, 'cfr+', 'cold')
    if name == 'mmd-blueprint':
        return MMDGen(game, blueprint, magnet='blueprint')
    if name == 'mmd-moving':
        return MMDGen(game, blueprint, magnet='moving')
    raise ValueError(name)


# ------------------------------------------------- safe subgame resolving

def subgames(game, seat=0):
    """Closed regions directly below the seat's root decision (depth-1 children of the root region)."""
    topo = nn.Topology.of(game)
    lay = nn.region_layout(game, topo, nn.close_region(game, topo, [0]), 1)
    return lay.children


@dataclass
class Gadget:
    game: object            # compiled gadget tree
    kind: str
    tops: np.ndarray        # opponent top infosets (source indices) with positive reach
    alt: np.ndarray         # alternative (normalised) opponent values at the tops
    to_source: np.ndarray   # gadget infoset -> source infoset (-1 for gadget nodes)
    seat: int


def resolve_gadget(game, region, blueprint, kind='resolve', seat=0, alt=None):
    """Resolve or Maxmargin gadget for one subgame with the trunk frozen at the blueprint.

    The opponent's alternatives default to its counterfactual best-response
    values against the blueprint (safe resolving). Every region root must be
    an opponent decision; the gadget keeps the seat's information sets by key.
    """
    children, owners, info, chance, payoff = game.data[:5]
    opp = 1-seat
    roots = [int(h) for h in region.roots]
    if any(owners[h] != opp for h in roots):
        raise ValueError('gadget construction needs opponent decisions at the region roots')
    reach = forward(blueprint, game.data)
    value, mass = counterfactual_br(blueprint, game.data, opp)
    weight = {h: chance[h]*reach[h, seat] for h in roots}
    tops = sorted({int(info[h]) for h in roots if weight[h] > 0.})
    if not tops:
        return None                                   # unreachable under the blueprint trunk
    alt_values = {i: value[i]/mass[i] for i in tops} if alt is None else dict(zip(tops, alt))

    def build(h, shift):
        actor = owners[h]
        cs = children[h][children[h] >= 0]
        if actor == -1:
            return Node(-1, payoff=float(payoff[h]) - shift)
        if actor == -2:
            return Node(-2, tuple((float(chance[c]/chance[h]), build(c, shift)) for c in cs))
        obs, channel = game.groups[info[h]]
        return Node(int(actor), tuple((1., build(c, shift)) for c in cs), info=int(info[h]),
                    observation=int(obs), channel=int(channel))

    def norm(ws):
        w = np.asarray(ws, dtype=float)
        w = w/w.sum()
        w[int(np.argmax(w))] += 1.-w.sum()
        return w

    base = int(np.max(game.groups[:, 1])) + 1
    # Payoffs are stored for seat 0. Resolve: the opponent's 'terminate' leaf pays it alt(I).
    # Maxmargin: every opponent payoff below top infoset I is reduced by alt(I).
    if kind == 'resolve':
        live = [h for h in roots if weight[h] > 0.]
        w = norm([weight[h] for h in live])
        edges = []
        for wi, h in zip(w, live):
            i = int(info[h])
            obs = int(game.groups[i][0])
            stop = Node(-1, payoff=float(-alt_values[i]) if opp == 1 else float(alt_values[i]))
            edges.append((float(wi), Node(opp, ((1., stop), (1., build(h, 0.))), info=('gadget', i),
                                          observation=obs, channel=base+i)))
        root = Node(-2, tuple(edges))
    elif kind == 'maxmargin':
        branches = []
        for i in tops:
            members = [h for h in roots if int(info[h]) == i and weight[h] > 0.]
            w = norm([weight[h] for h in members])
            shift = alt_values[i] if opp == 1 else -alt_values[i]   # seat-0 payoff + opponent's alt
            branches.append((1., Node(-2, tuple((float(wi), build(h, -shift)) for wi, h in zip(w, members)))))
        root = Node(opp, tuple(branches), info=('gadget', -1), observation=0, channel=base+len(game.counts))
    else:
        raise ValueError(kind)
    tree = compile_tree(root, game.observations, 1.)
    key = {(int(o), int(c)): i for i, (o, c) in enumerate(game.groups)}
    to_source = np.array([key.get((int(o), int(c)), -1) for o, c in tree.groups], dtype=np.int64)
    return Gadget(tree, kind, np.array(tops, dtype=np.int64), np.array([alt_values[i] for i in tops]),
                  to_source, seat)


def gadget_strategy(gadget, q, blueprint):
    """Write the seat's gadget strategy into the blueprint (the subgame's seat rows only)."""
    out = blueprint.copy()
    g = gadget.game
    rows = np.flatnonzero((g.seats == gadget.seat) & (gadget.to_source >= 0))
    w = min(q.shape[1], out.shape[1])
    out[gadget.to_source[rows], :w] = q[rows, :w]
    return out


def margins(game, gadget, profile):
    """Normalised safety margins alt(I) - CBV_profile(I) at the gadget's top infosets."""
    value, mass = counterfactual_br(profile, game.data, 1-gadget.seat)
    t = gadget.tops
    return gadget.alt - value[t]/mass[t]


def solve_gadget(game, gadget, blueprint, iterations, optimizer='cfr+'):
    """Run CFR on the gadget; return the margin trace of the average at powers of two."""
    g = gadget.game
    start = np.zeros((len(g.counts), g.data[-1]))
    for i in range(len(g.counts)):
        start[i, :g.counts[i]] = 1./g.counts[i]
    rows = np.flatnonzero(gadget.to_source >= 0)
    w = min(g.data[-1], blueprint.shape[1])
    start[rows, :w] = blueprint[gadget.to_source[rows], :w]
    stream = Stream(g, start, optimizer)
    trace, done, mark = [], 0, 1
    while done < iterations:
        stream.run(mark-done)
        done = mark
        prof = gadget_strategy(gadget, stream.average, blueprint)
        m = margins(game, gadget, prof)
        trace.append(dict(iterations=done, min_margin=float(m.min()), violated=int((m < -1e-12).sum()),
                          F=opponent_value(game, prof, gadget.seat)))
        mark *= 2
    return trace, gadget_strategy(gadget, stream.average, blueprint)


def frozen_root_resolve(game, blueprint, seat=0):
    """Root re-solve with the seat's continuation pinned to the blueprint (complete-strategy safe).

    Returns the root policy p_F = argmin_p F(p, blueprint continuation) and the
    complete value F at p_F; F(p_F) <= F(blueprint) by feasibility.
    """
    rows = root_rows(game, seat)
    below = np.flatnonzero((game.seats == seat) & ~np.isin(np.arange(len(game.counts)), rows))
    frozen = pin_game(game, seat, below, blueprint)
    o = security_lp(frozen.game, seat)
    lowered = behavior(frozen.game, seat, o.plan, frozen.lower(blueprint))
    p = blueprint.copy()
    p[rows] = lowered[frozen.from_source[rows]]
    return p, o.value


# ------------------------------------------------------- deployment rules

@dataclass
class Point:
    work: int
    seconds: float
    deployed: np.ndarray
    candidate: np.ndarray
    kind: str
    upper: float                 # certified upper bound on Delta(deployed)
    u_deployed: float
    l_anchor: float
    l_star: float
    ledger: float
    anchors: int
    work_split: dict = field(default_factory=dict)
    type_upper: list = None


class Residual:
    """Anytime deployment of residual corrections with tolerance-based certification.

    Streams (work shares in `weights`, chosen by smallest work/weight):
      'G'  a generator on the full game (CFR+/DCFR/MMD); proposes its root, and
           gives l* <= phi* from its opponent. Full-depth CFR keeps the
           asymptotic guarantee (Proposition T3).
      'P'  persistent CFR on the anchor's pinned game; tightens l_a <= phi(a)
           and improves the anchor's witness continuation.
      'B'  root cutting planes against the anchor witness's continuation
           (BundleGen); rebased when that continuation improves.
    rule:
      'raw'       deploy the G root (uncertified baseline)
      'strict'    anchor <- pi iff u_pi < l_a (Q2); deploy the anchor
      'anchored'  strict, and deploy admissible pi with u_pi <= l_a + eps (Q3)
      'absolute'  strict, and deploy admissible pi with u_pi <= l* + eps (Q1 for pi)
      'union'     anchored or absolute admission (the proposed rule)
      'ledger'    a tolerated pi becomes the anchor; signed charges u_pi - l_prev
                  must keep the running sum <= eps
    Candidates pi: the G root, the B root, rowwise assemblies of G with the
    anchor (rowwise=True) and chord mixtures toward the best non-admissible
    candidate (trust=True). Among admissible candidates (and the anchor) the
    smallest certified upper bound is deployed.
    """

    RULES = ('raw', 'strict', 'anchored', 'absolute', 'union', 'ledger')

    BUCKETS = ('G', 'B', 'P', 'pin', 'cert_candidate', 'cert_lower', 'derived', 'types', 'eval')
    GENERATION = ('G', 'B')

    def __init__(self, game, blueprint, gen, rule='union', eps=1e-3, weights=None, seat=0, rowwise=True,
                 trust=True, optimizer='cfr+', tol=1e-12, type_tol=None, trace=False, rowwise_cap=3):
        if rule not in self.RULES:
            raise ValueError(rule)
        self.game, self.seat, self.rule, self.eps = game, seat, rule, eps
        self.gen = gen
        self.weights = dict(weights or ({'G': 1.} if rule == 'raw' else {'G': .5, 'P': .5}))
        if gen is None:
            self.weights.pop('G', None)
        self.rowwise = rowwise and rule != 'raw' and gen is not None
        self.rowwise_cap = rowwise_cap
        self.trust = trust and rule in ('anchored', 'absolute', 'union')
        self.optimizer, self.tol = optimizer, tol
        self.n = len(game.data[1])
        self.rows = root_rows(game, seat)
        self.top = root_ancestor(game, seat, self.rows)
        self.blueprint = blueprint.copy()
        # Work buckets. Generation: G (full-game generator), B (root bundle; its best responses
        # generate cuts and certify points at once). Certification: P (anchor pinned stream),
        # pin (pinned-game construction), cert_candidate (F of proposed witnesses), cert_lower
        # (opponent witnesses for l* and l_a), derived (rowwise and chord candidates), types
        # (per-type bounds). eval: the raw baseline's own readout.
        self.work = {b: 0 for b in self.BUCKETS}
        self.cache = {}
        self.type_tol = type_tol if rule not in ('raw',) else None
        self.type_games, self.type_lower = {}, {}
        chance, owners, info = game.data[3], game.data[1], game.data[2]
        self.prior = np.array([chance[(owners == seat) & (info == r)].sum() for r in self.rows])
        self.types_deployed = None
        self.trace = [] if trace else None
        self.admitted = 0
        self.started = perf_counter()
        self.l_star, self.u_star = -np.inf, np.inf
        self.ledger = 0.
        self.anchors = 0
        self.u_candidate = np.inf
        self.bundle = None
        self._br_full(blueprint, 'cert_lower')
        self._anchor(blueprint, None)
        self.deployed, self.u_deployed, self.kind = self.anchor.copy(), self.u_anchor, 'anchor'
        self.candidate = (gen.witness if gen is not None else blueprint)[self.rows].copy()
        self.points = []

    # ----------------------------------------------------------- bounds
    def total(self):
        return sum(self.work.values())

    def _br(self, game, profile, tag, bucket):
        key = (tag, nn.digest(profile))
        if key not in self.cache:
            self.cache[key] = best_responses(profile, game.data)
            self.work[bucket] += 2*len(game.data[1])
        return self.cache[key]

    def _br_full(self, profile, bucket='cert_candidate'):
        """F(profile), plus the opponent part of profile as a witness for l*."""
        r = self._br(self.game, profile, 'G', bucket)
        self.l_star = max(self.l_star, -float(r[self.seat]))
        self.u_star = min(self.u_star, float(r[1-self.seat]))
        return float(r[1-self.seat])

    def _probs(self, root):
        p = self.blueprint.copy()
        p[self.rows] = root
        return p

    def _anchor(self, witness, old):
        """Make witness[rows] the anchor; its pinned stream is warm-started by key."""
        self.anchor = witness[self.rows].copy()
        self.anchor_witness = witness.copy()
        self.u_anchor = self._br_full(witness)
        self.pinned = pin_game(self.game, self.seat, self.rows, self._probs(self.anchor))
        self.work['pin'] += self.n
        start = self.pinned.lower(witness)
        prev = getattr(self, 'P', None)
        self.P = Stream(self.pinned.game, start, self.optimizer)
        if prev is not None and prev.state is not None and old is not None:
            st = nn.LocalState.empty(start.shape)
            src = old.from_source[self.pinned.to_source]
            ok = src >= 0
            for name in ('regrets', 'average', 'weights', 'rowsteps'):
                getattr(st, name)[ok] = getattr(prev.state, name)[src[ok]]
            self.P.state = st
        self.l_anchor = -np.inf
        self._lower_anchor(witness)
        if 'B' in self.weights:
            if self.bundle is None:
                self.bundle = BundleGen(self.game, witness, self.seat)
            else:
                self.bundle.rebase(witness)
            self.work['B'] += 3*self.n
            self.bundle_base = self.u_anchor

    def _lower_anchor(self, *profiles):
        """Tighten l_a from opponent witnesses lowered into the anchor's pinned game."""
        tag = ('P', self.anchor.tobytes())
        for prof in profiles:
            r = self._br(self.pinned.game, self.pinned.lower(prof), tag, 'cert_lower')
            self.l_anchor = max(self.l_anchor, -float(r[self.seat]))

    def _observe(self):
        if self.gen is not None:
            gw = self.gen.witness
            self.u_candidate = self._br_full(gw, 'eval' if self.rule == 'raw' else 'cert_candidate')
            if self.rule not in ('raw',):
                self._lower_anchor(gw)
        if self.rule == 'raw':
            return
        if self.P.state is not None:
            r = self._br(self.pinned.game, self.P.average, ('P', self.anchor.tobytes()), 'cert_lower')
            self.l_anchor = max(self.l_anchor, -float(r[self.seat]))
            self._br_full(self.pinned.lift(self.P.average, self.anchor_witness), 'cert_lower')   # witness for l*
            if float(r[1-self.seat]) < self.u_anchor:
                self.u_anchor = float(r[1-self.seat])
                self.anchor_witness = self.pinned.lift(self.P.average, self.anchor_witness)

    # ------------------------------------------------------- candidates
    def _candidates(self):
        """(upper F, witness, kind) for every certified-evaluable candidate."""
        out = []
        if self.bundle is not None:
            out.append((self.bundle.best[0], self.bundle.witness, 'bundle'))
        if self.gen is None:
            return out
        gw = self.gen.witness
        out.append((self.u_candidate, gw, 'candidate'))
        if self.rowwise and len(self.rows) > 1:
            shift = [(np.abs(gw[r] - self.anchor_witness[r]).sum(), k) for k, r in enumerate(self.rows)]
            # At most `rowwise_cap` single-type assemblies per decision (largest root shifts first):
            # each costs a best response, which dominates the work with many private types.
            diff = [k for d, k in sorted(shift, reverse=True)[:self.rowwise_cap] if d > 1e-9]
            solo = []
            for k in diff:
                w = assemble(self.top, self.anchor_witness, gw, [k])
                u = self._br_full(w, 'derived')
                solo.append((u, k))
                out.append((u, w, 'rowwise'))
            solo.sort()
            good = [k for u, k in solo if u < self.u_anchor]
            for m in range(2, len(good)+1):
                w = assemble(self.top, self.anchor_witness, gw, good[:m])
                out.append((self._br_full(w, 'derived'), w, 'rowwise'))
        return out

    def _retained(self):
        """The currently deployed witness stays a candidate, so a re-anchoring or a bundle rebase
        cannot drop a tolerated deployment that is still admissible (u_deployed is then nonincreasing
        whenever the limit does not shrink)."""
        w = getattr(self, 'deployed_witness', None)
        if w is None or self.rule in ('raw', 'strict', 'ledger'):
            return []
        return [(self.u_deployed, w, self.kind)]

    def _limit(self):
        """Largest certified F a tolerated deployment may have under the rule."""
        lim = -np.inf
        if self.rule in ('anchored', 'union'):
            lim = max(lim, self.l_anchor + self.eps)
        if self.rule in ('absolute', 'union'):
            lim = max(lim, self.l_star + self.eps)
        return lim

    def _trust(self, best):
        """Chord step from the anchor witness toward a non-admissible candidate, then doubling.

        F(x_t) <= (1-t) u_a + t u_c by convexity of F along realization-space
        segments, so the chord t is certified for free; each doubling costs one
        best response and is kept only if its exact F stays admissible.
        """
        u0, lim = self.u_anchor, self._limit()
        u1, w1, _ = best
        if u0 > lim or u1 <= lim:
            return None
        t = (lim - u0)/(u1 - u0)
        found = None
        for _ in range(3):
            w = mix(self.game, self.seat, self.anchor_witness, w1, min(1., t))
            u = self._br_full(w, 'derived')
            if u > lim:
                break
            found = (u, w, 'trust')
            if t >= 1.:
                break
            t = min(1., 2*t)
        return found

    # ------------------------------------------------------ per-type bounds
    def _opponents(self):
        out = [self.blueprint]
        if self.gen is not None:
            out.append(self.gen.witness)
        if self.P.state is not None:
            out.append(self.pinned.lift(self.P.average, self.anchor_witness))
        return out

    def type_uppers(self, root, u):
        """Certified upper bounds on the marginal per-type losses of a root policy.

        M_i(p) = phi(p) - phi(p with row i freed) <= u - l_{-i}, where u >= phi(p) is
        the candidate's witness value and l_{-i} <= phi(p with row i freed) comes from
        opponent witnesses lowered into the game with every other root row pinned.
        """
        if len(self.rows) == 1:
            return np.array([u - self.l_star])
        out = []
        key0 = root.tobytes()
        for k, r in enumerate(self.rows):
            key = (key0, k)
            if key not in self.type_games:
                if len(self.type_games) > 256:
                    self.type_games.clear()
                others = np.array([s for s in self.rows if s != r], dtype=np.int64)
                self.type_games[key] = pin_game(self.game, self.seat, others, self._probs(root))
                self.work['types'] += self.n
            pg = self.type_games[key]
            l = self.type_lower.get(key, -np.inf)
            for prof in self._opponents():
                rr = self._br(pg.game, pg.lower(prof), ('T', key), 'types')
                l = max(l, -float(rr[self.seat]))
            self.type_lower[key] = l
            out.append(u - l)
        return np.array(out)

    def _type_ok(self, u, w):
        """Per-type guard: every certified type bound stays below max(tau, the anchor's bound)."""
        if self.type_tol is None:
            return True
        ref = self.type_uppers(self.anchor, self.u_anchor)
        mine = self.type_uppers(w[self.rows], u)
        return bool(np.all(mine <= np.maximum(self.type_tol, ref) + 1e-12))

    def _replace(self, u, w):
        old = self.pinned
        self._anchor(w, old)
        self.u_anchor = min(self.u_anchor, u)
        self.anchors += 1

    def decide(self):
        self._observe()
        if self.gen is not None:
            self.candidate = self.gen.witness[self.rows].copy()
        if self.rule == 'raw':
            self.deployed, self.u_deployed, self.kind = self.candidate, self.u_candidate, 'raw'
            return
        cands = self._candidates() + self._retained()
        # Q2: certified strict improvement replaces the anchor (per-type guarded if requested).
        strict = sorted((c for c in cands if c[0] < self.l_anchor - self.tol*max(1., abs(self.l_anchor))),
                        key=lambda c: c[0])
        chosen = next((c for c in strict[:3] if self._type_ok(c[0], c[1])), None)
        if chosen is not None:
            u, w, kind = chosen
            if self.rule == 'ledger':
                self.ledger += u - self.l_anchor
            self._replace(u, w)
            cands = self._candidates() + self._retained()
        if self.rule == 'ledger':
            if cands:
                u, w, kind = min(cands, key=lambda c: c[0])
                charge = u - self.l_anchor
                if not np.allclose(w[self.rows], self.anchor) and self.ledger + charge <= self.eps:
                    self.ledger += charge
                    self._replace(u, w)
            self.deployed, self.u_deployed, self.kind = self.anchor.copy(), self.u_anchor, 'anchor'
            return
        if self.rule == 'strict':
            self.deployed, self.u_deployed, self.kind = self.anchor.copy(), self.u_anchor, 'anchor'
            return
        lim = self._limit()
        admissible = [c for c in cands if c[0] <= lim]
        if not admissible and self.trust and cands:
            t = self._trust(min(cands, key=lambda c: c[0]))
            if t is not None:
                admissible.append(t)
        self.admitted = len(admissible)
        if self.type_tol is not None:
            admissible = [c for c in sorted(admissible, key=lambda c: c[0])[:3] if self._type_ok(c[0], c[1])]
        u, w, kind = min(admissible + [(self.u_anchor, self.anchor_witness, 'anchor')], key=lambda c: c[0])
        self.deployed, self.u_deployed, self.kind = w[self.rows].copy(), u, kind
        self.deployed_witness = w
        if self.type_tol is not None:
            self.types_deployed = self.type_uppers(self.deployed, self.u_deployed)

    def point(self):
        p = Point(self.total(), perf_counter()-self.started, self.deployed.copy(), self.candidate.copy(),
                  self.kind, self.u_deployed - self.l_star, self.u_deployed, self.l_anchor, self.l_star,
                  self.ledger, self.anchors, dict(self.work),
                  None if self.types_deployed is None else self.types_deployed.tolist())
        self.points.append(p)
        return p

    def available(self, which):
        """Whether operation `which` can make progress now."""
        if which not in self.weights:
            return False
        if which == 'B':
            return not (self.bundle.radius <= 1e-6 and self.u_anchor >= self.bundle_base - 1e-15)
        return True

    def apply(self, which, chunk):
        """Run one operation ('G', 'P' or 'B') for `chunk` iterations, then re-decide."""
        before = dict(self.work)
        if which == 'G':
            self.work['G'] += self.gen.run(chunk)
        elif which == 'P':
            self.work['P'] += self.P.run(chunk)
        else:
            if self.bundle.radius <= 1e-6:
                # Stalled on an outdated continuation: rebase on the improved anchor witness.
                self.bundle.rebase(self.anchor_witness)
                self.work['B'] += 3*self.n
                self.bundle_base = self.u_anchor
            used = self.bundle.run(max(1, chunk//2))
            if used == 0:
                self.bundle.radius = 0.
                used = self.n                     # charge the master problem
            self.work['B'] += used
        self.decide()
        if self.trace is not None:
            cost = {b: self.work[b] - before[b] for b in self.work if self.work[b] != before[b]}
            self.trace.append(dict(op=which, chunk=int(chunk), cost=cost, features=self.snapshot(),
                                   roots=self.roots()))

    def step(self, chunk):
        """Advance the stream with the smallest work/weight; False if no stream can progress."""
        for which in sorted(self.weights, key=lambda s: self.work[s]/self.weights[s]):
            if self.available(which):
                self.apply(which, chunk)
                return True
        return False

    def snapshot(self):
        """Online features at the current decision (no oracle quantities)."""
        f = dict(work=int(self.total()), work_split={b: int(v) for b, v in self.work.items() if v},
                 eps=self.eps, rule=self.rule, kind=self.kind, anchors=self.anchors, ledger=self.ledger,
                 admitted=self.admitted,
                 cand_gap=self.u_candidate - self.l_star, anchor_gap=self.u_anchor - self.l_anchor,
                 anchor_upper=self.u_anchor - self.l_star, anchor_lower=self.l_anchor - self.l_star,
                 deployed_upper=self.u_deployed - self.l_star, limit_slack=self._limit() - self.u_deployed,
                 cand_shift=[float(np.abs(self.candidate[k] - self.anchor[k]).sum()) for k in range(len(self.rows))],
                 deployed_shift=[float(np.abs(self.deployed[k] - self.blueprint[r]).sum())
                                 for k, r in enumerate(self.rows)],
                 prior=self.prior.tolist())
        if self.bundle is not None:
            f.update(bundle_gap=self.bundle.best[0] - self.l_star, bundle_radius=self.bundle.radius,
                     bundle_evaluations=self.bundle.evaluations, bundle_cuts=len(self.bundle.cuts))
        if self.types_deployed is not None:
            f['type_upper'] = self.types_deployed.tolist()
        return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in f.items()}

    def roots(self):
        """Root policies for offline (oracle) labelling of the current decision."""
        out = dict(deployed=self.deployed.tolist(), candidate=self.candidate.tolist(), anchor=self.anchor.tolist())
        if self.bundle is not None:
            out['bundle'] = self.bundle.best[1].tolist()
        return out


CONFIGS = {
    # name: (generator, weights)
    'raw': (None, {'G': 1.}),
    'certified': (None, {'G': .5, 'P': .5}),
    'bundle': ('none', {'B': 1.}),
    'bundle+P': ('none', {'P': .5, 'B': .5}),
    'full': (None, {'G': .4, 'P': .3, 'B': .3}),
}


def run(game, blueprint, gen_name, rule, budget, eps=1e-3, chunk=1, growth=1.25, weights=None, **kw):
    """Run to `budget` work units; chunks grow geometrically so tiny budgets are resolved.

    gen_name 'none' runs without a full-game generator (bundle and/or anchor streams only).
    """
    gen = None if gen_name == 'none' else generator(game, blueprint, gen_name)
    res = Residual(game, blueprint, gen, rule, eps, weights, **kw)
    res.point()
    size = float(chunk)
    while res.total() < budget:
        if not res.step(max(1, int(size))):
            break
        size *= growth
        res.point()
    return res


# ------------------------------------------------ witness defect correction

class BundleGen:
    """Trust-region cutting planes for min_p F(p, continuation) over the seat's root rows.

    The seat's continuation (all non-root rows, behavioral) is held fixed, so
    x(p) is linear in the root policy p and F(p) = max_y y'A x(p) is convex and
    piecewise linear in p. Each evaluation costs one best response: the pure
    opponent best response y_k gives the exact value F(p_k) (an upper witness on
    phi(p_k)) and the valid cut F(p) >= y_k'A x(p), linear in p, whose
    coefficients are the seat's counterfactual root action values against y_k.
    The master problem is a small LP over the root simplices within an
    infinity-norm trust region around the best point; the region doubles after
    a sufficient decrease and halves after a null step.

    Minimising F with the continuation frozen is complete-strategy safe
    (F never exceeds F(blueprint)) but need not lower Delta; see
    frozen_root_resolve and docs/residual-refinement.md.
    """

    def __init__(self, game, continuation, seat=0, radius=.25, accept=.1):
        self.game, self.seat = game, seat
        self.rows = root_rows(game, seat)
        self.radius0, self.accept = radius, accept
        self.visits = 0
        self.evaluations = 0
        self.rebase(continuation)

    def rebase(self, continuation):
        """New continuation: cuts are discarded; the centre is the continuation's own root."""
        self.cont = continuation.copy()
        self.cuts = []
        self.radius = self.radius0
        self.center = continuation[self.rows].copy()
        self.best = (self._evaluate(self.center), self.center.copy())
        self.f_center = self.best[0]
        self.trial = None

    def profile(self, root):
        out = self.cont.copy()
        out[self.rows] = root
        return out

    def _evaluate(self, root):
        g = self.game
        prof = self.profile(root)
        y, F = br_policy_value(prof, g.data, 1-self.seat)
        prof[g.seats == 1-self.seat] = y[g.seats == 1-self.seat]
        q, _ = cf_values(g.data, prof, self.seat)
        coef = -q[self.rows]          # q is in the seat's payoff; the cut is in the opponent's
        const = F - float(np.sum(coef*root))
        self.cuts.append((coef, const))
        self.visits += 3*len(g.data[1])
        self.evaluations += 1
        return F

    def _master(self):
        from scipy.optimize import linprog
        counts = self.game.counts[self.rows]
        idx = [(k, a) for k in range(len(self.rows)) for a in range(counts[k])]
        nv = len(idx)
        c = np.zeros(nv+1)
        c[-1] = 1.
        A = [np.concatenate([[coef[k, a] for k, a in idx], [-1.]]) for coef, _ in self.cuts]
        b = [-const for _, const in self.cuts]
        Aeq, beq = [], []
        for k in range(len(self.rows)):
            r = np.zeros(nv+1)
            r[[j for j, (kk, _) in enumerate(idx) if kk == k]] = 1.
            Aeq.append(r)
            beq.append(1.)
        bounds = [(max(0., self.center[k, a]-self.radius), min(1., self.center[k, a]+self.radius)) for k, a in idx]
        res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=bounds + [(None, None)], method='highs')
        if not res.success:
            return None, None
        root = np.zeros_like(self.center)
        for j, (k, a) in enumerate(idx):
            root[k, a] = max(0., res.x[j])
        root /= root.sum(axis=1, keepdims=True)
        return root, float(res.x[-1])

    def run(self, iterations):
        before = self.visits
        for _ in range(iterations):
            root, model = self._master()
            if root is None or self.f_center - model <= 1e-15*max(1., abs(self.f_center)):
                self.radius = max(self.radius/2, 1e-6)
                if root is None or self.radius <= 1e-6:
                    break
                continue
            F = self._evaluate(root)
            if F < self.best[0]:
                self.best = (F, root.copy())
            if F <= self.f_center - self.accept*(self.f_center - model):
                self.center, self.f_center = root, F
                self.radius = min(1., 2*self.radius)
            else:
                self.radius = max(self.radius/2, 1e-6)
        return self.visits - before

    @property
    def witness(self):
        return self.profile(self.best[1])


@njit
def br_policy_value(p, tree, seat):
    """Pure best response of `seat` against p and its value (seat's own payoff)."""
    _, owners, info, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    weighted = np.zeros((len(counts), width))
    total = 0.
    for h in range(len(owners)):
        if owners[h] != -1:
            continue
        i, a = seq[seat, h]
        val = (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
        if i >= 0:
            weighted[i, a] += val
        else:
            total += val
    out = p.copy()
    for i in range(len(counts)-1, -1, -1):
        if seats[i] != seat:
            continue
        b = 0
        for a in range(1, counts[i]):
            if weighted[i, a] > weighted[i, b]:
                b = a
        for a in range(counts[i]):
            out[i, a] = 1. if a == b else 0.
        j, a = parent[i]
        if j >= 0:
            weighted[j, a] += weighted[i, b]
        else:
            total += weighted[i, b]
    return out, total
