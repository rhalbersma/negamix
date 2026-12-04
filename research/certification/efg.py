# SPDX-License-Identifier: BSL-1.0
"""Small, self-contained sequence-form toolkit for the certification fixtures.

Builds perfect-recall two-player zero-sum games from reversible rule objects (Matrix,
Kuhn, Leduc, ReBeL one-die Liar's Dice), keeps an explicit history tree for team
bounds and decoupled frontier bounds, and provides tabular CFR+ (no neural training),
best responses, forced (steering) best responses and deterrence margins.

Payoffs are seat 0 utilities in native units; `units` is the repository normalizer.
Rules mirror training/negamix_rules.py and training/ld4_reference.py on
research/unified-ae-controller; the Leduc chance masses mirror neural_only.chance.
"""

from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


# --------------------------------------------------------------------------- rules

@dataclass(frozen=True, slots=True)
class State:
    actor: int                 # -2 chance, 0/1 players, -1 terminal
    public: tuple = ()
    cards: tuple | None = None
    data: tuple = ()
    payoff: float = 0.


MATRICES = {
    'pennies': np.array([[1., -1.], [-1., 1.]]),
    'rps': np.array([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]]),
    'perturbed': (np.array([[0., -3., 3.], [3., 0., -1.], [-3., 1., 0.]]) + 3) / 6,
}


class Matrix:
    units = 1.

    def __init__(self, name):
        self.payoff = MATRICES[name]
        self.root = State(0)

    def edges(self, s):
        if s.actor == 0:
            for a in range(len(self.payoff)):
                yield 1., State(1, (0,), data=(a,))
        else:
            for a, u in enumerate(self.payoff[s.data[0]]):
                yield 1., State(-1, (0, a), payoff=float(u))


OWNERS = (0, 1, 1, 0)
NEXT = ((1, 2), (4, 3), (5, 6), (7, 8))


class Kuhn:
    units = 1.
    root = State(-2)

    def __init__(self, ranks=3):
        self.deals = tuple(permutations(range(ranks), 2))
        self.mass = np.full(len(self.deals), 1. / len(self.deals))

    def edges(self, s):
        if s.actor == -2:
            for cards, w in zip(self.deals, self.mass):
                yield float(w), State(0, cards=cards, data=(0,))
            return
        for a, h in enumerate(NEXT[s.data[0]]):
            public = s.public + (a,)
            if h < len(OWNERS):
                yield 1., State(OWNERS[h], public, s.cards, (h,))
            else:
                show = 1. if s.cards[0] > s.cards[1] else -1.
                yield 1., State(-1, public, s.cards, payoff=(show, 1., 2. * show, -1., 2. * show)[h - 4])


def leduc_chance(board, ranks):
    x, y = np.indices((ranks, ranks))
    cards = 2 * ranks
    prior = 2 * (2 - (x == y)) / (cards * (cards - 1))
    return prior if board < 0 else prior * (2 - (x == board).astype(int) - (y == board).astype(int)) / (cards - 2)


class Leduc:
    units = 2.
    root = State(-2)

    def __init__(self, ranks=3):
        self.ranks = ranks
        self.masses = {b: leduc_chance(b, ranks) for b in range(-1, ranks)}

    def edges(self, s):
        if s.actor == -1:
            return
        if not s.data:
            for a in range(self.ranks):
                for b in range(self.ranks):
                    yield float(self.masses[-1][a, b]), State(0, cards=(a, b), data=(0, (1, 1), 0, False, -1))
            return
        round_, chips, raises, checked, board = s.data
        if s.actor == -2:
            for rank in range(self.ranks):
                w = self.masses[rank][s.cards] / self.masses[-1][s.cards]
                if w > 0.:
                    yield float(w), State(0, s.public + (rank,), s.cards, (1, chips, 0, False, rank))
            return
        actor, other = s.actor, 1 - s.actor
        owing = chips[other] - chips[actor]
        paid = list(chips)
        paid[actor] += owing
        moves = []
        if owing:
            moves.append((-1, chips, raises, False, min(chips) * (1 if other == 0 else -1)))
        if owing or checked:
            if round_ == 0:
                moves.append((-2, tuple(paid), 0, False, 0.))
            else:
                st = [r + self.ranks * (r == board) for r in s.cards]
                sign = int(st[0] > st[1]) - int(st[0] < st[1])
                moves.append((-1, tuple(paid), 0, False, paid[0] * sign))
        else:
            moves.append((other, chips, raises, True, 0.))
        if raises < 2:
            paid[actor] += 2 if round_ == 0 else 4
            moves.append((other, tuple(paid), raises + 1, False, 0.))
        for a, (owner, contribution, nxt, check, u) in enumerate(moves):
            yield 1., State(owner, s.public + (a,), s.cards, (round_, contribution, nxt, check, board), float(u))


class LiarDie:
    """ReBeL one-die Liar's Dice; the top face is wild (training/ld4_reference.py)."""
    units = 1.
    root = State(-2)

    def __init__(self, faces=4):
        self.faces = faces

    def edges(self, s):
        if s.actor == -2:
            for dice in product(range(self.faces), repeat=2):
                yield 1. / self.faces ** 2, State(0, cards=dice)
            return
        bids = s.public
        last = bids[-1] if bids else -1
        for action in range(last + 1, 2 * self.faces + (1 if bids else 0)):
            if action < 2 * self.faces:
                yield 1., State(1 - s.actor, bids + (action,), s.cards)
            else:
                quantity, face = 1 + last // self.faces, last % self.faces
                valid = sum(d == face or d == self.faces - 1 for d in s.cards) >= quantity
                actor = s.actor
                yield 1., State(-1, bids + (action,), s.cards,
                                payoff=float((2 * actor - 1) if valid else (1 - 2 * actor)))


def rules(name):
    if name in MATRICES:
        return Matrix(name)
    return {'kuhn': lambda: Kuhn(3), 'kuhn13': lambda: Kuhn(13), 'lp3': lambda: Leduc(3),
            'lp13': lambda: Leduc(13), 'ld4': lambda: LiarDie(4)}[name]()


# --------------------------------------------------------------------------- game

@dataclass
class Seat:
    keys: dict = field(default_factory=dict)
    parent: list = field(default_factory=list)
    first: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    public: list = field(default_factory=list)
    private: list = field(default_factory=list)
    sequences: int = 1
    owner: list = field(default_factory=lambda: [-1])     # infoset owning each sequence (-1: root)
    children: list = field(default_factory=lambda: [[]])  # child infosets of each sequence


@dataclass
class Game:
    name: str
    units: float
    seats: tuple
    A: csr_matrix                       # seat 0 payoff, chance-weighted
    terminals: list                     # (s0, s1, mass, u0, cards)
    nodes: list                         # (kind, payload, children[(p, node)]) history tree
    histories: list                     # per seat: per infoset list of (mass, own seq, opp seq, node)
    after: list                         # per seat: per sequence list of (mass, node, opp seq) right after it
    root: int = 0


def build(name):
    r = rules(name)
    seats = (Seat(), Seat())
    histories = ([], [])
    after = ([[]], [[]])
    terminals, nodes = [], []

    def private(s, p):
        return None if s.cards is None else s.cards[p]

    def visit(s, mass, seq):
        idx = len(nodes)
        nodes.append(None)
        if s.actor == -1:
            terminals.append((seq[0], seq[1], mass, s.payoff, s.cards))
            nodes[idx] = ('z', s.payoff, [])
            return idx
        edges = list(r.edges(s))
        if s.actor == -2:
            kids = [(w, visit(c, mass * w, seq)) for w, c in edges]
            nodes[idx] = ('c', None, kids)
            return idx
        p = s.actor
        seat = seats[p]
        key = (s.public, private(s, p))
        if key not in seat.keys:
            i = len(seat.parent)
            seat.keys[key] = i
            seat.parent.append(seq[p])
            seat.first.append(seat.sequences)
            seat.actions.append(len(edges))
            seat.public.append(s.public)
            seat.private.append(private(s, p))
            seat.children[seq[p]].append(i)
            for _ in edges:
                seat.owner.append(i)
                seat.children.append([])
                after[p].append([])
            seat.sequences += len(edges)
            histories[p].append([])
        i = seat.keys[key]
        assert seat.parent[i] == seq[p] and seat.actions[i] == len(edges), 'imperfect recall'
        histories[p][i].append((mass, seq[p], seq[1 - p], idx))
        kids = []
        for a, (_, c) in enumerate(edges):
            nxt = list(seq)
            nxt[p] = seat.first[i] + a
            child = visit(c, mass, tuple(nxt))
            after[p][seat.first[i] + a].append((mass, child, seq[1 - p]))
            kids.append((a, child))
        nodes[idx] = (p, i, kids)
        return idx

    visit(r.root, 1., (0, 0))
    s0, s1, m, u, _ = zip(*terminals)
    A = csr_matrix(coo_matrix((np.multiply(m, u), (s0, s1)), shape=(seats[0].sequences, seats[1].sequences)))
    return Game(name, r.units, seats, A, terminals, nodes, list(histories), list(after))


# --------------------------------------------------------------------------- sequence form

def values(G, p, x_other):
    """Seat p's sequence values against the other seat's realization (chance included)."""
    return G.A @ x_other if p == 0 else -(G.A.T @ x_other)


def realization(seat, rows):
    x = np.zeros(seat.sequences)
    x[0] = 1.
    for i, (par, f) in enumerate(zip(seat.parent, seat.first)):
        x[f:f + len(rows[i])] = x[par] * rows[i]
    return x


def behavioural(seat, x):
    rows = []
    for par, f, k in zip(seat.parent, seat.first, seat.actions):
        rows.append(x[f:f + k] / x[par] if x[par] > 0 else np.full(k, 1. / k))
    return rows


def br_dp(seat, q, forced=None):
    """Best-response DP; returns the accumulated sequence-value array (root at index 0)."""
    q = np.array(q, dtype=float)
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], seat.actions[i]
        q[seat.parent[i]] += q[forced[i]] if forced is not None and i in forced else q[f:f + k].max()
    return q


def br_value(G, p, x_other):
    return br_dp(G.seats[p], values(G, p, x_other))[0]


def nashconv(G, x):
    return br_value(G, 0, x[1]) + br_value(G, 1, x[0])


def cfr_plus(G, iterations, target=0., check=50):
    """Alternating CFR+ with linear realization averaging. Tabular; no neural training."""
    R = [np.zeros(s.sequences) for s in G.seats]
    avg = [np.zeros(s.sequences) for s in G.seats]
    rows = [[np.full(k, 1. / k) for k in s.actions] for s in G.seats]
    x = [realization(s, r) for s, r in zip(G.seats, rows)]
    history = []
    for t in range(1, iterations + 1):
        for p in (0, 1):
            seat = G.seats[p]
            q = values(G, p, x[1 - p])
            v = np.zeros(seat.sequences)          # accumulated continuation value per sequence
            for i in range(len(seat.parent) - 1, -1, -1):
                f, k = seat.first[i], seat.actions[i]
                cf = q[f:f + k] + v[f:f + k]
                value = rows[p][i] @ cf
                R[p][f:f + k] = np.maximum(R[p][f:f + k] + cf - value, 0.)
                v[seat.parent[i]] += value
            for i, (f, k) in enumerate(zip(seat.first, seat.actions)):
                pos = R[p][f:f + k]
                total = pos.sum()
                rows[p][i] = pos / total if total > 0 else np.full(k, 1. / k)
            x[p] = realization(seat, rows[p])
            avg[p] += t * x[p]
        if t % check == 0 or t == iterations:
            xa = [a / a[0] for a in avg]
            nc = nashconv(G, xa)
            history.append((t, nc))
            if nc <= target:
                break
    return [a / a[0] for a in avg], history


# --------------------------------------------------------------------------- margins

def path_forcing(seat, seq):
    forced = {}
    while seq != 0:
        i = seat.owner[seq]
        forced[i] = seq
        seq = seat.parent[i]
    return forced


def team_values(G):
    """Max over both seats' moves of seat 0's utility (and of seat 1's), chance expected."""
    hi = [None] * len(G.nodes)
    lo = [None] * len(G.nodes)
    for idx in range(len(G.nodes) - 1, -1, -1):        # children have larger indices
        kind, payload, kids = G.nodes[idx]
        if kind == 'z':
            hi[idx] = lo[idx] = payload
        elif kind == 'c':
            hi[idx] = sum(w * hi[c] for w, c in kids)
            lo[idx] = sum(w * lo[c] for w, c in kids)
        else:
            hi[idx] = max(hi[c] for _, c in kids)
            lo[idx] = min(lo[c] for _, c in kids)
    return hi, lo


def margins(G, x, rare=1e-4):
    """Deterrence margins M, team bounds T and reach r for every (opponent path sequence)
    into a public state where the other seat has a genuine decision. Native units."""
    hi, lo = team_values(G)
    rows = []
    for p in (0, 1):                    # p: deterrent seat acting at s; o: steering seat
        o = 1 - p
        q = values(G, o, x[p])
        base = br_dp(G.seats[o], q)
        br = base[0]
        taus = set()
        for i, hist in enumerate(G.histories[p]):
            if G.seats[p].actions[i] > 1:
                taus.update(h[2] for h in hist if h[2] != 0)
        for tau in sorted(taus):
            M = br - br_dp(G.seats[o], q, path_forcing(G.seats[o], tau))[0]
            B = base[tau]
            team = sum(m * x[p][own_sequence(G, node, p)] * (hi[node] if o == 0 else -lo[node])
                       for m, node, _ in G.after[o][tau])
            rows.append(dict(seat=p, tau=int(tau), M=float(M), B=float(B), T=float(team - B),
                             reach=float(x[o][tau])))
    for row in rows:
        row['rare'] = row['reach'] < rare
        row['binding'] = row['T'] > row['M'] + 1e-12
    return rows


def own_sequence(G, node, p):
    """Seat p's last sequence at a history node (cached per game)."""
    caches = G.__dict__.setdefault('_own', {})
    cache = caches.setdefault(p, {})
    if not cache:
        stack = [(0, (0, 0))]
        while stack:
            idx, seq = stack.pop()
            cache[idx] = seq[p]
            kind, payload, kids = G.nodes[idx]
            if kind == 'c':
                stack.extend((c, seq) for _, c in kids)
            elif kind in (0, 1):
                f = G.seats[kind].first[payload]
                for a, c in kids:
                    nxt = list(seq)
                    nxt[kind] = f + a
                    stack.append((c, tuple(nxt)))
    return cache[node]


def summarize(rows):
    rare = [r for r in rows if r['rare']]
    rb = [r for r in rare if r['binding']]
    ratios = sorted(r['M'] / r['T'] for r in rb)
    return dict(pairs=len(rows), rare=len(rare), binding=sum(r['binding'] for r in rows),
                rare_binding=len(rb), zero_margin_rare=sum(r['M'] <= 1e-9 for r in rare),
                score=float(sum(1 - r['M'] / r['T'] for r in rb)),
                score_fraction=float(sum(1 - r['M'] / r['T'] for r in rb) / max(1, len(rows))),
                ratio_min=ratios[0] if ratios else None,
                ratio_median=float(np.median(ratios)) if ratios else None)
