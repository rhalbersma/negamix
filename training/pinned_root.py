"""Pinned root-policy security: games, exact oracle and witness bounds.

SPDX-License-Identifier: BSL-1.0.

All quantities are in the opponent's payoff ("loss") convention. For a
resolving seat h and a policy p on a set of pinned h-rows,

    phi* = min_x max_y y'Ax,   phi(p) = min_{x in X(p)} max_y y'Ax,
    Delta(p) = phi(p) - phi* = v* - v(p) >= 0,

where A holds the opponent's chance-weighted payoffs. Pinning rows is the
same as converting them to chance nodes with probabilities p (`pin_game`),
so every search, certificate and oracle applies to the pinned game unchanged.
See docs/pinned-root.md.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

from generic_neural_tree import Node, best_responses, compile_tree, policy


# ------------------------------------------------------------- pinned games

@dataclass
class Pinned:
    """A game with some rows of one seat replaced by chance, plus index maps."""
    game: object
    source: object
    seat: int
    rows: np.ndarray
    probs: np.ndarray
    to_source: np.ndarray     # new infoset -> source infoset
    from_source: np.ndarray   # source infoset -> new infoset or -1

    def lift(self, q, base):
        """Write a policy of the pinned game into a source profile (pinned rows set to probs)."""
        out = base.copy()
        out[self.to_source] = q
        out[self.rows] = self.probs[self.rows]
        return out

    def lower(self, p):
        """Restrict a source profile to the pinned game's information sets."""
        return p[self.to_source].copy()


def pin_game(game, seat, rows, probs):
    """Convert `rows` of `seat` to chance with the given behavioral probabilities.

    Zero-probability actions are dropped together with their subtrees, which the
    pinned seat can then never reach. Information sets keep their observation
    and channel, so strategies transfer by key.
    """
    children, owners, info, chance, payoff = game.data[:5]
    counts = game.counts
    pinned = np.zeros(len(counts), dtype=bool)
    pinned[np.asarray(rows, dtype=np.int64)] = True
    if np.any(game.seats[rows] != seat):
        raise ValueError('pinned rows must belong to the pinned seat')

    def build(h):
        actor = owners[h]
        cs = children[h][children[h] >= 0]
        if actor == -1:
            return Node(-1, payoff=float(payoff[h]))
        if actor == -2:
            return Node(-2, tuple((float(chance[c]/chance[h]), build(c)) for c in cs))
        i = info[h]
        if pinned[i]:
            row = np.asarray(probs[i, :counts[i]], dtype=float)
            keep = np.flatnonzero(row > 0.)
            if not len(keep):
                raise ValueError('pinned row without positive probability')
            w = row[keep]/row[keep].sum()
            big = int(np.argmax(w))
            w[big] += 1. - w.sum()          # exact normalization, all entries stay positive
            return Node(-2, tuple((float(wi), build(cs[a])) for wi, a in zip(w, keep)))
        obs, channel = game.groups[i]
        return Node(int(actor), tuple((1., build(c)) for c in cs), info=int(i),
                    observation=int(obs), channel=int(channel))

    root = build(0)
    if root.actor == -1:
        raise ValueError('pinning left a terminal root')
    new = compile_tree(root, game.observations, 1.)
    key = {(int(o), int(c)): i for i, (o, c) in enumerate(game.groups)}
    to_source = np.array([key[(int(o), int(c))] for o, c in new.groups], dtype=np.int64)
    from_source = np.full(len(counts), -1, dtype=np.int64)
    from_source[to_source] = np.arange(len(to_source))
    return Pinned(new, game, seat, np.asarray(rows, dtype=np.int64), np.asarray(probs, dtype=float),
                  to_source, from_source)


def root_rows(game, seat):
    """The seat's first decision rows: information sets with no own predecessor.

    Restricted to the shallowest such rows so that the pinned decision is the
    seat's current move, not a later first-time decision on another branch.
    """
    children, owners, info = game.data[:3]
    depth = np.zeros(len(owners), dtype=np.int64)
    first = {}
    for h in range(len(owners)):
        for c in children[h][children[h] >= 0]:
            depth[c] = depth[h] + (owners[h] >= 0)
        if owners[h] == seat and game.data[7][info[h]][0] < 0:
            first.setdefault(info[h], depth[h])
    if not first:
        return np.empty(0, dtype=np.int64)
    shallow = min(first.values())
    return np.array(sorted(i for i, d in first.items() if d == shallow), dtype=np.int64)


# --------------------------------------------------------------- LP oracle

def _sequences(game, seat):
    """Used sequence indices of a seat, the treeplex constraints and parents."""
    counts, seats, parents, width = game.counts, game.seats, game.data[7], game.data[-1]
    idx = [0]
    for i in np.flatnonzero(seats == seat):
        idx += [1+i*width+a for a in range(counts[i])]
    pos = {s: k for k, s in enumerate(idx)}
    rows, cols, vals = [0], [0], [1.]
    rhs = [1.]
    for r, i in enumerate(np.flatnonzero(seats == seat), 1):
        j, a = parents[i]
        rows.append(r); cols.append(pos[0 if j < 0 else 1+j*width+a]); vals.append(-1.)
        for b in range(counts[i]):
            rows.append(r); cols.append(pos[1+i*width+b]); vals.append(1.)
        rhs.append(0.)
    E = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(idx))).tocsr()
    return idx, pos, E, np.array(rhs)


def payoff_matrix(game, seat):
    """Opponent-payoff matrix over (opponent sequence, seat sequence), built independently."""
    children, owners, info, chance, payoff, seq = game.data[:6]
    width = game.data[-1]
    rows, cols, vals = [], [], []
    for h in np.flatnonzero(owners == -1):
        o = seq[1-seat, h]
        s = seq[seat, h]
        rows.append(0 if o[0] < 0 else 1+o[0]*width+o[1])
        cols.append(0 if s[0] < 0 else 1+s[0]*width+s[1])
        vals.append((2*seat-1)*chance[h]*payoff[h])     # opponent's payoff
    n = 1+len(game.counts)*width
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


@dataclass
class Oracle:
    value: float             # phi: opponent's payoff at the seat's optimum
    plan: np.ndarray         # the seat's optimal realization plan (global sequence indices)
    status: int
    seconds: float


def security_lp(game, seat, pins=None):
    """Exact phi = min over the seat's realization plans of the opponent best response.

    Independent of the search code: builds the sequence form from the explicit
    tree and dualizes the opponent's best response. `pins` maps a seat
    information set to a behavioral row; each pinned row adds the linear
    equalities x(I,a) = p(a|I) x(parent(I)).
    """
    t0 = perf_counter()
    width, parents, counts = game.data[-1], game.data[7], game.counts
    hidx, hpos, E, e = _sequences(game, seat)
    oidx, opos, F, f = _sequences(game, 1-seat)
    A = payoff_matrix(game, seat)[oidx][:, hidx].tocsr()
    nx, nv = len(hidx), F.shape[0]
    # Variables [x (nx), v (nv)]; minimize f'v subject to F'v >= A x.
    c = np.concatenate([np.zeros(nx), f])
    ub = coo_matrix(np.hstack([A.toarray(), -F.T.toarray()])) if nx*nv < 4_000_000 else None
    if ub is None:
        from scipy.sparse import hstack
        ub = hstack([A, -F.T.tocsr()])
    eq_rows = [E.toarray() if E.shape[0]*E.shape[1] < 4_000_000 else E]
    eq = [np.hstack([E.toarray(), np.zeros((E.shape[0], nv))])]
    rhs = [e]
    for i, row in (pins or {}).items():
        j, a = parents[i]
        src = hpos[0 if j < 0 else 1+j*width+a]
        for b in range(counts[i]):
            r = np.zeros(nx+nv)
            r[hpos[1+i*width+b]] = 1.
            r[src] -= float(row[b])
            eq.append(r[None, :])
            rhs.append(np.zeros(1))
    res = linprog(c, A_ub=ub, b_ub=np.zeros(ub.shape[0]), A_eq=np.vstack(eq), b_eq=np.concatenate(rhs),
                  bounds=[(0., None)]*nx + [(None, None)]*nv, method='highs',
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    plan = np.zeros(1+len(counts)*width)
    if res.success:
        plan[hidx] = res.x[:nx]
    return Oracle(float(res.fun) if res.success else np.nan, plan, int(res.status), perf_counter()-t0)


def behavior(game, seat, plan, fallback):
    """Behavioral strategy from a realization plan; zero-reach rows keep the fallback."""
    out = fallback.copy()
    width, counts = game.data[-1], game.counts
    for i in np.flatnonzero(game.seats == seat):
        m = plan[1+i*width:1+i*width+counts[i]]
        if m.sum() > 1e-14:
            out[i, :counts[i]] = np.maximum(m, 0.)/np.maximum(m, 0.).sum()
    return out


# ----------------------------------------------------------- witness bounds

def opponent_value(game, profile, seat):
    """Opponent's best-response payoff against the seat's play in `profile` (an upper witness)."""
    return float(best_responses(profile, game.data)[1-seat])


def seat_value(game, profile, seat):
    """Lower witness on phi from the opponent's play: minus the seat's best-response payoff."""
    return -float(best_responses(profile, game.data)[seat])


@dataclass
class Bounds:
    """Witness bounds for one root candidate. All values in opponent payoff units."""
    u_star: float      # upper bound on phi* (best seat witness in G)
    l_star: float      # lower bound on phi* (best opponent witness in G)
    u_p: float         # upper bound on phi(p) (best seat witness in G_p)
    l_p: float         # lower bound on phi(p) (best opponent witness in G_p)

    @property
    def upper(self):
        """Certified upper bound on Delta(p)."""
        return self.u_p - self.l_star

    @property
    def lower(self):
        """Certified lower bound on Delta(p)."""
        return max(0., self.l_p - self.u_star)

    def decide(self, epsilon, tolerance=0.):
        """'accept' if Delta(p) <= epsilon is certified, 'reject' if Delta(p) > epsilon is."""
        if self.upper <= epsilon + tolerance:
            return 'accept'
        if self.lower > epsilon + tolerance:
            return 'reject'
        return 'unresolved'

    def tighten(self, other):
        """Keep the best of two bound sets (all four bounds are monotone in the witnesses)."""
        return Bounds(min(self.u_star, other.u_star), max(self.l_star, other.l_star),
                      min(self.u_p, other.u_p), max(self.l_p, other.l_p))


def witness_bounds(game, pinned, seat, x_full, y_full, x_pinned, y_pinned):
    """The four witness bounds.

    x_full, y_full: complete profiles of G whose `seat` / opponent rows are the
    witnesses for phi*. x_pinned, y_pinned: profiles of the pinned game for phi(p).
    The pinned seat witness is also a G witness (lifted), so u_star <= u_p.
    """
    u_star = opponent_value(game, x_full, seat)
    l_star = seat_value(game, y_full, seat)
    u_p = opponent_value(pinned.game, x_pinned, seat)
    l_p = seat_value(pinned.game, y_pinned, seat)
    return Bounds(min(u_star, u_p), l_star, u_p, l_p)


# ------------------------------------------------------- error decomposition

def frontier_rows(game, seat, depth):
    """Seat rows strictly below a balanced strategic depth (the frozen continuation)."""
    import negamix_nested as nn
    topo = nn.Topology.of(game)
    lay = nn.region_layout(game, topo, nn.close_region(game, topo, [0]), depth)
    inside = np.zeros(len(game.counts), dtype=bool)
    inside[lay.live] = True
    return np.flatnonzero((game.seats == seat) & ~inside)


def decomposition(game, seat, p_rows, p_probs, x_witness, y_witness, depth):
    """Exact split of the acceptance gap for one candidate and one witness pair.

    upper - Delta = (u_p - phi(p)) + (phi* - l_star), and the seat witness term
    splits at the frontier of `depth` into strategic (trunk not optimal for the
    frozen continuation) and spatial (frozen continuation not optimal) parts:

        u_p - phi(p) = (u_p - phi_F(p)) + (phi_F(p) - phi(p)).
    """
    pin = pin_game(game, seat, p_rows, p_probs)
    star = security_lp(game, seat)
    pinned = security_lp(pin.game, seat)
    xp = pin.lower(x_witness)
    u_p = opponent_value(pin.game, xp, seat)
    l_star = seat_value(game, y_witness, seat)
    below = frontier_rows(pin.game, seat, depth)
    if len(below):
        frozen = pin_game(pin.game, seat, below, xp)
        phi_f = security_lp(frozen.game, seat).value
    else:
        phi_f = pinned.value
    return dict(delta=pinned.value - star.value, phi_star=star.value, phi_p=pinned.value,
                u_p=u_p, l_star=l_star, upper=u_p - l_star,
                witness_strategic=u_p - phi_f, witness_spatial=phi_f - pinned.value,
                opponent_witness=star.value - l_star)
