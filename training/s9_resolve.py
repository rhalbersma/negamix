# SPDX-License-Identifier: BSL-1.0
"""S9b safe re-solving as game transformations over the s9_procedural protocol.

* ``Region``: a public subgame (a predicate on the public state) for searcher s; information closure is
  asserted for both players (the searcher's closure is required for reconstruction; the opponent's for the
  gadget's information structure).
* ``Caps``: the opponent's entry types J at the region roots with the unnormalized counterfactual entry mass
  W_J = sum_{r in J} pi_{-o}(r) (chance x searcher reach; the opponent's own reach excluded) and the
  counterfactual best-response value cap_J = sum_{r in J} w_r v_BR(r) against the incumbent, from one exact
  best-response pass and one region evaluation. Caps carry the digest of the incumbent they were computed from:
  using them against another incumbent raises ``StaleCaps``.
* ``ResolveGadget`` (Burch et al. 2014; Brown & Sandholm 2017 s4.2): chance picks root r with probability
  w_r / k, k = sum_r w_r; the opponent at its root type chooses T (terminal, receiving k * cap_J / W_J) or F
  (the subgame, utilities scaled by k). Zero-mass roots are dropped (vacuous constraints).
* ``MarginGadget``: Maxmargin (and Reach-Maxmargin with lower-bound gifts): the opponent picks a type J with
  W_J > 0; chance picks r in J with probability w_r / W_J; terminal utilities are shifted by
  (cap_J + gift_J) / W_J. Its value to the opponent is -t*, the maximal normalized minimum margin.
* ``joint``: the original game with the searcher frozen outside the region and the opponent free everywhere;
  its solution minimizes the opponent's full best-response value T_o over the region strategy.

Every candidate is reconstructed into the original game (the searcher's strategy outside the region is the
incumbent's) and scored there by an exact best response, independently of the gadget's objective.
"""

from dataclasses import dataclass, field
import hashlib

import numpy as np

from s9_procedural import (CHANCE, TERMINAL, Index, Solver, Work, best_response, expand, _recursion_guard)


class ClosureError(ValueError):
    pass


class StaleCaps(ValueError):
    pass


def digest(index, p, seat):
    rows = np.flatnonzero(index.seats == seat)
    return hashlib.sha1(np.ascontiguousarray(p[rows]).tobytes()).hexdigest()


def opponent_value(game, index, p, searcher, work=None):
    """E(p): the opponent's best-response value against the searcher's part of p (the searcher's
    exploitability term)."""
    w = Work() if work is None else work
    return best_response(game, index, p, 1 - searcher, work=w)['value']


# --------------------------------------------------------------------------- regions

class Region:
    """Public subgame ``{s : pred(game.public(s))}`` for searcher s. One traversal asserts downward closure and
    information closure of both players' information sets."""

    def __init__(self, game, index, searcher, pred, name=''):
        self.game, self.index, self.searcher, self.pred, self.name = game, index, searcher, pred, name
        self.opponent = 1 - searcher
        _recursion_guard()
        flags = {}

        def visit(s, inside):
            here = bool(pred(game.public(s)))
            if inside and not here:
                raise ClosureError(f'region {name} is not downward closed')
            kind, payload = expand(game, s)
            if kind == TERMINAL:
                return
            kids = [c for _, c in payload] if kind == CHANCE else payload[1]
            if kind >= 0:
                key = payload[0]
                if flags.setdefault(key, here) != here:
                    raise ClosureError(f'information set {key} straddles region {name}')
            for c in kids:
                visit(c, here)

        visit(game.root(), False)
        self.inside = np.zeros(index.n, bool)
        for key, here in flags.items():
            self.inside[index.rows[key]] = here
        self.searcher_rows = np.flatnonzero(self.inside & (index.seats == searcher))
        if not len(self.searcher_rows):
            raise ValueError(f'region {name} contains no searcher information set')

    def roots(self, p):
        """[(state, w_r, J, opponent sequence path)] for the first in-region history on each path, with
        w_r = chance x searcher reach under p (the opponent's own reach excluded)."""
        game, ix, s, o = self.game, self.index, self.searcher, self.opponent
        out = []

        def visit(st, w, oseq):
            if self.pred(game.public(st)):
                out.append((st, w, game.observe(st, o), oseq))
                return
            kind, payload = expand(game, st)
            if kind == TERMINAL:
                return
            if kind == CHANCE:
                for prob, c in payload:
                    visit(c, w * prob, oseq)
                return
            key, kids = payload
            i = ix.rows[key]
            for a, c in enumerate(kids):
                if kind == s:
                    visit(c, w * p[i, a], oseq)
                else:
                    visit(c, w, oseq + ((i, a),))

        visit(game.root(), 1., ())
        return out


def _subtree_value(game, index, st, p, choice, opponent):
    """Player 0's expected utility below st: searcher rows follow p, opponent rows the pure ``choice``."""
    kind, payload = expand(game, st)
    if kind == TERMINAL:
        return payload
    if kind == CHANCE:
        return sum(prob * _subtree_value(game, index, c, p, choice, opponent) for prob, c in payload)
    key, kids = payload
    i = index.rows[key]
    if kind == opponent:
        return _subtree_value(game, index, kids[choice[i]], p, choice, opponent)
    return sum(p[i, a] * _subtree_value(game, index, c, p, choice, opponent) for a, c in enumerate(kids) if p[i, a])


@dataclass
class Caps:
    """Per-type entry masses and counterfactual best-response values of one region against one incumbent."""
    region: Region
    digest: str
    roots: list                     # [(state, w, J, oseq, v_r)] v_r: opponent's value below r (opponent's sign)
    types: dict                     # J -> dict(W, cap, cbv, roots=[indices], oseq)
    W_seq: np.ndarray               # opponent's per-(row, action) counterfactual BR values against the incumbent
    k: float
    work: Work = field(default_factory=Work)

    def check(self, index, p):
        if digest(index, p, self.region.searcher) != self.digest:
            raise StaleCaps(f'caps of region {self.region.name} were computed from another incumbent')


def caps(region, p, work=None):
    """Exact Resolve inputs: one best-response pass of the opponent against the incumbent p, then one
    evaluation of the region roots under (incumbent, best response)."""
    game, ix, o = region.game, region.index, region.opponent
    work = Work() if work is None else work
    br = best_response(game, ix, p, o, work=Work())
    work.br_traversals_input += 1
    roots = []
    sign = 1. if o == 0 else -1.
    _recursion_guard()
    for st, w, J, oseq in region.roots(p):
        v = sign * _subtree_value(game, ix, st, p, br['choice'], o)
        roots.append((st, w, J, oseq, v))
    work.br_traversals_input += 1                  # the region evaluation pass
    types = {}
    for k, (st, w, J, oseq, v) in enumerate(roots):
        t = types.setdefault(J, dict(W=0., cap=0., roots=[], oseq=oseq))
        if t['oseq'] != oseq:
            raise AssertionError('entry type with two opponent sequences (perfect recall)')
        t['W'] += w
        t['cap'] += w * v
        t['roots'].append(k)
    for J, t in types.items():
        t['cbv'] = (sum((roots[k][1] / t['W']) * roots[k][4] for k in t['roots']) if t['W'] > 0. else None)
    k = sum(w for _, w, _, _, _ in roots)
    return Caps(region, digest(ix, p, region.searcher), roots, types, br['W'], k, work)


def type_values(region, p, work=None):
    """q_J(p) = sum_{r in J} w_r v_BR(r) for a (candidate) profile p: the opponent's counterfactual best-response
    value of each entry type, computed in the original game."""
    return {J: t['cap'] for J, t in caps(region, p, work).types.items()}


# --------------------------------------------------------------------------- gadgets

def _normalized(weights):
    """Positive weights normalized so that their sequential float sum is 1 (as compile_tree checks)."""
    tot = sum(weights)
    probs = [w / tot for w in weights]
    probs[0] += 1. - sum(probs)
    return probs


class ResolveGadget:
    """Burch et al.'s re-solving gadget for one region and its caps, as a protocol game."""

    def __init__(self, game, caps_, scale=None):
        self.game, self.caps = game, caps_
        self.o = caps_.region.opponent
        self.sign = 1. if self.o == 0 else -1.
        self.scale = caps_.k if scale is None else scale
        live = [k for k, r in enumerate(caps_.roots) if r[1] > 0.]
        if not live:
            raise ValueError('every entry mass is zero: the region is unreachable for the searcher')
        self.live = live
        self.probs = _normalized([caps_.roots[k][1] for k in live])

    def root(self):
        return ('G',)

    def public(self, s):
        return s

    def expand(self, s):
        tag = s[0]
        if tag == 'S':
            kind, payload = expand(self.game, s[1])
            if kind == TERMINAL:
                return TERMINAL, self.scale * payload
            if kind == CHANCE:
                return CHANCE, [(prob, ('S', c)) for prob, c in payload]
            return kind, (payload[0], [('S', c) for c in payload[1]])
        if tag == 'G':
            return CHANCE, [(prob, ('E', k)) for prob, k in zip(self.probs, self.live)]
        st, w, J, oseq, v = self.caps.roots[s[1]]
        if tag == 'E':
            return self.o, (('resolve-entry', J), [('T', s[1]), ('S', st)])
        t = self.caps.types[J]
        return TERMINAL, self.sign * self.scale * t['cbv']          # T: k * cap_J / W_J

    def value_floor(self):
        """The gadget's equilibrium value to the opponent (= sum_J cap_J when scale = k; the incumbent is
        feasible), in the gadget's units."""
        return self.scale / self.caps.k * sum(t['cap'] for t in self.caps.types.values() if t['W'] > 0.)


class MarginGadget:
    """Maxmargin (gifts None) or Reach-Maxmargin (gifts: dict J -> unnormalized lower-bound gift)."""

    def __init__(self, game, caps_, gifts=None, only=None):
        self.game, self.caps = game, caps_
        self.o = caps_.region.opponent
        self.sign = 1. if self.o == 0 else -1.
        gifts = gifts or {}
        self.types = [J for J, t in caps_.types.items() if t['W'] > 0. and (only is None or J in only)]
        self.offset = {J: (caps_.types[J]['cap'] + gifts.get(J, 0.)) / caps_.types[J]['W'] for J in self.types}
        self.chance = {}
        for J in self.types:
            live = [k for k in caps_.types[J]['roots'] if caps_.roots[k][1] > 0.]
            self.chance[J] = list(zip(_normalized([caps_.roots[k][1] for k in live]), live))

    def root(self):
        return ('M',)

    def public(self, s):
        return s

    def expand(self, s):
        tag = s[0]
        if tag == 'S':
            J = s[1]
            kind, payload = expand(self.game, s[2])
            if kind == TERMINAL:
                return TERMINAL, payload - self.sign * self.offset[J]
            if kind == CHANCE:
                return CHANCE, [(prob, ('S', J, c)) for prob, c in payload]
            return kind, (payload[0], [('S', J, c) for c in payload[1]])
        if tag == 'M':
            return self.o, (('margin-type',), [('J', J) for J in self.types])
        J = s[1]
        return CHANCE, [(prob, ('S', J, self.caps.roots[k][0])) for prob, k in self.chance[J]]


# --------------------------------------------------------------------------- solving and reconstruction

def reconstruct(index, p_inc, region, sub_index, sub_policy):
    """The original-game profile: the incumbent everywhere except the searcher's region rows present in the
    sub-game, which take the sub-game's deployed policy."""
    p = p_inc.copy()
    for key, j in sub_index.rows.items():
        if key in index.rows and sub_index.seats[j] == region.searcher:
            i = index.rows[key]
            if not region.inside[i]:
                raise AssertionError(f'sub-game row {key} lies outside the region')
            p[i] = sub_policy[j]
    return p


@dataclass
class Solve:
    policy: np.ndarray              # reconstructed original-game profile (searcher changed, opponent incumbent)
    gap: float                      # certified NashConv of the solved (sub-)game's average
    work: Work
    info: dict


def solve_game(game, frozen=None, tol=1e-10, iterations=None, method='pdcfr+', max_iterations=1 << 15,
               engine='compiled'):
    """Solve a protocol game: to a certified gap (iterations None) or for a fixed number of iterations."""
    ix = Index(game)
    s = Solver(game, ix, method, frozen=frozen, engine=engine)
    if iterations is None:
        gap = s.solve(tol=tol, max_iterations=max_iterations)
    else:
        s.run(iterations)
        gap = s.nashconv()[0]
    return ix, s, gap


def resolve(game, index, p_inc, region, caps_=None, tol=1e-10, iterations=None, method='pdcfr+', scale=None,
            allow_stale=False):
    work = Work()
    if caps_ is None:
        caps_ = caps(region, p_inc, work)
    elif not allow_stale:
        caps_.check(index, p_inc)
    gadget = ResolveGadget(game, caps_, scale)
    gix, solver, gap = solve_game(gadget, tol=tol, iterations=iterations, method=method)
    work.add(caps_.work).add(solver.work)
    p = reconstruct(index, p_inc, region, gix, solver.average())
    o = region.opponent
    seats = solver.nashconv()[1]
    value = seats[o]                                          # gadget BR value of the opponent vs the average
    floor = gadget.value_floor()
    e_s = (value - floor) * caps_.k / gadget.scale           # searcher-side gadget exploitability, base units
    e_o = (floor - (-seats[1 - o])) * caps_.k / gadget.scale   # opponent-side
    return Solve(p, gap, work, dict(gadget=gadget, index=gix, solver=solver, caps=caps_, e_s=e_s, e_o=e_o,
                                    types=len([t for t in caps_.types.values() if t['W'] > 0.]),
                                    iterations=solver.t))


def gifts(game, index, region, caps_, frontier, split=True):
    """Unnormalized lower-bound gifts per entry type (Brown & Sandholm 2017 s5): for each opponent ancestor
    sequence (I', a') of J, g = max_{a in A_z(I') + {a'}} CBV(I', a) - CBV(I', a'), terminal alternatives only.
    split=True shares each ancestor's gift among all frontier roots below it in proportion to their entry mass
    (so the shares sum to one); split=False gives every type the whole gift (unsafe: a counterexample only)."""
    o = region.opponent
    terminal = _terminal_actions(game, index, o)
    below = {}                                       # ancestor sequence -> total mass of frontier types below
    for R in frontier:
        c = caps_ if R is region else caps(R, _incumbent_of(caps_, index))
        for J, t in c.types.items():
            for seq in t['oseq']:
                below[seq] = below.get(seq, 0.) + t['W']
    out = {}
    for J, t in caps_.types.items():
        g = 0.
        for (i, a) in t['oseq']:
            alts = [b for b in range(index.counts[i]) if terminal[i][b]] + [a]
            gift = max(caps_.W_seq[i, b] for b in alts) - caps_.W_seq[i, a]
            if gift <= 0.:
                continue
            share = t['W'] / below[(i, a)] if split else 1.
            if split and not 0. <= share <= 1. + 1e-12:
                raise AssertionError('gift shares must not exceed the gift')
            g += gift * share
        out[J] = g
    return out


_INCUMBENT = {}


def _incumbent_of(caps_, index):
    return _INCUMBENT[caps_.digest]


def _terminal_actions(game, index, player):
    """terminal[i][a]: action a at row i of ``player`` leads to a terminal in every history of the row."""
    term = {}
    _recursion_guard()

    def visit(s):
        kind, payload = expand(game, s)
        if kind == TERMINAL:
            return
        kids = [c for _, c in payload] if kind == CHANCE else payload[1]
        if kind == player:
            i = index.rows[payload[0]]
            flags = [expand(game, c)[0] == TERMINAL for c in kids]
            term[i] = [x and y for x, y in zip(term.get(i, flags), flags)]
        for c in kids:
            visit(c)

    visit(game.root())
    return term


def maxmargin(game, index, p_inc, region, caps_=None, gift=None, tol=1e-10, iterations=None, method='pdcfr+'):
    """Maxmargin (gift None) or Reach-Maxmargin (gift: dict J -> unnormalized gift)."""
    work = Work()
    if caps_ is None:
        caps_ = caps(region, p_inc, work)
    else:
        caps_.check(index, p_inc)
    gadget = MarginGadget(game, caps_, gift)
    gix, solver, gap = solve_game(gadget, tol=tol, iterations=iterations, method=method)
    work.add(caps_.work).add(solver.work)
    p = reconstruct(index, p_inc, region, gix, solver.average())
    seats = solver.nashconv()[1]
    o = region.opponent
    # value to the opponent = -t; bracket from both averages
    t_upper = seats[1 - o]          # -(opponent value vs searcher BR) ... see below
    t_lower = -seats[o]
    return Solve(p, gap, work, dict(gadget=gadget, index=gix, solver=solver, caps=caps_,
                                    t_lower=t_lower, t_upper=t_upper, iterations=solver.t))


def pinning_types(game, index, p_inc, region, caps_, tol=1e-9, method='pdcfr+'):
    """Per entry type J: the bracket of t_J = max_y (cap_J - q_J(y)) / W_J (the type alone). A type pins the
    Maxmargin optimum at zero when its upper bound is <= tol (certified by the opponent's average)."""
    out = {}
    for J in caps_.types:
        if caps_.types[J]['W'] <= 0.:
            continue
        gadget = MarginGadget(game, caps_, None, only={J})
        gix, solver, gap = solve_game(gadget, tol=tol * 1e-2, method=method)
        seats = solver.nashconv()[1]
        o = region.opponent
        out[J] = (-seats[o], seats[1 - o], solver.work)
    return out


def joint(game, index, p_inc, regions, tol=1e-10, iterations=None, method='pdcfr+', max_iterations=1 << 15):
    """min over the searcher's region strategy of the opponent's full best-response value: the original game
    with the searcher frozen outside the regions (at the incumbent) and the opponent free everywhere."""
    s = regions[0].searcher
    inside = np.zeros(index.n, bool)
    for R in regions:
        inside |= R.inside
    frozen = {i: p_inc[i, :index.counts[i]] for i in range(index.n) if index.seats[i] == s and not inside[i]}
    solver = Solver(game, index, method, frozen=frozen)
    if iterations is None:
        gap = solver.solve(tol=tol, max_iterations=max_iterations)
    else:
        solver.run(iterations)
        gap = solver.nashconv()[0]
    avg = solver.average()
    p = p_inc.copy()
    rows = np.flatnonzero(inside & (index.seats == s))
    p[rows] = avg[rows]
    seats = solver.nashconv()[1]
    o = 1 - s
    return Solve(p, gap, solver.work, dict(solver=solver, upper=seats[o], lower=-seats[s],
                                           iterations=solver.t))
