# SPDX-License-Identifier: BSL-1.0
"""S9b.3/S9b.4/S9c: exact multi-valued frontiers as a game transformation (docs/s9-frontier.md).

Brown, Sandholm & Amos 2018 (App. C) depth-limited multi-valued leaves, written as a new procedural game:

* above the frontier (a public-state predicate) the augmented game is the original game;
* at a frontier history the searcher picks one continuation from its own portfolio (an artificial infoset keyed by
  the searcher's own information), then the rival picks one continuation plan (an artificial infoset keyed by the
  rival's own information); neither choice is observed by the other player and nothing is observed afterwards;
* the leaf value of (history, searcher continuation, rival plan) is an exact traversal of the original game below the
  frontier, chance enumerated.

One-option artificial nodes are no-ops and are elided (the single-valued control has no rival nodes).

Everything here is computed with this module's own traversals and the repository's game rules; the C5 reference code
is only a blueprint data source (`c5_blueprints`).

Protocol (the seam to `s9_procedural`): root(), actor(s) in {-2 chance, -1 terminal, 0, 1}, edges(s) -> [(prob, child)]
(prob = 1 at decision nodes), payoff(s) (player 0 units), info(s, p) -> p's information at s (any p), public(s).
"""

import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cfr_optimizer import SCHEDULES, apply_seat
import negamix_rules

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results' / 's9' / 'frontier'
C5_DIR = Path('/tmp/claude-0/-home-user-negamix/7565aad5-fc53-573d-b49d-592aeea46d0f/scratchpad/c5')


# ------------------------------------------------------------------------------------------ work counters

@dataclass
class Work:
    rounds: int = 0                  # strategic rounds (both seats updated once)
    history_visits: int = 0          # augmented-game histories visited by the optimizer
    leaf_visits: int = 0             # original-game histories visited by leaf-value traversals
    regret_rows: int = 0             # infoset rows updated by apply_seat
    chance_outcomes: int = 0         # chance edges followed (optimizer and leaf traversals)
    portfolio_evaluations: int = 0   # distinct (history, own continuation, rival plan) leaf values computed
    witness_visits: int = 0          # original-game histories visited by witness-generation best responses
    witness_traversals: int = 0
    reconstruction_rows: int = 0     # (infoset, portfolio element) terms in realization-weighted reconstruction

    def as_dict(self):
        return dict(self.__dict__)


# ------------------------------------------------------------------------------------------ protocol adapters

class RulesGame:
    """`negamix_rules` rules as a procedural game. State = (rule state, P0's own actions, P1's own actions)."""

    def __init__(self, rules, name=None):
        self.rules = negamix_rules.rules(rules) if isinstance(rules, str) else rules
        self.name = rules if isinstance(rules, str) else name
        self.units = float(self.rules.units)

    def root(self):
        return (self.rules.root, (), ())

    def actor(self, s):
        return s[0].actor

    def payoff(self, s):
        return s[0].payoff / self.units

    def public(self, s):
        return s[0].public

    def info(self, s, p):
        st = s[0]
        return (st.public, None if st.cards is None else st.cards[p], s[1 + p])

    def edges(self, s):
        st = s[0]
        out = []
        for a, (w, child) in enumerate(self.rules.edges(st)):
            if st.actor >= 0:
                own = [s[1], s[2]]
                own[st.actor] = own[st.actor] + (a,)
                out.append((1., (child, own[0], own[1])))
            else:
                out.append((float(w), (child, s[1], s[2])))
        return out


class MatrixRules(negamix_rules.Matrix):
    """A local hidden-first-move matrix game (e.g. RPS+, which the repository does not define)."""

    def __init__(self, payoff):
        self.payoff = np.asarray(payoff, float)
        self.root = negamix_rules.State(0)


RPS_PLUS = np.array([[0., -1., 2.], [1., 0., -2.], [-2., 2., 0.]])     # Brown, Sandholm & Amos 2018, Section 2


def ikey(game, s):
    p = game.actor(s)
    return (p, game.info(s, p))


# ------------------------------------------------------------------------------------------ exact traversals

def infosets(game):
    """Discovery-ordered infosets {(p, key): dict(n, parent)}; parent = (own previous ikey, action) or None.
    Raises on imperfect recall (an infoset reached under two own parent sequences) or inconsistent action counts."""
    out = {}

    def visit(s, last):
        a_ = game.actor(s)
        if a_ == -1:
            return
        edges = game.edges(s)
        if a_ == -2:
            for _, c in edges:
                visit(c, last)
            return
        k = ikey(game, s)
        if k not in out:
            out[k] = dict(n=len(edges), parent=last[a_])
        elif out[k]['parent'] != last[a_] or out[k]['n'] != len(edges):
            raise ValueError(f'imperfect recall or inconsistent actions at {k}')
        for a, (_, c) in enumerate(edges):
            nl = list(last)
            nl[a_] = (k, a)
            visit(c, tuple(nl))

    visit(game.root(), (None, None))
    return out


def expected(game, strategy, s=None, counter=None):
    """Exact expected player-0 payoff of the behaviour profile `strategy` {ikey: probs} from state s."""
    def visit(s):
        if counter is not None:
            counter[0] += 1
        a_ = game.actor(s)
        if a_ == -1:
            return game.payoff(s)
        v = 0.
        if a_ == -2:
            for w, c in game.edges(s):
                v += w * visit(c)
            return v
        pr = strategy[ikey(game, s)]
        for a, (_, c) in enumerate(game.edges(s)):
            if pr[a] > 0.:
                v += pr[a] * visit(c)
        return v
    return visit(game.root() if s is None else s)


def best_response(game, strategy, p, counter=None):
    """Exact best response of p against the other player's behaviour in `strategy` (p's entries are ignored).
    Returns (p's value, pure choice {ikey: action}, counterfactual action values {ikey: array}). Every p infoset is
    discovered, including those behind zero-probability opponent actions (their values are 0)."""
    sign = 1. if p == 0 else -1.
    q, parent, order = {}, {}, []
    root = [0.]

    def visit(s, w, last):
        if counter is not None:
            counter[0] += 1
        a_ = game.actor(s)
        if a_ == -1:
            v = sign * w * game.payoff(s)
            if last is None:
                root[0] += v
            else:
                q[last[0]][last[1]] += v
            return
        edges = game.edges(s)
        if a_ == -2:
            for prob, c in edges:
                visit(c, w * prob, last)
            return
        k = ikey(game, s)
        if a_ == p:
            if k not in q:
                q[k] = np.zeros(len(edges))
                parent[k] = last
                order.append(k)
            elif parent[k] != last:
                raise ValueError(f'imperfect recall at {k}')
            for a, (_, c) in enumerate(edges):
                visit(c, w, (k, a))
        else:
            pr = strategy[k]
            for a, (_, c) in enumerate(edges):
                visit(c, w * pr[a], last)

    visit(game.root(), 1., None)
    choice = {}
    for k in reversed(order):
        a = int(np.argmax(q[k]))
        choice[k] = a
        v = q[k][a]
        if parent[k] is None:
            root[0] += v
        else:
            q[parent[k][0]][parent[k][1]] += v
    return root[0], choice, q


def pure(choice, counts):
    return {k: np.eye(counts[k])[a] for k, a in choice.items()}


# ------------------------------------------------------------------------------------------ frontier types

@dataclass
class TypeTree:
    """One player's infosets below the frontier that share its frontier information (its type)."""
    key: tuple
    histories: list = field(default_factory=list)      # frontier states of this type
    infos: dict = field(default_factory=dict)          # ikey -> dict(n, parent) (parent None at a type root)

    def children(self, seq):
        return [k for k, v in self.infos.items() if v['parent'] == seq]

    def realization(self, plan):
        """Realization of every own sequence (ikey, a) relative to the frontier under behaviour `plan`."""
        r = {}
        for k, v in self.infos.items():                   # discovery order: parents first
            base = 1. if v['parent'] is None else r.get(v['parent'], 0.)
            pr = plan.get(k)
            for a in range(v['n']):
                r[(k, a)] = base * (0. if pr is None else pr[a]) if base > 0. else 0.
        return r

    def pure_plans(self):
        """All reduced pure plans (behaviour defined only on infosets the plan itself reaches)."""
        def options(k):
            out = []
            for a in range(self.infos[k]['n']):
                for rest in combine(self.children((k, a))):
                    out.append({k: a, **rest})
            return out

        def combine(roots):
            res = [{}]
            for k in roots:
                res = [{**x, **y} for x in res for y in options(k)]
            return res
        return [{k: np.eye(self.infos[k]['n'])[a] for k, a in plan.items()} for plan in combine(self.children(None))]

    def restrict(self, beh):
        return {k: np.asarray(beh[k], float) for k in self.infos if k in beh}

    def same(self, a, b, tol=1e-12):
        ra, rb = self.realization(a), self.realization(b)
        return all(abs(ra[x] - rb[x]) <= tol for x in ra)


class Frontier:
    """Frontier types of both players: frontier = first history whose public state satisfies `predicate` (terminal
    histories are left as they are)."""

    def __init__(self, base, predicate):
        self.base, self.predicate = base, predicate
        self.types = ({}, {})            # p -> {type key: TypeTree}
        self.prefix = ({}, {})           # p -> {ikey: n} above the frontier
        self.type_of = ({}, {})          # p -> {ikey below frontier: type key}
        self._walk(base.root())

    def at(self, s):
        return self.base.actor(s) != -1 and self.predicate(self.base.public(s))

    def _walk(self, s):
        b = self.base
        a_ = b.actor(s)
        if a_ == -1:
            return
        if self.at(s):
            for p in (0, 1):
                t = b.info(s, p)
                tree = self.types[p].setdefault(t, TypeTree(t))
                tree.histories.append(s)
                self._below(s, p, t, None)
            return
        edges = b.edges(s)
        if a_ >= 0:
            self.prefix[a_][ikey(b, s)] = len(edges)
        for _, c in edges:
            self._walk(c)

    def _below(self, s, p, t, last):
        b = self.base
        a_ = b.actor(s)
        if a_ == -1:
            return
        edges = b.edges(s)
        if a_ == p:
            k = ikey(b, s)
            tree = self.types[p][t]
            if self.type_of[p].setdefault(k, t) != t:
                raise ValueError(f'{k} below two frontier types')
            if k not in tree.infos:
                tree.infos[k] = dict(n=len(edges), parent=last)
            elif tree.infos[k]['parent'] != last:
                raise ValueError(f'imperfect recall below the frontier at {k}')
            for a, (_, c) in enumerate(edges):
                self._below(c, p, t, (k, a))
        else:
            for _, c in edges:
                self._below(c, p, t, last)

    def plans_from(self, p, beh):
        """Single-valued plan sets: each type's continuation of the behaviour `beh`."""
        return {t: [tree.restrict(beh)] for t, tree in self.types[p].items()}

    def complete(self, p):
        return {t: tree.pure_plans() for t, tree in self.types[p].items()}

    def bias_plans(self, p, beh, factor=5.):
        """Reference control (C5 part 4 own portfolio): the continuation plus, for each action index a, the
        continuation with action a's probability multiplied by `factor` at every own continuation infoset."""
        out = {}
        for t, tree in self.types[p].items():
            plans = [tree.restrict(beh)]
            width = max([v['n'] for v in tree.infos.values()], default=0)
            for a in range(width):
                bb = {}
                for k, v in tree.infos.items():
                    w = np.ones(v['n'])
                    if a < v['n']:
                        w[a] = factor
                    x = np.asarray(beh[k], float) * w
                    bb[k] = x / x.sum()
                plans.append(bb)
            out[t] = plans
        return out


# ------------------------------------------------------------------------------------------ the augmented game

class FrontierGame:
    """Augmented multi-valued frontier game for searcher s (a procedural game of the same protocol).

    own_plans[t] / rival_plans[t]: continuation plans ({ikey: probs} on the type's infosets) per frontier type."""

    def __init__(self, frontier, searcher, own_plans, rival_plans, work=None):
        self.F, self.base = frontier, frontier.base
        self.s, self.o = searcher, 1 - searcher
        self.own, self.rival = own_plans, rival_plans
        self.work = work if work is not None else Work()
        self.cache = {}
        for p, plans in ((self.s, own_plans), (self.o, rival_plans)):
            missing = set(frontier.types[p]) - set(plans)
            if missing:
                raise ValueError(f'no plans for {len(missing)} frontier types of player {p}')

    # state tags: ('pre', b), ('own', b), ('riv', b, c), ('leaf', b, c, t)
    def root(self):
        return self._enter(self.base.root())

    def _enter(self, b):
        if not self.F.at(b):
            return ('pre', b)
        if len(self.own[self.base.info(b, self.s)]) > 1:
            return ('own', b)
        return self._rival(b, 0)

    def _rival(self, b, c):
        if len(self.rival[self.base.info(b, self.o)]) > 1:
            return ('riv', b, c)
        return ('leaf', b, c, 0)

    def actor(self, x):
        tag = x[0]
        if tag == 'pre':
            return self.base.actor(x[1])
        return {'own': self.s, 'riv': self.o, 'leaf': -1}[tag]

    def public(self, x):
        return (x[0] if x[0] != 'pre' else 'pre', self.base.public(x[1]))

    def info(self, x, p):
        b = x[1]
        if x[0] == 'pre':
            return self.base.info(b, p)
        if x[0] == 'own':
            return ('own', self.base.info(b, p))
        # The searcher remembers its own continuation; the rival never observes it.
        own = x[2] if p == self.s else None
        if x[0] == 'riv':
            return ('riv', self.base.info(b, p), own)
        return ('leaf', self.base.info(b, p), own, x[3] if p == self.o else None)

    def edges(self, x):
        tag, b = x[0], x[1]
        if tag == 'pre':
            return [(w, self._enter(c)) for w, c in self.base.edges(b)]
        if tag == 'own':
            return [(1., self._rival(b, c)) for c in range(len(self.own[self.base.info(b, self.s)]))]
        if tag == 'riv':
            return [(1., ('leaf', b, x[2], t)) for t in range(len(self.rival[self.base.info(b, self.o)]))]
        return []

    def payoff(self, x):
        if x[0] == 'pre':
            return self.base.payoff(x[1])
        return self.leaf_value(x[1], x[2], x[3])

    def leaf_value(self, b, c, t):
        """Exact conditional value below frontier history b: own continuation c, rival plan t, chance enumerated."""
        key = (b, c, t)
        if key in self.cache:
            return self.cache[key]
        self.work.portfolio_evaluations += 1
        sp = self.own[self.base.info(b, self.s)][c]
        rp = self.rival[self.base.info(b, self.o)][t]
        base, work = self.base, self.work

        def visit(h):
            work.leaf_visits += 1
            a_ = base.actor(h)
            if a_ == -1:
                return base.payoff(h)
            edges = base.edges(h)
            v = 0.
            if a_ == -2:
                work.chance_outcomes += len(edges)
                for w, ch in edges:
                    v += w * visit(ch)
                return v
            pr = (sp if a_ == self.s else rp)[ikey(base, h)]
            for a, (_, ch) in enumerate(edges):
                if pr[a] > 0.:
                    v += pr[a] * visit(ch)
            return v
        self.cache[key] = v = visit(b)
        return v

    # ---- deployment: realization-weighted reconstruction in the original game
    def deploy(self, aug, fallback=None):
        """Original-game behaviour of the searcher from its augmented behaviour `aug` {augmented ikey: probs}:
        prefix infosets copied; below the frontier, each type's portfolio mixture is reconstructed with realization
        weights (select once, keep identity)."""
        s = self.s
        out = {k: np.asarray(aug[k], float) for k in self.F.prefix[s]}
        for t, tree in self.F.types[s].items():
            plans = self.own[t]
            lam = aug.get((s, ('own', t)), np.ones(1)) if len(plans) > 1 else np.ones(1)
            out.update(reconstruct(tree, plans, lam, self.work, fallback))
        return out


def reconstruct(tree, plans, lam, work=None, fallback=None):
    """Behaviour equivalent to selecting plan k with probability lam[k] at the frontier and keeping its identity:
    b(I, a) = sum_k lam_k R_k(I, a) / sum_k lam_k R_k(parent(I)). Zero-reach infosets take `fallback` (or the
    lam-weighted plan average, else uniform); they do not affect any value."""
    R = [tree.realization(p) for p in plans]
    out = {}
    for k, v in tree.infos.items():
        num = np.zeros(v['n'])
        den = 0.
        for lk, rk in zip(lam, R):
            if work is not None:
                work.reconstruction_rows += 1
            if lk <= 0.:
                continue
            par = 1. if v['parent'] is None else rk[v['parent']]
            den += lk * par
            num += lk * np.array([rk[(k, a)] for a in range(v['n'])])
        if den > 1e-300:
            out[k] = num / den
        elif fallback is not None and k in fallback:
            out[k] = np.asarray(fallback[k], float)
        else:
            avg = sum(lk * p[k] for lk, p in zip(lam, plans) if k in p)
            out[k] = avg / avg.sum() if np.ndim(avg) and avg.sum() > 0 else np.full(v['n'], 1. / v['n'])
    return out


def naive_average(tree, plans, lam):
    """The WRONG reconstruction (a failure fixture): independently average behaviour probabilities."""
    out = {}
    for k, v in tree.infos.items():
        acc = np.zeros(v['n'])
        for lk, p in zip(lam, plans):
            acc += lk * (p[k] if k in p else np.full(v['n'], 1. / v['n']))
        out[k] = acc / acc.sum()
    return out


# ------------------------------------------------------------------------------------------ procedural CFR+/PDCFR+

class ProceduralCFR:
    """Depth-first CFR over any protocol game with the repository's schedules (cfr_optimizer.apply_seat):
    alternating seats, current and average strategies kept separately (four_quadrant_cfr.procedural_round
    semantics: q[i, a] += (1 - 2 seat) chance reach_other v, weighted = p * own reach)."""

    def __init__(self, game, schedule='cfr+', work=None):
        self.game = game
        self.schedule = SCHEDULES[schedule]
        self.work = work if work is not None else Work()
        info = infosets(game)
        self.keys = list(info)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.counts = np.array([info[k]['n'] for k in self.keys], dtype=np.int64)
        self.seats = np.array([k[0] for k in self.keys], dtype=np.int64)
        self.parent = [(-1, -1) if info[k]['parent'] is None else (self.index[info[k]['parent'][0]],
                                                                   info[k]['parent'][1]) for k in self.keys]
        width = int(self.counts.max())
        p = np.zeros((len(self.keys), width))
        for i, n in enumerate(self.counts):
            p[i, :n] = 1. / n
        self.state = (p, np.zeros_like(p), np.zeros_like(p), np.zeros_like(p))   # current, regret, average, innovation
        self.t = 0

    def round(self):
        self.t += 1
        p = self.state[0]
        g, work, sch = self.game, self.work, self.schedule
        for seat in (0, 1):
            q = np.zeros_like(p)

            def visit(x, r0, r1, chance):
                work.history_visits += 1
                a_ = g.actor(x)
                if a_ == -1:
                    return g.payoff(x)
                edges = g.edges(x)
                v = 0.
                if a_ == -2:
                    work.chance_outcomes += len(edges)
                    for w, c in edges:
                        v += w * visit(c, r0, r1, chance * w)
                    return v
                i = self.index[ikey(g, x)]
                for a, (_, c) in enumerate(edges):
                    pa = p[i, a]
                    va = visit(c, r0 * pa, r1, chance) if a_ == 0 else visit(c, r0, r1 * pa, chance)
                    if a_ == seat:
                        q[i, a] += (1 - 2 * seat) * chance * (r1 if seat == 0 else r0) * va
                    v += pa * va
                return v
            visit(g.root(), 1., 1., 1.)
            own = np.ones(len(self.keys))
            for i, (j, a) in enumerate(self.parent):
                if j >= 0:
                    own[i] = own[j] * p[j, a]
            weighted = p * own[:, None]
            work.regret_rows += int((self.seats == seat).sum())
            apply_seat(*self.state, q, weighted, self.counts, self.seats, seat, sch.kind, sch.alpha, sch.beta,
                       sch.gamma, sch.damping, self.t, self.t)
        work.rounds += 1

    def behaviour(self, which='average'):
        arr = self.state[0] if which == 'current' else self.state[2]
        out = {}
        for i, k in enumerate(self.keys):
            x = np.maximum(arr[i, :self.counts[i]], 0.)
            out[k] = x / x.sum() if x.sum() > 0 else np.full(self.counts[i], 1. / self.counts[i])
        return out


def compile_protocol(game):
    """Materialize a protocol game as a generic_neural_tree tree (for cfr_optimizer.advance parity runs)."""
    from generic_neural_tree import Node, compile_tree
    index = {}

    def build(x):
        a_ = game.actor(x)
        if a_ == -1:
            return Node(-1, payoff=game.payoff(x))
        edges = tuple((w, build(c)) for w, c in game.edges(x))
        if a_ == -2:
            return Node(-2, edges)
        k = ikey(game, x)
        o = index.setdefault(k, len(index))
        return Node(a_, edges, info=k[1], observation=o, channel=0)
    root = build(game.root())
    tree = compile_tree(root, np.zeros((len(index), 1)), 1.)
    keys = [None] * len(index)
    for k, o in index.items():
        keys[o] = k
    # compile_tree numbers infosets in discovery order with groups (observation, 0)
    order = [keys[int(o)] for o, _ in tree.groups]
    return tree, order


# ------------------------------------------------------------------------------------------ LP oracle (fixtures)

def sequence_lp(game, s):
    """Fixture oracle: min over s's realization plan of the opponent's best-response value in `game` (any protocol
    game), by this module's own sequence-form construction (scipy HiGHS). Not a production path.
    Returns dict(value = opponent's optimal value, beh = s's behaviour {ikey: probs})."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    o = 1 - s
    seqs = ({(None,): 0}, {(None,): 0})
    iset_seqs = ({}, {})
    iset_parent = ({}, {})
    terms = []

    def visit(x, cp, last):
        a_ = game.actor(x)
        if a_ == -1:
            terms.append((cp, last[0], last[1], game.payoff(x)))
            return
        edges = game.edges(x)
        if a_ == -2:
            for w, c in edges:
                visit(c, cp * w, last)
            return
        k = ikey(game, x)
        if k not in iset_seqs[a_]:
            iset_parent[a_][k] = last[a_]
            iset_seqs[a_][k] = []
            for a in range(len(edges)):
                seqs[a_][(k, a)] = len(seqs[a_])
                iset_seqs[a_][k].append(seqs[a_][(k, a)])
        elif iset_parent[a_][k] != last[a_]:
            raise ValueError('imperfect recall')
        for a, (_, c) in enumerate(edges):
            nl = list(last)
            nl[a_] = seqs[a_][(k, a)]
            visit(c, cp, tuple(nl))
    visit(game.root(), 1., (0, 0))
    ns, no = len(seqs[s]), len(seqs[o])
    okeys = list(iset_seqs[o])
    zi = {k: j for j, k in enumerate(okeys)}
    nz = len(okeys)
    nv = ns + nz
    sign = 1. if o == 0 else -1.
    # g[sigma_o] = sum over terminals ending on sigma_o of sign*cp*u * x[sigma_s]
    G = {}
    for cp, s0, s1, u in terms:
        so, ss = (s0, s1) if o == 0 else (s1, s0)
        G[(so, ss)] = G.get((so, ss), 0.) + sign * cp * u
    children = {}
    for k, par in iset_parent[o].items():
        children.setdefault(par, []).append(k)
    rows, cols, vals = [], [], []
    r = 0
    gby = {}
    for (so, ss), v in G.items():
        gby.setdefault(so, []).append((ss, v))
    for k in okeys:
        for sg in iset_seqs[o][k]:
            for ss, v in gby.get(sg, []):
                rows.append(r); cols.append(ss); vals.append(v)
            for j in children.get(sg, []):
                rows.append(r); cols.append(ns + zi[j]); vals.append(1.)
            rows.append(r); cols.append(ns + zi[k]); vals.append(-1.)
            r += 1
    A_ub = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    c = np.zeros(nv)
    for ss, v in gby.get(0, []):
        c[ss] += v
    for j in children.get(0, []):
        c[ns + zi[j]] += 1.
    er, ec, ev = [0], [0], [1.]
    m = 1
    for k, sq in iset_seqs[s].items():
        er.append(m); ec.append(iset_parent[s][k]); ev.append(-1.)
        for x in sq:
            er.append(m); ec.append(x); ev.append(1.)
        m += 1
    A_eq = coo_matrix((ev, (er, ec)), shape=(m, nv)).tocsr()
    b_eq = np.zeros(m)
    b_eq[0] = 1.
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(r), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * ns + [(None, None)] * nz, method='highs')
    if res.status != 0:
        raise RuntimeError(res.message)
    x = np.maximum(res.x[:ns], 0.)
    beh = {}
    for k, sq in iset_seqs[s].items():
        tot = x[iset_parent[s][k]]
        n = len(sq)
        beh[k] = np.full(n, 1. / n) if tot <= 1e-14 else x[sq] / x[sq].sum()
    return dict(value=float(res.fun), beh=beh)


# ------------------------------------------------------------------------------------------ repo tree / native maps

class TreeMap:
    """Row maps from protocol ikeys to the repository's materialized tree (four_quadrant_cfr.materialized) and, for
    native games, to `module.game_info` rows, by a parallel walk (edge order and chance masses must agree)."""

    def __init__(self, name, base=None):
        from four_quadrant_cfr import materialized
        self.name = name
        self.base = base or RulesGame('kuhn13' if name == 'kuhn13' else name)
        self.tree = materialized(name)
        children, owners, info, chance = self.tree.data[0], self.tree.data[1], self.tree.data[2], self.tree.data[3]
        self.row = {}

        def walk(x, h):
            a_ = self.base.actor(x)
            if a_ != int(owners[h]):
                raise ValueError(f'actor mismatch at tree history {h}')
            if a_ == -1:
                if abs(self.base.payoff(x) - self.tree.data[4][h]) > 1e-12:
                    raise ValueError('payoff mismatch')
                return
            edges = self.base.edges(x)
            for a, (w, c) in enumerate(edges):
                hc = int(children[h, a])
                if hc < 0:
                    raise ValueError('edge count mismatch')
                if a_ == -2 and abs(chance[hc] / chance[h] - w) > 1e-12:
                    raise ValueError('chance mismatch')
                walk(c, hc)
            if a_ >= 0:
                k = ikey(self.base, x)
                if self.row.setdefault(k, int(info[h])) != int(info[h]):
                    raise ValueError(f'infoset map not injective at {k}')
        walk(self.base.root(), 0)
        self.keys = {r: k for k, r in self.row.items()}
        self.width = int(self.tree.data[-1])

    def policy(self, *strategies):
        p = np.zeros((len(self.tree.counts), self.width))
        for strat in strategies:
            for k, b in strat.items():
                if k in self.row:
                    p[self.row[k], :len(b)] = b
        missing = [r for r in range(len(p)) if p[r].sum() == 0.]
        if missing:
            raise ValueError(f'{len(missing)} rows without a behaviour')
        return p

    def best_responses(self, *strategies):
        from generic_neural_tree import best_responses
        return best_responses(self.policy(*strategies), self.tree.data)

    def native_rows(self, module):
        info = module.game_info(self.name)
        groups = [tuple(g) for g in np.asarray(info['groups'])]
        where = {g: i for i, g in enumerate(groups)}
        return np.array([where[tuple(g)] for g in self.tree.groups]), int(info['width'])

    def native_exploit(self, module, *strategies):
        perm, width = self.native_rows(module)
        p = self.policy(*strategies)
        out = np.zeros((len(perm), width))
        out[perm, :p.shape[1]] = p
        return float(module.exploit(self.name, np.ascontiguousarray(out)))


# ------------------------------------------------------------------------------------------ blueprints (C5 data)

KUHN_LABELS = {'': 'cb', 'c': 'cb', 'b': 'fc', 'cb': 'fc'}


def c5_blueprints(game, eps, seed):
    """C5 part 4 blueprints (default_rng(100 + seed), (1 - eps) eq + eps Dirichlet) mapped to protocol ikeys. The C5
    code is a data source only; the result is archived (results/s9/frontier/blueprints.npz)."""
    if str(C5_DIR) not in sys.path:
        sys.path.insert(0, str(C5_DIR))
    from c5_efg import EFG, Kuhn
    from c5_safe import noisy_blueprint
    n = {'kuhn': 3, 'kuhn13': 13}[game]
    G = _c5_cache.get(n)
    if G is None:
        G = EFG(Kuhn(n))
        _c5_cache[n] = G = (G, [G.equilibrium(0), G.equilibrium(1)])
    G, eq = G
    rng = np.random.default_rng(100 + seed)
    bp = [noisy_blueprint(G, 0, eq[0], eps, rng), noisy_blueprint(G, 1, eq[1], eps, rng)]
    out = []
    for p in (0, 1):
        beh = G.behaviour(p, bp[p])
        d = {}
        for i, I in enumerate(G.iset[p]):
            _, card, hist = I['key']
            pub, prev = [], ''
            for ch in hist:
                pub.append(KUHN_LABELS[prev].index(ch))
                prev += ch
            pub = tuple(pub)
            d[(p, (pub, card, pub[p::2]))] = np.asarray(beh[i], float)
        out.append(d)
    return out


_c5_cache = {}


def matrix_full_eq(base, p):
    """Player p's minimax behaviour in the original game (this module's LP)."""
    return sequence_lp(base, p)['beh']


# ------------------------------------------------------------------------------------------ solving and constraint generation

def reduced(tree, choice):
    """The reduced pure plan of a type from a pure choice {ikey: action} (only infosets the plan reaches)."""
    plan = {}
    stack = tree.children(None)
    while stack:
        k = stack.pop()
        a = choice[k]
        plan[k] = np.eye(tree.infos[k]['n'])[a]
        stack.extend(tree.children((k, a)))
    return plan


def solve(fg, solver='lp', rounds=1024, checkpoints=(), on_checkpoint=None):
    """Solve the augmented game for the searcher. solver: 'lp' (fixture oracle) or a cfr_optimizer schedule name
    ('cfr+', 'pdcfr+'), run with ProceduralCFR for `rounds` rounds; the AVERAGE strategy is deployed.
    Returns dict(beh = searcher's augmented behaviour, current = current behaviour or None, cfr = the solver)."""
    if solver == 'lp':
        sol = sequence_lp(fg, fg.s)
        return dict(beh=sol['beh'], current=None, lp_value=sol['value'], cfr=None)
    cfr = ProceduralCFR(fg, solver, fg.work)
    for t in range(1, rounds + 1):
        cfr.round()
        if t in checkpoints and on_checkpoint is not None:
            on_checkpoint(t, cfr)
    return dict(beh=cfr.behaviour('average'), current=cfr.behaviour('current'), lp_value=None, cfr=cfr)


def restricted_br(fg, beh):
    """The rival's best value in the augmented (restricted) game against the searcher's augmented behaviour."""
    return best_response(fg, beh, fg.o)[0]


def generate(F, s, own, start, solver='lp', rounds=1024, max_iter=50, tol=1e-10, work=None):
    """Cold-restart opponent constraint generation. Each iteration: build the augmented game for the current rival
    plan sets from scratch, solve it, reconstruct the candidate, compute the exact original-game rival best response,
    add each type's best-response continuation (reduced pure plan) if new, repeat. L = the rival's restricted best
    value against the candidate (= the restricted optimum for an exact solve), U = its exact original-game value."""
    work = work if work is not None else Work()
    o = 1 - s
    plans = {t: list(v) for t, v in start.items()}
    log = []
    x = None
    for it in range(max_iter):
        fg = FrontierGame(F, s, own, plans, work)
        sol = solve(fg, solver, rounds)
        x = fg.deploy(sol['beh'])
        L = restricted_br(fg, sol['beh'])
        cnt = [0]
        U, choice, _ = best_response(F.base, x, o, cnt)
        work.witness_visits += cnt[0]
        work.witness_traversals += 1
        rec = dict(iteration=it, plans=sum(len(v) for v in plans.values()), L=L, U=U, gap=U - L,
                   lp_value=sol['lp_value'], added=0)
        log.append(rec)
        if U - L < tol:
            break
        for t, tree in F.types[o].items():
            tau = reduced(tree, choice)
            if not any(tree.same(tau, p) for p in plans[t]):
                plans[t].append(tau)
                rec['added'] += 1
        if not rec['added']:
            break
    return x, log, plans


def certify(base, o, candidate, incumbent):
    """Exact acceptance: the rival's exact best-response value against candidate and incumbent (original game)."""
    Uc = best_response(base, candidate, o)[0]
    Ui = best_response(base, incumbent, o)[0]
    return dict(candidate=Uc, incumbent=Ui, delta=Uc - Ui, accept=bool(Uc <= Ui))


# ------------------------------------------------------------------------------------------ experiments

MATRICES = (('MP', 'pennies'), ('RPS', 'rps'), ('RPS*', 'perturbed'), ('RPS+', None))
KUHN_FRONTIER = {0: lambda pub: len(pub) >= 1, 1: lambda pub: len(pub) >= 2}   # after the searcher's first action
QUALITIES = (('weak', 1.), ('moderate', .3), ('strong', .03))


def _vec(beh):
    return {repr(k): np.asarray(v, float).tolist() for k, v in beh.items()}


def run_matrix():
    """Gates 1-3 on the hidden-first-move matrix games (searcher P0, frontier after its hidden move)."""
    out = {}
    for label, name in MATRICES:
        base = RulesGame(MatrixRules(RPS_PLUS), 'rps+') if name is None else RulesGame(name)
        F = Frontier(base, lambda pub: len(pub) >= 1)
        full0, full1 = sequence_lp(base, 0), sequence_lp(base, 1)
        Estar = full0['value']                                        # rival's value at equilibrium
        root = (0, ((), None, ()))
        n = F.prefix[0][root]
        own = F.plans_from(0, {})
        rec = dict(equilibrium=full0['beh'][root].tolist(), rival_value=Estar,
                   rival_plans=len(F.complete(1)[next(iter(F.types[1]))]))
        # single-valued leaves from the rival's equilibrium continuation: constant leaf values
        fg1 = FrontierGame(F, 0, own, F.plans_from(1, full1['beh']))
        rec['single_leaf_values'] = [fg1.leaf_value(h, 0, 0) for h in F.types[1][next(iter(F.types[1]))].histories]
        pure_rows = []
        for a in range(n):
            xa = {root: np.eye(n)[a]}
            pure_rows.append(dict(restricted_gap=restricted_br(fg1, xa) - Estar,
                                  exploitability=best_response(base, xa, 1)[0] - Estar))
        rec['single_pure_rows'] = pure_rows
        sol = solve(fg1, 'lp')
        rec['single_lp'] = dict(x=sol['beh'][root].tolist(), exploitability=best_response(base, sol['beh'], 1)[0] - Estar)
        for sch in ('cfr+', 'pdcfr+'):
            sol = solve(FrontierGame(F, 0, own, F.plans_from(1, full1['beh'])), sch, 256)
            rec[f'single_{sch}'] = dict(x=sol['beh'][root].tolist(),
                                        exploitability=best_response(base, sol['beh'], 1)[0] - Estar)
        # multi-valued: the rival chooses among all its pure continuations
        fgm = FrontierGame(F, 0, own, F.complete(1))
        sol = solve(fgm, 'lp')
        rec['multi_lp'] = dict(x=sol['beh'][root].tolist(), value=sol['lp_value'],
                               exploitability=best_response(base, sol['beh'], 1)[0] - Estar)
        for sch in ('cfr+', 'pdcfr+'):
            curve = []
            fgc = FrontierGame(F, 0, own, F.complete(1))
            sol = solve(fgc, sch, 4096, checkpoints={16, 64, 256, 1024, 4096}, on_checkpoint=lambda t, c: curve.append(
                dict(round=t, average_gap=restricted_br(fgc, c.behaviour('average')) - Estar,
                     current_gap=restricted_br(fgc, c.behaviour('current')) - Estar)))
            rec[f'multi_{sch}'] = dict(x=sol['beh'][root].tolist(), x_current=sol['current'][root].tolist(),
                                       exploitability=best_response(base, sol['beh'], 1)[0] - Estar, curve=curve,
                                       work=sol['cfr'].work.as_dict())
        uni = {k: np.full(t.infos[k]['n'], 1. / t.infos[k]['n']) for t in F.types[1].values() for k in t.infos}
        for solver in ('lp', 'pdcfr+'):
            w = Work()
            x, log, _ = generate(F, 0, own, F.plans_from(1, uni), solver=solver, rounds=4096, work=w)
            for r in log:
                r['exploitability'] = r['U'] - Estar
            rec[f'cg_{solver}'] = dict(log=log, x=x[root].tolist(), work=w.as_dict())
        out[label] = rec
    return out


def _score(M, cands, module):
    """NashConv of the profile (x0 from the P0 search, x1 from the P1 search) three ways: this module's best
    responses, the repository's best_responses, and 2 * native exploit (KP only)."""
    E = [best_response(M.base, cands[1 - o], o)[0] for o in (0, 1)]   # E[o] = rival o's value against searcher 1-o
    repo = M.best_responses(cands[0], cands[1])
    nat = 2. * M.native_exploit(module, cands[0], cands[1]) if module is not None else None
    return dict(E=[E[1], E[0]], nashconv=E[0] + E[1], repo=float(repo.sum()), native=nat)


def run_kuhn(name, rounds=1024, seeds=(0, 1, 2), checkpoints=(16, 64, 256, 1024, 4096), module=None,
             archive=None):
    """Gate 4, S9b.4 and S9c on KP3/KP13 with the C5 part 4 blueprints. Per (quality, seed) both seats search
    (searcher s, frontier after s's first action); candidates are scored as a profile."""
    M = TreeMap(name)
    base = M.base
    Fs = {s: Frontier(base, KUHN_FRONTIER[s]) for s in (0, 1)}
    full = {s: sequence_lp(base, s) for s in (0, 1)}
    out = dict(game=name, rounds=rounds, frontier='after the searcher\'s first action',
               types={s: dict(own=len(Fs[s].types[s]), rival=len(Fs[s].types[1 - s]),
                              rival_pure_plans=sorted({len(t.pure_plans()) for t in Fs[s].types[1 - s].values()}),
                              own_continuation_infosets=sum(len(t.infos) for t in Fs[s].types[s].values()))
                      for s in (0, 1)},
               full_rival_value=[full[s]['value'] for s in (0, 1)], qualities={})
    variants = ('blueprint', 'single_lp', 'single_pdcfr+', 'exact_lp', 'exact_cfr+', 'exact_pdcfr+',
                'exact_pdcfr+_current', 'cg_lp', 'own_portfolio_lp', 'own_portfolio_pdcfr+', 'full')
    for qual, eps in QUALITIES:
        Q = dict(eps=eps, seeds=[])
        for seed in seeds:
            bp = c5_blueprints(name, eps, seed)
            if archive is not None:
                archive[f'{name}/{qual}/{seed}/blueprint'] = M.policy(bp[0], bp[1])
            cands = {v: [None, None] for v in variants}
            searches = []
            for s in (0, 1):
                o, F = 1 - s, Fs[s]
                fixed, comp = F.plans_from(s, bp[s]), F.complete(o)
                rec = dict(seat=s, E_blueprint=best_response(base, bp[s], o)[0], E_full=full[s]['value'])
                cands['blueprint'][s] = bp[s]
                cands['full'][s] = full[s]['beh']
                # single-valued negative control
                fg = FrontierGame(F, s, fixed, F.plans_from(o, bp[o]))
                sol = solve(fg, 'lp')
                cands['single_lp'][s] = x = fg.deploy(sol['beh'])
                rec['single_lp'] = dict(L=sol['lp_value'], U=best_response(base, x, o)[0])
                fg = FrontierGame(F, s, fixed, F.plans_from(o, bp[o]))
                sol = solve(fg, 'pdcfr+', rounds)
                cands['single_pdcfr+'][s] = x = fg.deploy(sol['beh'])
                rec['single_pdcfr+'] = dict(L=restricted_br(fg, sol['beh']), U=best_response(base, x, o)[0],
                                            work=fg.work.as_dict())
                # exact multi-valued (complete rival plan sets), own continuation fixed
                fg = FrontierGame(F, s, fixed, comp)
                sol = solve(fg, 'lp')
                vR = sol['lp_value']
                cands['exact_lp'][s] = x = fg.deploy(sol['beh'])
                rec['exact_lp'] = dict(L=vR, U=best_response(base, x, o)[0],
                                       portfolio_limitation=vR - full[s]['value'])
                for sch in ('cfr+', 'pdcfr+'):
                    fg = FrontierGame(F, s, fixed, comp)
                    curve = []
                    sol = solve(fg, sch, rounds, checkpoints=set(checkpoints), on_checkpoint=lambda t, c, fg=fg: curve.append(
                        dict(round=t, average_gap=restricted_br(fg, c.behaviour('average')) - vR,
                             current_gap=restricted_br(fg, c.behaviour('current')) - vR)))
                    cands[f'exact_{sch}'][s] = x = fg.deploy(sol['beh'])
                    xc = fg.deploy(sol['current'])
                    if sch == 'pdcfr+':
                        cands['exact_pdcfr+_current'][s] = xc
                    rec[f'exact_{sch}'] = dict(L=restricted_br(fg, sol['beh']), U=best_response(base, x, o)[0],
                                               U_current=best_response(base, xc, o)[0], curve=curve,
                                               work=fg.work.as_dict())
                # cold constraint generation from the single-valued plan sets
                w = Work()
                x, log, plans = generate(F, s, fixed, F.plans_from(o, bp[o]), work=w)
                cands['cg_lp'][s] = x
                rec['cg_lp'] = dict(iterations=len(log), witnesses=sum(r['added'] for r in log), log=log,
                                    U=log[-1]['U'], work=w.as_dict(), certificate=certify(base, o, x, bp[s]))
                # searcher-side portfolio (reference control): blueprint + biased variants x5, rival exact
                own = F.bias_plans(s, bp[s])
                fg = FrontierGame(F, s, own, comp)
                sol = solve(fg, 'lp')
                cands['own_portfolio_lp'][s] = x = fg.deploy(sol['beh'])
                rec['own_portfolio_lp'] = dict(L=sol['lp_value'], U=best_response(base, x, o)[0],
                                               portfolio_limitation=sol['lp_value'] - full[s]['value'],
                                               plans_per_type=sorted({len(v) for v in own.values()}))
                fg = FrontierGame(F, s, own, comp)
                sol = solve(fg, 'pdcfr+', rounds)
                cands['own_portfolio_pdcfr+'][s] = x = fg.deploy(sol['beh'])
                rec['own_portfolio_pdcfr+'] = dict(L=restricted_br(fg, sol['beh']), U=best_response(base, x, o)[0],
                                                   work=fg.work.as_dict())
                searches.append(rec)
            scores = {v: _score(M, cands[v], module) for v in variants}
            if archive is not None:
                for v in variants:
                    archive[f'{name}/{qual}/{seed}/{v}'] = M.policy(cands[v][0], cands[v][1])
            Q['seeds'].append(dict(seed=seed, searches=searches, scores=scores))
        nc_bp = np.array([r['scores']['blueprint']['nashconv'] for r in Q['seeds']])
        Q['NC_blueprint'] = float(nc_bp.mean())
        Q['dNC'] = {v: float(np.mean([r['scores'][v]['nashconv'] for r in Q['seeds']]) - nc_bp.mean())
                    for v in variants if v != 'blueprint'}
        Q['single_worse'] = int(sum(rec['single_lp']['U'] > rec['E_blueprint'] + 1e-12
                                    for r in Q['seeds'] for rec in r['searches']))
        Q['cg'] = [(rec['cg_lp']['iterations'], rec['cg_lp']['witnesses']) for r in Q['seeds'] for rec in r['searches']]
        Q['score_agreement'] = max(max(abs(sc['nashconv'] - sc['repo']),
                                       0. if sc['native'] is None else abs(sc['nashconv'] - sc['native']))
                                   for r in Q['seeds'] for sc in r['scores'].values())
        out['qualities'][qual] = Q
    return out


def main():
    from argparse import ArgumentParser
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('task', choices=('matrix', 'kuhn', 'kuhn13'))
    ap.add_argument('--rounds', type=int, default=1024)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.task == 'matrix':
        res = run_matrix()
    else:
        from native_provider import load_module
        archive = {}
        res = run_kuhn(args.task, rounds=args.rounds, module=load_module(), archive=archive)
        np.savez_compressed(RESULTS / f'{args.task}_strategies.npz', **archive)
    (RESULTS / f'{args.task}.json').write_text(json.dumps(res, indent=1, default=_json) + '\n')
    print(json.dumps(summary(args.task, res), indent=1, default=_json))


def _json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {repr(k): v for k, v in x.items()}
    return repr(x)


def summary(task, res):
    if task == 'matrix':
        return {g: dict(single_pure_rows=[round(r['exploitability'], 4) for r in v['single_pure_rows']],
                        multi=[round(a, 4) for a in v['multi_lp']['x']],
                        cg=[(r['plans'], round(r['gap'], 4), round(r['exploitability'], 4)) for r in v['cg_lp']['log']])
                for g, v in res.items()}
    return {q: dict(NC_bp=round(v['NC_blueprint'], 4), dNC={k: round(x, 4) for k, x in v['dNC'].items()},
                    single_worse=v['single_worse'], cg=v['cg'], agreement=v['score_agreement'])
            for q, v in res['qualities'].items()}


if __name__ == '__main__':
    main()
