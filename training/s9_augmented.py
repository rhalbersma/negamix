# SPDX-License-Identifier: BSL-1.0
"""S9b: the augmented multi-valued frontier game (docs/c5-procedural-frontier.md §1a) as ordinary game rules, solved
by the repository's unchanged procedural CFR+/PDCFR+ (`four_quadrant_cfr.procedural_round` over
`negamix_implicit.ImplicitGame`). See docs/s9b-procedural-parity.md.

Construction (searcher s, rival o, frontier = first history whose public state satisfies a predicate):
* above the frontier: the original game;
* at a frontier history h: the searcher picks portfolio member k at (s, J_s), then the rival picks witness j at
  (o, J_o), then a terminal with payoff v(h; k, j) from a cached continuation evaluator (chance enumerated);
* types J_p = player p's frontier information = (private state, own prefix sequence, frontier public state), i.e. the
  full original information key, so the private state is included even when p has not acted (the §1a erratum);
* information keys of the augmented rules are ImplicitGame's (public path, private channel). The artificial nodes get
  their own public paths (h's public path + a marker that does not depend on k or j); the private channel of player p
  is an interned id of p's original information key. Hence the rival's key never contains k, the searcher's never
  contains j, and each new infoset refines only its owner's original information.
* One-option artificial nodes are elided (they are no-ops).

Deployment (§2a): prefix rows from the averaged behaviour; the continuation is the realization-weighted mixture of the
portfolio with weights lambda_bar(k | J_s); zero-reach descendants are completed with the blueprint (recorded).

Nothing here imports or copies C5 code. Blueprints follow the C5 *definition* (equilibrium behaviour mixed with
Dirichlet noise drawn from default_rng(100 + seed) in information-set discovery order), reimplemented on our own LP.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

import negamix_rules
from negamix_implicit import ImplicitGame
from negamix_rules import State

AGG = ('b', 'r')


# ------------------------------------------------------------------------------------------ original-game protocol

class BaseGame:
    """Protocol over any `negamix_rules`-style rules object. State = (rule state, P0's own actions, P1's own actions).
    info(s, p) = (public, p's private card or None, p's own actions): p's full information at s (any p)."""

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

    def edges(self, s, public_only=False):
        st = s[0]
        out = []
        for a, (w, child) in enumerate(self.rules.edges(st, public_only) if public_only else self.rules.edges(st)):
            if st.actor >= 0:
                own = [s[1], s[2]]
                own[st.actor] = own[st.actor] + (a,)
                out.append((1., (child, own[0], own[1])))
            else:
                out.append((float(w), (child, s[1], s[2])))
        return out


class MatrixRules(negamix_rules.Matrix):
    """A local hidden-first-move matrix game (for matrices the repository does not define)."""

    def __init__(self, payoff):
        self.payoff = np.asarray(payoff, float)
        self.root = State(0)


def ikey(game, s):
    p = game.actor(s)
    return (p, game.info(s, p))


# ------------------------------------------------------------------------------------------ exact traversals

def infosets(game):
    """Discovery-ordered infosets {(p, key): dict(n, parent)} (parent = previous own (ikey, action) or None).
    Raises on imperfect recall or inconsistent action counts."""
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


def expected(game, strategy, s=None):
    """Exact expected player-0 payoff of the behaviour profile `strategy` {ikey: probs}."""
    def visit(s):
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
    """Exact best response of p against the other player's behaviour in `strategy`.
    Returns (p's value, pure choice {ikey: action}, counterfactual action values {ikey: array})."""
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


def sequence_lp(game, s):
    """Secondary fixture oracle (not a production path): min over s's realization plan of the opponent's best-response
    value in any protocol game, from this module's own sequence-form construction (scipy HiGHS). The primary oracle is
    agent A's `s9_lp`. Returns dict(value = opponent's optimal value, beh = s's behaviour {ikey: probs})."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    o = 1 - s
    seqs = ({}, {})
    nseq = [1, 1]
    iset_seqs, iset_parent = ({}, {}), ({}, {})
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
            iset_seqs[a_][k] = list(range(nseq[a_], nseq[a_] + len(edges)))
            nseq[a_] += len(edges)
        elif iset_parent[a_][k] != last[a_]:
            raise ValueError('imperfect recall')
        for a, (_, c) in enumerate(edges):
            nl = list(last)
            nl[a_] = iset_seqs[a_][k][a]
            visit(c, cp, tuple(nl))
    visit(game.root(), 1., (0, 0))
    ns = nseq[s]
    okeys = list(iset_seqs[o])
    zi = {k: j for j, k in enumerate(okeys)}
    nz = len(okeys)
    sign = 1. if o == 0 else -1.
    gby = {}
    for cp, s0, s1, u in terms:
        so, ss = (s0, s1) if o == 0 else (s1, s0)
        gby.setdefault(so, {})
        gby[so][ss] = gby[so].get(ss, 0.) + sign * cp * u
    children = {}
    for k, par in iset_parent[o].items():
        children.setdefault(par, []).append(k)
    rows, cols, vals = [], [], []
    r = 0
    for k in okeys:
        for sg in iset_seqs[o][k]:
            for ss, v in gby.get(sg, {}).items():
                rows.append(r); cols.append(ss); vals.append(v)
            for j in children.get(sg, []):
                rows.append(r); cols.append(ns + zi[j]); vals.append(1.)
            rows.append(r); cols.append(ns + zi[k]); vals.append(-1.)
            r += 1
    c = np.zeros(ns + nz)
    for ss, v in gby.get(0, {}).items():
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
    b_eq = np.zeros(m)
    b_eq[0] = 1.
    res = linprog(c, A_ub=coo_matrix((vals, (rows, cols)), shape=(r, ns + nz)).tocsr(), b_ub=np.zeros(r),
                  A_eq=coo_matrix((ev, (er, ec)), shape=(m, ns + nz)).tocsr(), b_eq=b_eq,
                  bounds=[(0, None)] * ns + [(None, None)] * nz, method='highs')
    if res.status != 0:
        raise RuntimeError(res.message)
    x = np.maximum(res.x[:ns], 0.)
    beh = {}
    for k, sq in iset_seqs[s].items():
        tot = x[iset_parent[s][k]]
        beh[k] = np.full(len(sq), 1. / len(sq)) if tot <= 1e-14 else x[sq] / x[sq].sum()
    return dict(value=float(res.fun), beh=beh)


# ------------------------------------------------------------------------------------------ frontier types

@dataclass
class TypeTree:
    """A player's infosets below the frontier that share its frontier information J (its type)."""
    key: tuple
    histories: list = field(default_factory=list)
    infos: dict = field(default_factory=dict)          # ikey -> dict(n, parent); parent None at a type root

    def children(self, seq):
        return [k for k, v in self.infos.items() if v['parent'] == seq]

    def realization(self, plan):
        """Own reach of every sequence (ikey, a) from J under behaviour `plan` (rho_k of §2a, times pi_k(a|I))."""
        r = {}
        for k, v in self.infos.items():                   # discovery order: parents first
            base = 1. if v['parent'] is None else r.get(v['parent'], 0.)
            pr = plan.get(k)
            for a in range(v['n']):
                r[(k, a)] = base * pr[a] if (base > 0. and pr is not None) else 0.
        return r

    def pure_plans(self):
        """All reduced pure plans (defined on the infosets the plan itself reaches)."""
        def options(k):
            return [{k: a, **rest} for a in range(self.infos[k]['n']) for rest in combine(self.children((k, a)))]

        def combine(roots):
            res = [{}]
            for k in roots:
                res = [{**x, **y} for x in res for y in options(k)]
            return res
        return [{k: np.eye(self.infos[k]['n'])[a] for k, a in plan.items()} for plan in combine(self.children(None))]

    def restrict(self, beh):
        return {k: np.asarray(beh[k], float) for k in self.infos if k in beh}


class Frontier:
    """Types of both players at the frontier = first history whose public state satisfies `predicate` (terminal
    histories stay terminal). Type key = the player's full original information there (§1a with the erratum)."""

    def __init__(self, base, predicate):
        self.base, self.predicate = base, predicate
        self.types = ({}, {})
        self.prefix = ({}, {})
        self.type_of = ({}, {})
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
                self.types[p].setdefault(t, TypeTree(t)).histories.append(s)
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
                raise ValueError(f'{k} lies below two frontier types')
            if k not in tree.infos:
                tree.infos[k] = dict(n=len(edges), parent=last)
            elif tree.infos[k]['parent'] != last:
                raise ValueError(f'imperfect recall below the frontier at {k}')
            for a, (_, c) in enumerate(edges):
                self._below(c, p, t, (k, a))
        else:
            for _, c in edges:
                self._below(c, p, t, last)

    def single(self, p, beh):
        """{bp}: each type's continuation of the behaviour `beh`."""
        return {t: [tree.restrict(beh)] for t, tree in self.types[p].items()}

    def complete(self, p):
        return {t: tree.pure_plans() for t, tree in self.types[p].items()}

    def label_portfolio(self, p, beh, labels, factor=5.):
        """The fixtures' Pluribus-style portfolio (C5 definition): [beh] + one variant per action-label group, the
        groups being each non-aggressive label and the aggressive group {'b', 'r'}, labels collected over ALL of p's
        infosets in the game; a variant multiplies its group's probabilities by `factor` at the type's continuation
        infosets and renormalizes. A variant whose group is absent there duplicates `beh` (kept, as defined).
        Types without own continuation infosets get the single empty plan."""
        all_labels = sorted({a for k in infosets(self.base) if k[0] == p for a in labels(k)})
        groups = [[a] for a in all_labels if a not in AGG] + [[a for a in all_labels if a in AGG]]
        out = {}
        for t, tree in self.types[p].items():
            if not tree.infos:
                out[t] = [{}]
                continue
            plans = [tree.restrict(beh)]
            for grp in groups:
                bb = {}
                for k in tree.infos:
                    w = np.array([factor if a in grp else 1. for a in labels(k)])
                    x = np.asarray(beh[k], float) * w
                    bb[k] = x / x.sum()
                plans.append(bb)
            out[t] = plans
        return out


def kuhn_labels(k):
    """Action labels of the repository's Kuhn rules: check/bet ('c', 'b') before a bet, fold/call ('f', 'c') after."""
    public = k[1][0]
    return ['f', 'c'] if (len(public) >= 1 and public[-1] == 1) else ['c', 'b']


def matrix_labels(k, n=3):
    return [str(a) for a in range(n)]


# ------------------------------------------------------------------------------------------ continuation evaluator

@dataclass
class Counters:
    prefix_visits: int = 0          # augmented histories above the frontier visited by the optimizer traversals
    frontier_visits: int = 0        # artificial nodes and frontier terminals visited by the optimizer traversals
    regret_rows: int = 0            # information-set rows updated by apply_seat
    cache_fills: int = 0            # continuation evaluations computed (v(h; k, j) cache misses)
    cache_hits: int = 0             # continuation evaluations served from the cache
    fill_histories: int = 0         # original histories visited by the fills
    chance_outcomes: int = 0        # chance edges enumerated in fills

    def as_dict(self):
        return dict(self.__dict__, history_visits=self.prefix_visits + self.frontier_visits)


class Continuation:
    """v(h; k, j): exact expected original payoff below frontier history h under (pi_k for s, tau_j for o), chance
    enumerated, cached by (h, k, j). Values are in the rules' raw units."""

    def __init__(self, base, s, portfolio, witnesses, counters):
        self.base, self.s, self.o = base, s, 1 - s
        self.portfolio, self.witnesses, self.c = portfolio, witnesses, counters
        self.cache = {}

    def __call__(self, h, k, j):
        key = (h, k, j)
        v = self.cache.get(key)
        if v is not None:
            self.c.cache_hits += 1
            return v
        self.c.cache_fills += 1
        b = self.base
        sp = self.portfolio[b.info(h, self.s)][k]
        rp = self.witnesses[b.info(h, self.o)][j]

        def visit(x):
            self.c.fill_histories += 1
            a_ = b.actor(x)
            if a_ == -1:
                return x[0].payoff
            edges = b.edges(x)
            v = 0.
            if a_ == -2:
                self.c.chance_outcomes += len(edges)
                for w, c in edges:
                    v += w * visit(c)
                return v
            pr = (sp if a_ == self.s else rp)[ikey(b, x)]
            for a, (_, c) in enumerate(edges):
                if pr[a] > 0.:
                    v += pr[a] * visit(c)
            return v
        self.cache[key] = v = visit(h)
        return v


# ------------------------------------------------------------------------------------------ the augmented rules

class AugmentedRules:
    """The §1a augmented game as `negamix_rules`-style rules (root, units, edges(state, public_only)).
    State.data = (tag, h, k): tag 'pre' (original history h), 'own' (searcher's choice at h), 'riv' (rival's choice at
    h after the searcher's private choice k), 'leaf'. State.cards = interned private channels of both players (their
    original information keys); artificial public paths are h's public path + markers independent of k and j.
    `leak` (tests only) builds a deliberately wrong variant: 'k' puts k into the rival's channel, 'card' puts the
    searcher's information into the rival's channel."""

    S_MARK, W_MARK, T_MARK = '|s', '|w', '|t'

    def __init__(self, frontier, s, portfolio, witnesses, counters=None, leak=None):
        self.F, self.base = frontier, frontier.base
        self.s, self.o = s, 1 - s
        self.portfolio, self.witnesses = portfolio, witnesses
        self.c = counters if counters is not None else Counters()
        self.value = Continuation(self.base, s, portfolio, witnesses, self.c)
        self.units = self.base.units
        self.leak = leak
        self.channels = {}
        for p, plans in ((s, portfolio), (self.o, witnesses)):
            missing = set(frontier.types[p]) - set(plans)
            if missing:
                raise ValueError(f'no plans for {len(missing)} frontier types of player {p}')
        self.root = self._state(self.base.root(), False)

    def channel(self, info):
        return self.channels.setdefault(info, len(self.channels))

    def _cards(self, h, k=None, rival_node=False):
        c = [self.channel(self.base.info(h, p)) for p in (0, 1)]
        if rival_node and self.leak == 'k':
            c[self.o] = self.channel((self.base.info(h, self.o), 'k', k))
        if rival_node and self.leak == 'card':
            c[self.o] = self.channel((self.base.info(h, self.o), self.base.info(h, self.s)))
        return tuple(c)

    def _state(self, h, public_only):
        b = self.base
        cards = None if public_only else self._cards(h)
        if not self.F.at(h):
            payoff = h[0].payoff if b.actor(h) == -1 else 0.
            return State(b.actor(h), b.public(h), cards, ('pre', h, None), payoff)
        if public_only or len(self.portfolio[b.info(h, self.s)]) > 1:
            return State(self.s, b.public(h) + (self.S_MARK,), cards, ('own', h, None))
        return self._rival(h, 0, public_only)

    def _rival(self, h, k, public_only):
        b = self.base
        if public_only or len(self.witnesses[b.info(h, self.o)]) > 1:
            cards = None if public_only else self._cards(h, k, True)
            return State(self.o, b.public(h) + (self.S_MARK, self.W_MARK), cards, ('riv', h, k))
        return self._leaf(h, k, 0, public_only)

    def _leaf(self, h, k, j, public_only):
        public = self.base.public(h) + (self.S_MARK, self.W_MARK, self.T_MARK)
        if public_only:
            return State(-1, public, None, ('leaf', h, None))
        return State(-1, public, self._cards(h), ('leaf', h, (k, j)), self.value(h, k, j))

    def edges(self, state, public_only=False):
        tag, h, k = state.data
        if tag == 'pre':
            for w, c in self.base.edges(h, public_only):
                yield w, self._state(c, public_only)
        elif tag == 'own':
            n = 1 if public_only else len(self.portfolio[self.base.info(h, self.s)])
            for kk in range(n):
                yield 1., self._rival(h, kk, public_only)
        elif tag == 'riv':
            n = 1 if public_only else len(self.witnesses[self.base.info(h, self.o)])
            for j in range(n):
                yield 1., self._leaf(h, k, j, public_only)


class AugmentedGame(ImplicitGame):
    """ImplicitGame over the augmented rules (unchanged traversal); `child` additionally counts optimizer visits."""

    path_radix = 256

    def __init__(self, rules):
        self.counting = False
        super().__init__(rules)
        self.counting = True
        self.rows = self._row_records()

    def child(self, ctx, a, edge):
        out = super().child(ctx, a, edge)
        if self.counting:
            if out.state.data[0] == 'pre':
                self.rules.c.prefix_visits += 1
            else:
                self.rules.c.frontier_visits += 1
        return out

    def _row_records(self):
        """row -> (tag, owner, owner's original information key) and the histories of every row."""
        self.counting = False
        rec, hist = {}, {}
        base = self.rules.base

        def visit(ctx):
            st = ctx.state
            if st.actor == -1:
                return
            if st.actor >= 0:
                i = self.info(ctx)
                tag, h, k = st.data
                rec.setdefault(i, (tag, st.actor, base.info(h, st.actor)))
                hist.setdefault(i, []).append((h, k))
            for child in self.children(ctx):
                visit(child)
        visit(self.root)
        self.histories = hist
        self.counting = True
        return rec


# ------------------------------------------------------------------------------------------ solving

def initial(game):
    from four_quadrant_cfr import initial as init
    return init(game.counts, game.width)


def run(game, schedule, rounds, checkpoints=(), on_checkpoint=None, state=None):
    """The repository's procedural CFR (four_quadrant_cfr.procedural_round, unchanged) for `rounds` rounds."""
    from cfr_optimizer import SCHEDULES
    from four_quadrant_cfr import procedural_round
    state = initial(game) if state is None else state
    sch = SCHEDULES[schedule]
    c = game.rules.c
    for t in range(1, rounds + 1):
        c.prefix_visits += 2                   # the two root visits per round (one per seat)
        procedural_round(game, state, sch, t)
        c.regret_rows += len(game.counts)      # each row is updated once per round (by its own seat)
        if t in checkpoints and on_checkpoint is not None:
            on_checkpoint(t, state)
    return state


def normalized(arr, counts):
    out = np.zeros_like(arr)
    for i, n in enumerate(counts):
        x = np.maximum(arr[i, :n], 0.)
        out[i, :n] = x / x.sum() if x.sum() > 0 else 1. / n
    return out


def augmented_behaviour(game, policy_rows, player):
    """Augmented behaviour of `player` keyed (tag, original info key) from a policy array."""
    out = {}
    for i, (tag, p, info) in game.rows.items():
        if p == player:
            out[(tag, info)] = policy_rows[i, :game.counts[i]].copy()
    return out


def reconstruct(tree, plans, lam, fallback=None):
    """§2a realization-weighted mixture: b(a|I) = sum_k lam_k rho_k(I) pi_k(a|I) / sum_k lam_k rho_k(I). Zero-reach
    infosets take `fallback` (the blueprint), else the lam-weighted plans without the rho factor, else uniform."""
    R = [tree.realization(p) for p in plans]
    out, completed = {}, []
    for k, v in tree.infos.items():
        num = np.zeros(v['n'])
        den = 0.
        for lk, rk in zip(lam, R):
            if lk <= 0.:
                continue
            par = 1. if v['parent'] is None else rk[v['parent']]
            den += lk * par
            num += lk * np.array([rk[(k, a)] for a in range(v['n'])])
        if den > 1e-300:
            out[k] = num / den
            continue
        completed.append(k)
        if fallback is not None and k in fallback:
            out[k] = np.asarray(fallback[k], float)
        else:
            avg = sum((lk * p[k] for lk, p in zip(lam, plans) if k in p), np.zeros(v['n']))
            out[k] = avg / avg.sum() if avg.sum() > 0 else np.full(v['n'], 1. / v['n'])
    return out, completed


def naive_average(tree, plans, lam):
    """WRONG reconstruction (failure fixture F71): independent per-infoset averaging of behaviour probabilities."""
    out = {}
    for k, v in tree.infos.items():
        acc = sum((lk * (p[k] if k in p else np.full(v['n'], 1. / v['n'])) for lk, p in zip(lam, plans)),
                  np.zeros(v['n']))
        out[k] = acc / acc.sum()
    return out


def deploy(rules, aug_beh, fallback=None):
    """Original-game behaviour of the searcher from its augmented behaviour {(tag, info): probs}."""
    s, F = rules.s, rules.F
    out = {k: np.asarray(aug_beh[('pre', k[1])], float) for k in F.prefix[s]}
    completed = []
    for t, tree in F.types[s].items():
        plans = rules.portfolio[t]
        lam = aug_beh.get(('own', t), np.ones(1)) if len(plans) > 1 else np.ones(1)
        b, comp = reconstruct(tree, plans, lam, fallback)
        out.update(b)
        completed += comp
    return out, completed


# ------------------------------------------------------------------------------------------ blueprints

def blueprint(base, eps, seed, eq=None):
    """C5 fixture definition, reimplemented: per player p = 0, 1 (in that order), for each of p's infosets in
    discovery order, (1 - eps) * minimax behaviour + eps * Dirichlet(1), drawn from default_rng(100 + seed). The
    minimax behaviour is this module's LP solution (zero-reach rows uniform), or eq[p] ({ikey: behaviour}) when
    given: e.g. C5's equilibrium vertex, read as data through agent A's mapper (s9_blueprints)."""
    rng = np.random.default_rng(100 + seed)
    order = list(infosets(base))
    out = []
    for p in (0, 1):
        eq_p = sequence_lp(base, p)['beh'] if eq is None else eq[p]
        d = {}
        for k in order:
            if k[0] == p:
                b = eq_p[k]
                d[k] = (1 - eps) * b + eps * rng.dirichlet(np.ones(len(b)))
        out.append(d)
    return out


def mixture_value(base, F, rules, aug, y):
    """Mixture value against the rival behaviour y: prefix from aug; at each searcher frontier type, member k with
    probability lambda_k, each member played with its identity kept (one expected-value pass per member)."""
    s = rules.s
    prefix = {k: np.asarray(aug[('pre', k[1])], float) for k in F.prefix[s]}

    def visit(h):
        if F.at(h):
            t = base.info(h, s)
            plans = rules.portfolio[t]
            lam = aug.get(('own', t), np.ones(1)) if len(plans) > 1 else np.ones(1)
            return sum(l * expected(base, {**y, **_unreached_uniform(F, s, t), **plans[k]}, h)
                       for k, l in enumerate(lam) if l > 0)
        a_ = base.actor(h)
        if a_ == -1:
            return base.payoff(h)
        v = 0.
        for a, (w, c) in enumerate(base.edges(h)):
            pr = w if a_ == -2 else (prefix if a_ == s else y)[(a_, base.info(h, a_))][a]
            if pr > 0:
                v += pr * visit(c)
        return v
    return visit(base.root())


def _unreached_uniform(F, s, t):
    """Uniform rows for type t's infosets a member does not define (they are unreached under that member)."""
    return {k: np.full(v['n'], 1. / v['n']) for k, v in F.types[s][t].infos.items()}


# ------------------------------------------------------------------------------------------ repository tree map

class TreeMap:
    """Row map from BaseGame ikeys to `four_quadrant_cfr.materialized(name)` by a parallel walk (edge order, chance
    masses and payoffs must agree), for the repository's `generic_neural_tree.best_responses` cross-check."""

    def __init__(self, name, base=None):
        from four_quadrant_cfr import materialized
        self.base = base or BaseGame(name)
        self.tree = materialized(name)
        children, owners, info, chance, payoff = self.tree.data[:5]
        self.row = {}

        def walk(x, h):
            a_ = self.base.actor(x)
            if a_ != int(owners[h]):
                raise ValueError('actor mismatch')
            if a_ == -1:
                if abs(self.base.payoff(x) - payoff[h]) > 1e-12:
                    raise ValueError('payoff mismatch')
                return
            for a, (w, c) in enumerate(self.base.edges(x)):
                hc = int(children[h, a])
                if a_ == -2 and abs(chance[hc] / chance[h] - w) > 1e-12:
                    raise ValueError('chance mismatch')
                walk(c, hc)
            if a_ >= 0 and self.row.setdefault(ikey(self.base, x), int(info[h])) != int(info[h]):
                raise ValueError('row map not injective')
        walk(self.base.root(), 0)

    def best_responses(self, *strategies):
        from generic_neural_tree import best_responses
        p = np.zeros((len(self.tree.counts), int(self.tree.data[-1])))
        for strat in strategies:
            for k, b in strat.items():
                if k in self.row:
                    p[self.row[k], :len(b)] = b
        return best_responses(p, self.tree.data)


# ------------------------------------------------------------------------------------------ information audit (F68)

def audit_information(game):
    """F68 / perfect recall: for every artificial infoset, (1) its owner's original information is constant (the
    infoset refines only the owner's information); (2) the other player's private choice is not in the key: the
    infoset is not split by it, i.e. two artificial histories with the same owner information and the same public
    path share the infoset. Returns a list of violations (empty = pass)."""
    rules = game.rules
    base = rules.base
    bad = []
    seen = {}
    for i, (tag, p, info) in game.rows.items():
        if tag == 'pre':
            continue
        infos = {base.info(h, p) for h, _ in game.histories[i]}
        if len(infos) != 1:
            bad.append(('mixes owner information', i))
        for h, k in game.histories[i]:
            key = (tag, p, base.info(h, p), base.public(h))
            if seen.setdefault(key, i) != i:
                bad.append(('split by non-owner information', key))
    return bad
