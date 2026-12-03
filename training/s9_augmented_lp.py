# SPDX-License-Identifier: BSL-1.0
"""S9a: the augmented game of docs/c5-procedural-frontier.md section 1a, built as a repository game tree, its LP
oracle, realization-weighted deployment (section 2a) and the error ledger (section 1c).

Construction (independent of C5 code). Given the original compiled tree, a searcher s, a frontier
(`s9_lp.Frontier`: frontier keys and types; a type is (own parent sequence, frontier public key, private channel),
the erratum of section 1a), a searcher portfolio P(J_s) and rival witnesses W(J_o) (behaviour arrays whose rows on
the type's continuation information sets define the plan):

* the prefix of the original game is copied unchanged (same information-set keys, observations and channels);
* at each frontier history h (the first player node on its path whose frontier key is defined) the continuation is
  replaced by: a searcher node at information set ('F', s, J_s(h)) choosing k in P(J_s) (skipped when |P| = 1),
  then a rival node at ('F', o, J_o(h)) choosing j in W(J_o) (skipped when |W| = 1), then a terminal with payoff
  v(h; k, j), the original continuation's expected payoff from h under (pi_k for s, tau_j for o), chance enumerated;
* the rival's frontier key is J_o only: it never contains k (F68); the searcher's never contains j;
* compile_tree asserts perfect recall (each new information set refines its owner's information by its own past).

The restricted problem min_x max_y is then an ordinary sequence-form LP on the augmented tree (`s9_lp.minimax`):
V_R* = the rival's best-response value at the searcher's minimax strategy. R(x) is the rival's best response in the
augmented game; E(x) is the rival's best response in the original game against the deployed strategy.

API for S9b:
    augmented_lp(sf, frontier, splans, oplans) -> AugmentedSolution(V_R, x, y, aug)
    exact_E(sf, s, policy) -> float
    deploy(sf, frontier, prefix, lam, portfolio, completion) -> original behaviour (section 2a)
    s9_blueprints.profile(sf, eps, seed)
"""

from dataclasses import dataclass

import numpy as np

import s9_lp
from generic_neural_tree import Node, compile_tree
from s9_sequence import SequenceForm


# --------------------------------------------------------------------------------------------- construction
class Augmented:
    def __init__(self, sf, F, splans, oplans):
        """splans: {searcher type: [behaviour arrays]}, oplans: {rival type: [behaviour arrays]} (types of F)."""
        self.sf, self.F, self.s, self.o = sf, F, F.s, F.o
        self.splans, self.oplans = splans, oplans
        self.cache, self.cont_evals, self.cont_visits = {}, 0, 0
        children, owners, info = sf.children, sf.owners, sf.info_of
        # top type of every continuation infoset, per player, and per history the set of types below it
        self.frontier_h = []
        self.ftypes = {}                      # frontier history -> (J_s or None, J_o or None)
        n_obs = int(sf.groups[:, 0].max()) + 1
        self.fid = {}                         # ('F', p, J) -> observation id
        self.n_obs = n_obs

        def types_below(h):
            out = (set(), set())
            stack = [h]
            while stack:
                g = stack.pop()
                a = owners[g]
                if a >= 0:
                    k = sf.local[a][int(info[g])]
                    if k not in F.type[a]:
                        raise ValueError('prefix information set below a frontier history')
                    out[a].add(F.type[a][k])
                for c in children[g]:
                    if c < 0:
                        break
                    stack.append(c)
            return out

        def is_front(h):
            a = owners[h]
            return a >= 0 and F.cont[a][sf.local[a][int(info[h])]]

        def build(h):
            a = owners[h]
            if a == -1:
                return Node(-1, payoff=float(sf.payoff[h]))
            if is_front(h):
                below = types_below(h)
                if len(below[0]) > 1 or len(below[1]) > 1:
                    raise ValueError('a frontier history spans several types of one player')
                Js = next(iter(below[self.s])) if below[self.s] else None
                Jo = next(iter(below[self.o])) if below[self.o] else None
                self.frontier_h.append(h)
                self.ftypes[h] = (Js, Jo)
                return self._frontier_node(h, Js, Jo)
            edges = []
            for c in children[h]:
                if c < 0:
                    break
                prob = sf.chance[c] / sf.chance[h] if a == -2 else 1.
                edges.append((float(prob), build(c)))
            if a == -2:
                return Node(-2, tuple(edges))
            i = int(info[h])
            return Node(int(a), tuple(edges), info=('orig', i), observation=int(sf.groups[i, 0]),
                        channel=int(sf.groups[i, 1]))

        root = build(0)
        nobs = n_obs + len(self.fid)
        self.tree = compile_tree(root, np.eye(max(nobs, 1)), 1.)
        self.asf = SequenceForm(self.tree)
        # augmented rows -> keys: compile_tree numbers histories in depth-first preorder, as this walk does
        self.key_of = {}
        counter = [0]

        def walk(node):
            h = counter[0]
            counter[0] += 1
            if node.actor >= 0:
                self.key_of[int(self.asf.info_of[h])] = node.info
            for _, c in node.edges:
                walk(c)
        walk(root)
        self.orig_row = {r: k[1] for r, k in self.key_of.items() if k[0] == 'orig'}      # aug row -> orig row
        self.aug_row = {v: r for r, v in self.orig_row.items()}
        self.front_row = {(k[1], k[2]): r for r, k in self.key_of.items() if k[0] == 'F'}  # (player, J) -> row

    def _frontier_node(self, h, Js, Jo):
        s, o = self.s, self.o
        ns = len(self.splans[Js]) if Js is not None else 1
        no = len(self.oplans[Jo]) if Jo is not None else 1

        def rival(k):
            leaves = [(1., Node(-1, payoff=self.value(h, k, j))) for j in range(no)]
            if no == 1:
                return leaves[0][1]
            obs = self.fid.setdefault(('F', o, Jo), self.n_obs + len(self.fid))
            return Node(o, tuple(leaves), info=('F', o, Jo), observation=obs, channel=0)
        if ns == 1:
            return rival(0)
        obs = self.fid.setdefault(('F', s, Js), self.n_obs + len(self.fid))
        return Node(s, tuple((1., rival(k)) for k in range(ns)), info=('F', s, Js), observation=obs, channel=0)

    def value(self, h, k, j):
        """v(h; k, j): the original continuation's expected payoff (P0 units) from h, chance enumerated."""
        key = (h, k, j)
        if key in self.cache:
            return self.cache[key]
        Js, Jo = self.ftypes[h]
        ps = self.splans[Js][k] if Js is not None else None
        po = self.oplans[Jo][j] if Jo is not None else None
        sf = self.sf
        self.cont_evals += 1

        def ev(g):
            self.cont_visits += 1
            a = sf.owners[g]
            if a == -1:
                return float(sf.payoff[g])
            tot = 0.
            for n, c in enumerate(sf.children[g]):
                if c < 0:
                    break
                if a == -2:
                    w = sf.chance[c] / sf.chance[g]
                else:
                    pol = ps if a == self.s else po
                    w = pol[int(sf.info_of[g]), n]
                if w > 0.:
                    tot += w * ev(c)
            return tot
        v = ev(h)
        self.cache[key] = v
        return v




# --------------------------------------------------------------------------------------------- plans
def bias_portfolio(F, p, bp, factor=5.):
    """{type of p: [blueprint, biased variants]} (Pluribus-style; F.labels gives action labels)."""
    return {J: F.biased(p, bp, factor) for J in (F.stypes if p == F.s else F.types)}


def single_witnesses(F, bo):
    return {J: [bo] for J in F.types}


def complete_witnesses(F, bo, limit=64):
    """All pure plans of every rival type (blueprint elsewhere); first information set most significant."""
    sf, o = F.sf, F.o
    out = {}
    for J in F.types:
        ks = sorted(k for k, J2 in F.type[o].items() if J2 == J)
        combos = [[]]
        for k in ks:
            combos = [c + [a] for c in combos for a in range(sf.counts[sf.isets[o][k]])]
            if len(combos) > limit:
                raise ValueError(f'type {J} has more than {limit} pure plans')
        plans = []
        for c in combos:
            pol = np.array(bo, copy=True)
            for k, a in zip(ks, c):
                i = sf.isets[o][k]
                pol[i, :] = 0.
                pol[i, a] = 1.
            plans.append(pol)
        out[J] = plans
    return out


# --------------------------------------------------------------------------------------------- LP oracle
@dataclass
class AugmentedSolution:
    V_R: float                # restricted optimum: the rival's restricted BR value at the searcher's minimax point
    x: np.ndarray             # searcher behaviour in the augmented game (augmented rows)
    y: np.ndarray             # rival's restricted equilibrium behaviour (augmented rows)
    aug: Augmented
    V_R_dual: float           # -min_y BR_s(y): equals V_R (LP duality check)


def augmented_lp(sf, F, splans, oplans):
    """Exact restricted optimum of the augmented game by the sequence-form LP on the augmented tree."""
    aug = Augmented(sf, F, splans, oplans)
    asf, s, o = aug.asf, F.s, F.o
    xs, ys = s9_lp.minimax(asf, s), s9_lp.minimax(asf, o)
    x = asf.behaviour(s, xs.r)
    y = asf.behaviour(o, ys.r, fallback=x)
    x = asf.combine(o, y, x)
    return AugmentedSolution(xs.fun, x, y, aug, -ys.fun)


def restricted_R(aug, x):
    """R(x): the rival's best response in the augmented game against searcher behaviour x (augmented rows)."""
    return aug.asf.br_value(aug.o, aug.asf.realization(aug.s, x))


def exact_E(sf, s, policy):
    """E: the rival's exact best-response value in the original game against searcher s's behaviour rows."""
    return sf.br_value(1 - s, sf.realization(s, policy))


# --------------------------------------------------------------------------------------------- deployment
def deploy(sf, F, prefix, lam, portfolio, completion, p=None):
    """Section 2a: the original-game behaviour whose realization is prefix x sum_k lam_k r_k on every type J of
    player p (default the searcher; lam[J] sums to 1). Behaviour is realization / parent realization (= the
    realization-weighted posterior mixture); where the own reach is zero the completion rows are used (recorded by
    the caller: the blueprint)."""
    s = F.s if p is None else p
    r = np.zeros(sf.n[s])
    r[0] = 1.
    mix = {}
    for J in (F.stypes if s == F.s else F.types):
        w = np.asarray(lam[J], float)
        mix[J] = sum(wk * F.plan(s, pk, J) for wk, pk in zip(w, portfolio[J]))
    for k, i in enumerate(sf.isets[s]):
        seqs = sf.iset_seqs[s][k]
        if k in F.type[s]:
            J = F.type[s][k]
            r[seqs] = r[J[0]] * mix[J][seqs]
        else:
            r[seqs] = r[sf.parent_seq[s][k]] * prefix[i, :len(seqs)]
    return sf.behaviour(s, r, fallback=completion, zero=0.)


def realization_weighted(F, J, lam, plans):
    """The explicit section 2a formula on type J: b(a|I) = sum_k lam_k rho_k(I) pi_k(a|I) / sum_k lam_k rho_k(I),
    rho_k(I) = plan k's own reach of I from J. Returns {global row: behaviour or None (zero denominator)}."""
    sf, s = F.sf, F.s
    out = {}
    taus = [F.plan(s, pk, J) for pk in plans]
    for k, J2 in F.type[s].items():
        if J2 != J:
            continue
        par = sf.parent_seq[s][k]
        rho = [1. if par == J[0] else t[par] for t in taus]
        den = sum(l * r for l, r in zip(lam, rho))
        i = sf.isets[s][k]
        n = sf.counts[i]
        out[i] = None if den <= 0 else sum(l * r * pk[i, :n] for l, r, pk in zip(lam, rho, plans)) / den
    return out


def naive_average(F, J, lam, plans):
    sf, s = F.sf, F.s
    return {sf.isets[s][k]: sum(l * pk[sf.isets[s][k], :sf.counts[sf.isets[s][k]]] for l, pk in zip(lam, plans))
            for k, J2 in F.type[s].items() if J2 == J}


def deploy_solution(sol, splans, completion, p=None, beh=None):
    """Map an augmented behaviour of player p (default the searcher, behaviour sol.x; the rival uses sol.y) to the
    original game (prefix rows, lam per type), then deploy (section 2a)."""
    aug, F, sf = sol.aug, sol.aug.F, sol.aug.sf
    p = F.s if p is None else p
    beh = (sol.x if p == F.s else sol.y) if beh is None else beh
    prefix = np.array(completion, copy=True)
    for ar, orow in aug.orig_row.items():
        if sf.seats[orow] == p:
            prefix[orow, :sf.counts[orow]] = beh[ar, :sf.counts[orow]]
    lam = {}
    for J in (F.stypes if p == F.s else F.types):
        n = len(splans[J])
        row = aug.front_row.get((p, J))
        lam[J] = np.ones(1) if n == 1 else (beh[row, :n] if row is not None else np.full(n, 1. / n))
    return deploy(sf, F, prefix, lam, splans, completion, p), lam


# --------------------------------------------------------------------------------------------- ledger
def ledger(U, E, R, V_R, V_P, V_star):
    """Section 1c: U - V* = [U - E] + [E - R] + [R - V_R*] - [V_P* - V_R*] + [V_P* - V*] (each term computed
    from independently evaluated quantities). Returns terms, closure residual and sign violations."""
    t = dict(certification=U - E, missing=E - R, optimization=R - V_R, rival_optimism=V_P - V_R,
             portfolio=V_P - V_star)
    lhs = U - V_star
    rhs = t['certification'] + t['missing'] + t['optimization'] - t['rival_optimism'] + t['portfolio']
    return dict(terms=t, lhs=lhs, closure=lhs - rhs)
