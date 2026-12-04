# SPDX-License-Identifier: BSL-1.0
"""Exact rational counterexamples and checks for the certification note (section B/C).

CE-1  Splitting an exploiter information set loses coupling: expanding one hidden
      history exactly while its sibling keeps a per-history bound LOOSENS the root
      bound (0 -> 1), although nothing became less exact. A plan-indexed residual
      restores monotonicity.
CE-2  An expansion with child intervals that are not consistent with the parent
      interval loosens the bound; intersecting with the parent bound restores it.
CE-3  Shared margin (#149 a57a4c6): the difference DP charges coexistent gains jointly
      before the hinge (1/10) and never accepts the harmful pair that per-subtree tests
      accept; mutually exclusive continuations are maximized (0).
CE-4  Beneficial update: the signed difference DP certifies an improvement (-1/10)
      that every unsigned or margin-blind bound charges as potential damage.
CE-5  Coupled versus decoupled frontier at a chance-coexistent split: the opponent's
      per-history maximum overstates its value by the value of information.
GCE-1 Greedy influence x width is suboptimal: it resolves a wide node whose true value
      sits near its upper bound (3 expansions) where 2 suffice.
GCE-2 With tied maximizers, every node has zero minimal (tie-aware) influence, yet the
      pair jointly certifies: single-node priorities must use an arbitrary subgradient
      (or set-wise bounds), and zero influence is not a pruning certificate.
GCE-3 Reactivation: a zero-influence branch becomes active after a sibling's upper bound
      is tightened, so zero influence is temporary deferral, not safe pruning.
CE-7  Re-anchoring: two successive re-solves each certified against the BLUEPRINT gap
      (1/5) both pass, yet the total exploitability increase is 1/5; against the
      re-anchored gap (0) the second step is correctly charged.
CE-6  A deterministic evaluator with Lipschitz constant 0 says nothing about the true
      difference; a certified residual Lipschitz bound does.
Run: python3 counterexamples.py  (assertions; prints a JSON summary)
"""

from fractions import Fraction as F
import json


def hinge_dp(node):
    """Difference DP on a tiny explicit tree.

    node = ('max', [(gap, child), ...])   exploiter information set (gaps from the anchor)
         | ('sum', [child, ...])          chance / certified-seat coexistence
         | ('leaf', delta)                exact signed change of a sequence value
         | ('bound', upper)               frontier bound on the change
    """
    kind, payload = node
    if kind in ('leaf', 'bound'):
        return payload
    if kind == 'sum':
        return sum(hinge_dp(c) for c in payload)
    return max(hinge_dp(c) - g for g, c in payload)


def ce1():
    half = F(1, 2)
    v1 = {'L': F(1), 'R': F(-1)}      # exploiter value per plan when the hidden type is t1
    v2 = {'L': F(-1), 'R': F(1)}      # ... and t2
    coupled = max(half * v1[a] + half * v2[a] for a in 'LR')
    decoupled = half * max(v1.values()) + half * max(v2.values())
    # expand t1 exactly, keep t2 as a per-history (plan-free) bound
    split = max(half * v1[a] + half * max(v2.values()) for a in 'LR')
    # plan-indexed residual for t2 keeps coupling
    indexed = max(half * v1[a] + half * v2[a] for a in 'LR')
    assert coupled == 0 and decoupled == 1 and split == 1 and indexed == 0
    return dict(coupled=str(coupled), decoupled=str(decoupled), after_split_expansion=str(split),
                plan_indexed_residual=str(indexed))


def ce2():
    parent = F(0)                     # exact parent bound on D_J
    children = [F(1, 2), F(1, 2)]     # coexistent child bounds, each individually valid
    expanded = sum(children)          # J has one action here: D_J = sum of children
    assert expanded > parent
    return dict(parent_bound=str(parent), expanded_bound=str(expanded),
                intersected=str(min(parent, expanded)))


def ce3():
    # opponent: opt out (value 1/5) or enter; entering is a fair chance split into
    # two coexistent subtrees with anchor values 0. Anchor gap of 'enter' = 1/5.
    gap_out, gap_in = F(0), F(1, 5)
    def root(d1, d2):
        return hinge_dp(('max', [(gap_out, ('leaf', F(0))),
                                 (gap_in, ('sum', [('leaf', d1 / 2), ('leaf', d2 / 2)]))]))
    alone = [root(F(3, 10), F(0)), root(F(0), F(3, 10))]
    together = root(F(3, 10), F(3, 10))
    per_subtree_tests = [F(3, 10) / 2 <= gap_in, F(3, 10) / 2 <= gap_in]
    exclusive = hinge_dp(('max', [(gap_out, ('leaf', F(0))),
                                  (gap_in, ('max', [(F(0), ('leaf', F(3, 20))),
                                                    (F(0), ('leaf', F(3, 20)))]))]))
    assert alone == [0, 0] and together == F(1, 10) and all(per_subtree_tests) and exclusive == 0
    return dict(standalone=list(map(str, alone)), joint=str(together),
                per_subtree_tests_accept=all(per_subtree_tests), exclusive=str(exclusive))


def ce4():
    # anchor: exploiter's best plan A (value 1/5) beats B (value 0), gap_B = 1/5.
    # candidate lowers A by 1/10 and raises B by 1/20.
    signed = hinge_dp(('max', [(F(0), ('leaf', F(-1, 10))), (F(1, 5), ('leaf', F(1, 20)))]))
    blind = max(F(-1, 10), F(1, 20))                  # gaps ignored
    unsigned = abs(F(-1, 10)) + abs(F(1, 20))          # W1-type movement charge
    exact = max(F(1, 5) - F(1, 10), F(0) + F(1, 20)) - F(1, 5)
    assert signed == exact == F(-1, 10) and blind > 0 and unsigned > 0
    return dict(exact=str(exact), signed_dp=str(signed), margin_blind=str(blind), unsigned=str(unsigned))


def ce5():
    # exploiter information set with three hidden types (equal mass) and two plans
    w = F(1, 3)
    v = [{'call': F(1), 'fold': F(0)}, {'call': F(-1), 'fold': F(0)}, {'call': F(-1), 'fold': F(0)}]
    coupled = max(sum(w * t[a] for t in v) for a in ('call', 'fold'))
    decoupled = sum(w * max(t.values()) for t in v)
    assert coupled == 0 and decoupled == F(1, 3)
    return dict(coupled=str(coupled), decoupled=str(decoupled), value_of_information=str(decoupled - coupled))


def R(tree, b):
    """Root bound of a tiny recursion: ('sum'|'max', [children]) or leaf name -> b[name]."""
    if isinstance(tree, str):
        return b[tree]
    kind, kids = tree
    vals = [R(k, b) for k in kids]
    return sum(vals) if kind == 'sum' else max(vals)


def greedy(tree, hi, lo, true, tau, rule):
    """Expand (resolve) one leaf at a time until R(hi) <= tau. rule(tree, hi, lo, live) -> leaf."""
    hi = dict(hi)
    live = set(hi)
    order = []
    while R(tree, hi) > tau:
        leaf = rule(tree, hi, lo, live)
        order.append(leaf)
        hi[leaf] = true[leaf]
        live.discard(leaf)
    return order


def influence_width(tree, hi, lo, live):
    def infl(t, w):
        if isinstance(t, str):
            return {t: w}
        kind, kids = t
        out = {}
        if kind == 'sum':
            for k in kids:
                out.update(infl(k, w))
        else:
            vals = [R(k, hi) for k in kids]
            a = vals.index(max(vals))                  # first maximizer: one subgradient
            for j, k in enumerate(kids):
                out.update(infl(k, w if j == a else 0.))
        return out
    i = infl(tree, 1.)
    return max(sorted(live), key=lambda l: i[l] * (hi[l] - lo[l]))


def ce7():
    M = F(1, 5)
    def delta(gap, dv):                    # exploiter: outside option vs path into the root
        return hinge_dp(('max', [(F(0), ('leaf', F(0))), (gap, ('leaf', dv))]))
    step1 = delta(M, M)                    # consumes the whole blueprint margin: change 0
    gap_after = M - M                      # re-anchored gap along that path
    wrong_step2 = delta(M, M)              # certified against the blueprint gap: 0
    right_step2 = delta(gap_after, M)      # certified against the current gap: 1/5
    assert step1 == 0 and wrong_step2 == 0 and right_step2 == M
    return dict(step1=str(step1), step2_blueprint_gap=str(wrong_step2), step2_reanchored=str(right_step2),
                true_total=str(step1 + right_step2))


def gce1():
    tree = ('sum', ['c', ('max', ['a', 'b'])])
    hi = {'a': F(1), 'b': F(1), 'c': F(2)}
    lo = {'a': F(0), 'b': F(0), 'c': F(0)}
    true = {'a': F(0), 'b': F(0), 'c': F(19, 10)}
    tau = F(2)
    order = greedy(tree, hi, lo, true, tau, influence_width)
    optimal = ['a', 'b']
    assert R(tree, {**hi, **{k: true[k] for k in optimal}}) <= tau
    assert len(order) == 3 and order[0] == 'c'
    return dict(greedy=order, optimal=optimal)


def gce2():
    tree = ('max', ['a', 'b'])
    hi = {'a': F(1), 'b': F(1)}
    true = {'a': F(0), 'b': F(0)}
    # tie-aware (minimal) influence of each leaf: zero, since the other attains the max
    minimal = {l: R(tree, {**hi, l: F(0)}) - R(tree, hi) for l in hi}
    joint = R(tree, true) - R(tree, hi)
    assert minimal == {'a': 0, 'b': 0} and joint == -1
    return dict(single_leaf_reduction=list(map(str, minimal.values())), joint_reduction=str(joint))


def gce3():
    tree = ('max', ['a', 'b'])
    hi = {'a': F(1), 'b': F(1, 2)}
    before = R(tree, {**hi, 'b': F(0)}) - R(tree, hi)        # b inactive: no reduction
    hi2 = {**hi, 'a': F(1, 4)}                               # a's bound tightened
    after = R(tree, {**hi2, 'b': F(0)}) - R(tree, hi2)       # b is now active
    assert before == 0 and after == F(-1, 4)
    # permanent pruning needs box dominance: hi of b < lo of a
    return dict(reduction_before=str(before), reduction_after=str(after),
                prune_rule='prune b permanently only if hi_b < max over siblings of lo')


def ce6():
    f = {F(0): F(0), F(1): F(1)}          # true CBV is linear in the range coordinate
    fhat = {F(0): F(1, 2), F(1): F(1, 2)} # deterministic, Lipschitz constant 0
    predicted = fhat[F(1)] - fhat[F(0)]
    true = f[F(1)] - f[F(0)]
    L_residual = F(1)                     # |e(1) - e(0)| <= L_e |1 - 0|
    assert predicted == 0 and true == 1 and predicted - L_residual <= true <= predicted + L_residual
    return dict(predicted_difference=str(predicted), true_difference=str(true),
                residual_lipschitz_interval=[str(predicted - L_residual), str(predicted + L_residual)])


if __name__ == '__main__':
    print(json.dumps(dict(ce1=ce1(), ce2=ce2(), ce3=ce3(), ce4=ce4(), ce5=ce5(), ce6=ce6(), ce7=ce7(),
                          gce1=gce1(), gce2=gce2(), gce3=gce3()), indent=1))
