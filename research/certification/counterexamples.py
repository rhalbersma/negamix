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


if __name__ == '__main__':
    print(json.dumps(dict(ce1=ce1(), ce2=ce2(), ce3=ce3(), ce4=ce4(), ce5=ce5()), indent=1))
