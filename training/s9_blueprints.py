# SPDX-License-Identifier: BSL-1.0
"""S9a tabular blueprints: an equilibrium mixed with Dirichlet noise, as full behaviour profiles in repository rows.

Recipe (the C5 definition, docs/c5-safe-blueprint-improvement.md section 6, reimplemented here; no C5 code is
loaded): with rng = numpy.random.default_rng(seed),
    for p in (0, 1):                                   # player 0 first, then player 1, one shared stream
        for each information set I of p, in p's information-set order:
            b(I) = (1 - eps) * eq_p(I) + eps * rng.dirichlet(ones(|A(I)|))
eps = 1 gives pure Dirichlet noise ('weak' of C5 part 4 / c5_proc); C5 part 2's 'weak' is the uniform profile
(`uniform`). eq_p is player p's minimax realization (our LP, `s9_lp.minimax`) converted to behaviour with the
uniform completion where the parent reach is <= 1e-14 (C5's convention). Every row consumes its draw, reached or
not, so the stream is fixed by (game, eps, seed).

Information-set order: p's information sets in increasing repository row (the tree's depth-first first-visit
order). For Kuhn and the matrix games this is C5's creation order (deals in permutation order, actions c/b and f/c
in the same order); the match is checked through E_bp / NC_bp against c5_safe_out.txt and c5_proc_out.txt.

Seeds used by C5: part 2: seed = 0..19; part 4 and c5_proc: seed = 100 + {0, 1, 2} (c5_proc: 100).

Known limitation (a finding, docs/s9a-exact-fixtures.md): the equilibrium is not unique in KP13 (player 0), so the
eps < 1 blueprints depend on which LP vertex a solver returns. Ours is our HiGHS vertex.
"""

import numpy as np

import s9_lp

ZERO_REACH = 1e-14


def equilibrium(sf):
    """Our minimax LP vertex for both players as one behaviour profile (uniform below zero reach)."""
    pol = sf.uniform_policy()
    for p in (0, 1):
        pol = sf.behaviour(p, s9_lp.minimax(sf, p).r, fallback=pol, zero=ZERO_REACH)
    return pol


def uniform(sf):
    return sf.uniform_policy()


def profile(sf, eps, seed, eq=None):
    """The blueprint profile (both players) for (eps, seed); eq defaults to our equilibrium."""
    eq = equilibrium(sf) if eq is None else eq
    rng = np.random.default_rng(seed)
    pol = sf.uniform_policy()
    for p in (0, 1):
        for i in sf.isets[p]:
            n = sf.counts[i]
            pol[i, :n] = (1 - eps) * eq[i, :n] + eps * rng.dirichlet(np.ones(n))
    return pol
