# Adversarial verification of the native depth-limited search

This branch, `claude/native-adversarial`, starts from 52e1dfe. It adds tests and this document only: no implementation file is changed. Defects are pinned by `expectedFailure` tests with a precise reason and are reported, not fixed.

**Setup.**
- Build `cpp/` with the `gcc-release` preset (`negamix_search`). The extension (`cpp-ext`) is not needed here.
- The games are Kuhn 3, Kuhn 13 and Leduc.
- Every test is deterministic and runs in seconds.

## 1. Exact-oracle tests (`training/test_adversarial_oracles.py`)

### The independent oracle

`ExactContinuation` evaluates the continuation game below one boundary public state. It uses only `ns.terminals` (absolute chance, player-0 payoff, each seat's last own sequence) and `ns.game_info` (parents, seats, counts, and (observation, rank) groups, where rank is the chart channel). It does not use the forest, `Local` or any horizon code.
- **Types.** The type of a seat on a terminal is the channel of its first row below the boundary, or of its last prefix row if it does not act below. It is mapped to the native type through the boundary's `channels`.
- **Ranges.** Ranges are rescaled per seat by their maxima, as the native solver does.
- **Masses and on-policy values.** These are sums over terminals. The mass M_s(t) = Σ_h c(h) x_{1−s}(h) is obtained from any complete profile, because own and opponent action probabilities sum to one below each hidden history.
- **Typed best responses.** These come from backward induction over the responding seat's rows, deepest level first. Root rows and the terminals where the seat does not act collect B_s(t).
- **Gap.** (Σ_t x_0 B_0 + Σ_t x_1 B_1) / Σ_h c x_0 x_1, and NaN when the joint mass is zero.
- **Full-profile mode.** `gap_of_profile(p)` takes the entry reaches of a complete profile by walking the own-sequence chains above the boundary in p itself. It checks that all histories of one type share one entry reach.

### Changing ranges

`Local.check` is compared with the oracle on every boundary state of Kuhn d1, Kuhn13 d1/d2 and Leduc d1/d2/round. The comparison covers typed BR values, on-policy values, masses and the gap (relative 1e-10), at:
- random ranges;
- ranges with exact zeros;
- one type at 1e-12 or 1e-300 of the maximum;
- whole ranges scaled to 1e-200;
- the smallest safe maximum (2.5e-308);
- a seat with zero range (NaN gap expected).

The policies are random with exact zeros and probabilities of 1e-15. The gap is also checked to be invariant to rescaling: both seats by 1e-150, one seat by 1e-300, and the two seats by 1e300 and 1e-300.

### Frontier replacement

Randomized unbalanced growth is tested: at every step a random frontier state is deepened (`deepen_at`), up to 12 steps or the full game, for Kuhn13 from d1 and Leduc from d1 and from round. Each horizon uses a 'profile' boundary under a random profile with exact zeros and tiny probabilities. The prefix counterfactual values (`seat_backup`) must equal brute force (`brute_counterfactual_values`, full game) within 1e-12, and the root values must equal the full game's.

### Optimizer-state transport

After randomized expansions (one or two random states deepened, possibly to the full game) of nested searches run for 3–6 rounds, every mode is checked row by row and bitwise against its documented semantics (`solver.hpp`, `Reuse`):

| Mode | Carried rows | Current policy | Regret, innovation | Average | Clock |
| --- | --- | --- | --- | --- | --- |
| cold | none | blueprint | 0 | 0 | 0 |
| policy | none | previous current of every previously active row | 0 | 0 | 0 |
| compatible | previously active and not changed | previous (active rows) | carried | carried | carried |
| all | every previously active row | previous | carried | carried | carried |
| average | previously active rows, and newly active rows with a continuation accumulator | previous; for continuation rows, the normalized continuation numerator (uniform if it is zero) | 0 | previous prefix average, or the continuation numerator | previous clock, or the previous round count |

Also tested: transfer is deterministic, and it refuses a new horizon that does not extend the previous prefix (ValueError).

### Selective re-search, differentially

`SelectiveSearch` is the exhaustive frontier check, documented as the correctness oracle. It is run on six randomized deterministic fixtures: Kuhn, Kuhn13 and Leduc; horizons d1, d2 and round; both selection rules; τ from 0 to 0.1; 3–6 rounds; 2–8 expansions.

Every certificate it issues is recomputed independently. The recomputation walks the deployed profile's own reaches and computes the gap with `ExactContinuation`, never `Local` or `boundary_values`. It checks:
- the status of every frontier state;
- each gap (relative 1e-9);
- the expanded state under each rule;
- the final `certified` and `uncertified` verdicts.

In total, 134 certificates are compared, both certified and uncertified.

### Defect found (pinned by an expected failure, not fixed)

**A subnormal range maximum produces NaN masses and values for the opponent.**
- **Cause.** `ContinuationSolver::set_ranges` (`cpp/include/negamix/search/evaluators.hpp`) rescales by `scale = 1. / top`. For a positive maximum below 1/DBL_MAX (about 5.56e-309) the reciprocal overflows to inf.
- **Effect.** The rescaled ranges become inf or NaN; the opponent's masses become inf/NaN and its typed values NaN; the gap is NaN, so the state reads as unreached. `Local.solve` returns NaN values the same way.
- **Thresholds.** A maximum of 1e-308 is exact; 5e-309 and smaller give NaN.
- **Risk in a search.** Such a boundary state would hand NaN typed values to the other seat's prefix update.
- **Exact fix.** Divide by the maximum (`x / top`) instead of multiplying by its reciprocal. This is exact for every positive top.
- **Test.** `ChangingRanges.test_a_subnormal_range_maximum_keeps_the_gap_and_the_opponent_values`.

Boost Software License 1.0.
