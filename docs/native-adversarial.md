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

## 2. Reusing cumulative regrets and averages after tree expansion (`training/test_adversarial_reuse.py`)

**Notation.** A horizon change replaces boundary values by the true subgame below the expanded state. Carried state is what `transfer` moves:
- current policy;
- regrets r;
- PDCFR+ average numerators A, with A_t = ((t − 1)/t)^γ A_{t−1} + x_t σ_t and γ = 5, so iterate s has weight ∝ s^γ;
- innovation;
- clock.

The deployed behaviour is σ̄ = A / Σ_a A. Exploitability is exact throughout.

### Counterexamples (all computed exactly)

**A1, biased average: analytic, exact rationals.**
- **The game.** One decision with actions a and b. Before the expansion, a leads to a boundary valued +1 (stale) and b pays 0. After it, a's subtree is worth −1. The payoff gap is Δ = 1.

*Proposition 1.* Suppose the average numerator and the clock are carried (as in `all` and `average`). Then for **any** current-update rule, after T new iterations,

σ̄_T(a) ≥ Σ_{s≤t0} s^γ σ_s(a) / Σ_{s≤t0+T} s^γ,

and the deployed exploitability is Δ σ̄_T(a).

*Proof.* A_T(a) = Σ_{s≤t0+T} s^γ σ_s(a) / (t0+T)^γ and Σ_a A_T(a) = Σ_{s≤t0+T} s^γ / (t0+T)^γ. The new-phase terms are ≥ 0. ∎

- **Under RM+ old iterates.** σ_1 is uniform and σ_s(a) = 1 for s ≥ 2, so the bound is ≈ (t0/(t0+T))^{γ+1}.
- **Cold restart.** RM+ from zero plays uniform once and b from then on, so σ̄_T(a) = ½ / Σ_{s≤T} s^γ = Θ(T^{−6}).
- **Exact values.**
  - At t0 = T = 16 the carried deployment has exploitability 0.0275142 (bound 0.0170656), against 1.49e-7 for cold.
  - At T = 64 the carried/cold ratio is 9.8e3 (t0 = 4), 2.9e6 (t0 = 16) and 4.3e8 (t0 = 64).
- **Unbounded but transient.** The ratio grows like t0^{γ+1}. The bias still vanishes as T → ∞ (6.2e-9 at t0 = 16, T = 400, and monotone once a is dropped).

**A2, stale regrets delay the current.**

*Proposition 2.* Under regret matching(+), with a carried regret R0 > 0 on the stale action and new payoffs that make it worse by Δ, the current keeps σ(a) > 0 for at least ⌈R0/Δ⌉ new iterations.

*Proof.* The instantaneous regret of a is u(a) − σ·u = −Δ σ(b) ≥ −Δ. So R(a) falls by at most Δ per iteration, and σ(a) = 0 requires R(a) ≤ 0. Against an opponent, Δ is the largest per-iteration payoff disadvantage. ∎

Checked exactly for (R0, Δ) = (3, 1), (7/2, 1/2) and (9/2, 3/2).

**N1, native PDCFR+ (Kuhn13): a stale boundary, then the full game.**
- **Setup.** A search at d1 with a 'profile' boundary (the uniform blueprint: stale values) runs t0 rounds. Then the full game runs with the carried state (`all`: 13 prefix rows with regrets, averages and clocks), against a cold start. The table gives exploitability after T new rounds, with the ratio to cold in brackets:

| t0 | T = 16 | T = 32 | T = 64 |
| ---: | ---: | ---: | ---: |
| cold | 0.00382 | 5.6e-5 | 9.3e-7 |
| 2 | 0.0045 (1.2×) | 7.6e-5 (1.3×) | 1.3e-6 (1.4×) |
| 8 | 0.0061 (1.6×) | 1.4e-4 (2.6×) | 3.7e-6 (3.9×) |
| 32 | 0.0126 (3.3×) | 1.6e-3 (28×) | 1.3e-4 (144×) |
| 128 | 0.0304 (8.0×) | 0.0139 (248×) | 0.0047 (5.0e3×) |
| 512 | 0.0431 (11×) | 0.0325 (579×) | 0.0230 (2.5e4×) |

- **`average` transfer** behaves alike: at t0 = 128, 0.0045 at T = 64. At t0 = 2 it beats cold (8.1e-7), so the effect is not one-signed for small t0.
- **Every carried run still converges.** For example, t0 = 128 under `all` reaches 3.4e-6 at T = 512.
- **Finding.** The slowdown is unbounded in t0, as Propositions 1 and 2 predict, and transient.

**N2, native: an unchanged horizon is not a resume.**
- **Setup.** Kuhn13 d2, nested, 4 + 4 rounds. `transfer(old, 'all')` into a search with the **same** horizon reproduces the prefix state bitwise: current, regret, average, innovation and clock.
- **What restarts.** The continuation accumulator and the round counter restart.
- **Effect.** Prefix rows then average over all 8 iterates, continuation rows over the last 4. The deployed profile is not the average of complete strategies (S2a), and its exploitability is 0.0761 against 0.0570 uninterrupted.

### No wrong limit and no non-equilibrium fixed point (for the RM+ family)

*Theorem 3.* Let the carried state be bounded, with nonnegative regrets R0 and an average numerator A0 of total weight W0. Run regret matching+ on the new (expanded) game with counterfactual regret decomposition. Then:
- the new phase's average counterfactual regret is ≤ √(‖R0‖² + T L²)/T → 0;
- the carried average's share of the weight → 0 (as W0 / Σ_{s≤t0+T} s^γ).

Hence the deployed average converges to the equilibrium set of the new game. No carried state creates a wrong limit or a non-equilibrium fixed point.

*Proof.*
1. **Potential argument.** For RM+, ‖[R + r]^+‖² ≤ ‖R + r‖² = ‖R‖² + 2⟨R, r⟩ + ‖r‖², and ⟨R, r⟩ = 0 because σ ∝ R ≥ 0 and r = u − ⟨σ, u⟩·1. Hence ‖R_T‖² ≤ ‖R0‖² + T L². Clipping only raises R, so max_a Σ_{new} r_t(a) ≤ max_a R_T(a).
2. **Combining.** Sum over information sets as in CFR. The polynomially weighted average is handled as in the CFR+ argument, and the carried part's weight decays as stated. ∎

**Scope.** The counterexamples above are necessarily transient, but their size is unbounded: Propositions 1 and 2, A1 and N1. The PDCFR+ analysis assumes a start from zero; for carried PDCFR+ state the limit is observed (N1) but not proved here.

### When reuse is exact

- **X1, full checkpoint.** `state` plus `set_state`, including the evaluator state, resumes bitwise, deployed average included (Kuhn13 d2). This is the only bitwise-exact reuse.
- **X2, compatible rows' regrets.** A row I with no boundary below it in the previous problem (`compatible`) has counterfactual values that do not depend on the boundary evaluator. Tested: two different profile blueprints give bitwise-equal q at compatible rows, equal to brute force, while changed rows move by more than 1e-3.

  *Proof.* q(I, a) = Σ_{z below (I, a)} c(z) π_{−s}(z) π_s(z | I, a) u_s(z). With no boundary below I, every z is a true terminal, and the factors come from the opponent's reach and from rows at or below I. These are the same rows of the same profile in both problems. ∎

  So the carried regrets at compatible rows are the true counterfactual regrets of the new game along the iterates that were actually played. Changed rows' carried regrets were computed against boundary values and are fabricated.
- **X3, compatible averages are not exact by themselves.** Compatible rows can sit below a changed own ancestor: Leduc d1 deepened five times at its first boundary state. The compatible transfer restarts the ancestor's average but keeps the descendant's numerators, which were weighted by the old ancestor iterates' reaches. The deployed plan x̄(J) = x̄(I) σ̄(I → J) σ̄(J) then has no common weighting of iterates, and the S2a identity (deployed behaviour = average realization plan) no longer holds.

  Average reuse is exact only when:
  - the carried set is closed under own ancestors with common clocks;
  - the continuation accumulator and round counter are carried consistently (N2 shows that omitting them breaks exactness even with an unchanged horizon).

**Consequence for selective search.** Carried PDCFR+ state is transport, not a guarantee. Correctness rests on the exact certificate of the deployed profile (section 1), which holds for any profile.

Boost Software License 1.0.
