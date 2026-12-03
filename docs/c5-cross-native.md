# C5 cross accumulation on the native search reference (experimental)

This is an experimental draft. It does not touch #105 or `research/*`, and `cpp/` is byte-identical to 78c19ed.

- **Spec.** PR #95, `research/c-series` at d6465c6, `docs/c5-followups.md`:
  - §1.2 (the round and the pairing rule), §1.3 (shared-cross), §1.4 (the exact mismatch Δ), §1.5 (Theorem 1.1 and Identity 1.3);
  - §4, fixture F1.
- **Labels** are the spec's: **T** theorem, **C** conditional, **E** executed check. Nothing here is a convergence claim.

## Implementation (`training/c5_cross.py`)

The four modes (own, cross, shared, shared-cross) run on the native search reference:

| Component | Implementation |
| --- | --- |
| Trunk | The engine's own alternating PDCFR+ (α 2.3, γ 5, seat 0 first) through `Search(..., 'external')` prepare/finish. Typed conditional values per boundary type (the S1 contract). The trunk average is the engine's realization-weighted PDCFR+ average. |
| Continuation solves | Exact equilibria from a sequence-form LP per boundary state, built from the engine's terminals (`ContinuationLP`, HiGHS). Any solver with the same signature can be plugged in. |
| Boundary values | Typed best-response CFVs against the rival's continuation (`Local.check`, exact). Counterfactual at raw ranges for Δ and Identity 1.3. |
| Accumulation | Exactly §1.2 and §1.3: seat 0's continuation shifted by one round in cross (y^{B_{t−1}}, y^{A_1} at t = 1) and in shared-cross (y^{A_{t−1}}); seat 1 accumulates z^{A_t}. Continuation numerators are realization-weighted (entry range × own reach × policy) at w_t. |
| Certificate | Theorem 1.1, with seat 1's round-t quantities at w_{t+1} and its last update dropped. R̃_i is the max over plans by a max–sum over the seat's trunk tree. Ω is from the engine's root values. Δ_i^t is a max–sum of the positive parts at the entry sequences. U·w_1 is added. |
| NC | NC = BR_0 + BR_1 of the deployed profile, from the engine's exact best responses (`best_responses`). |

**G2** is native rules in `cpp-ext`, written from the spec (`cpp-ext/include/negamix_ext/games/g2.hpp`, seed-3 parameters as exact doubles). It is added to the generated extension search binding.

**Reference script.** The spec's reference script is kept verbatim as a cross-check oracle (`training/c5_g2_reference.py`; provenance d6465c6, BSL-1.0). It is never imported by the implementation.

## F1 (G2, seed 3, four boundaries): E

Two exact continuation solvers are used:
- **`spec-lp`:** the spec's G2 LP.
- **`lp`:** the independent sequence-form LP.

Both return exact equilibria (local gap ≤ 3e-15). They often select different vertices. Results are in `results/c5-cross/f1.json`.

| solver | mode | T | NC | certificate | mismatch/W | Ω/W | solves |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spec-lp | own | 800 | 9.057e-3 | 1.609e-1 | 1.539e-1 | −1.68e-5 | 6400 |
| spec-lp | cross | 800 | 6.945e-3 | 6.945e-3 | 0 | −1.68e-5 | 6400 |
| spec-lp | shared | 800 | 1.690e-2 | 1.140e-1 | 1.008e-1 | +3.29e-3 | 3200 |
| spec-lp | shared-cross | 800 | 1.303e-2 | 1.318e-2 | 0 | +3.29e-3 | 3200 |
| lp | own | 800 | 7.652e-3 | 6.416e-2 | 5.754e-2 | −1.13e-4 | 6400 |
| lp | cross | 800 | 6.628e-3 | 6.628e-3 | 0 | −1.13e-4 | 6400 |
| lp | shared | 800 | 7.102e-3 | 2.271e-2 | **1.602e-2** | +6.64e-6 | 3200 |
| lp | shared-cross | 800 | 6.681e-3 | 6.681e-3 | 0 | +6.64e-6 | 3200 |

T = 50 and T = 200 are in the JSON.

**Reproduction.** With `spec-lp`, the native implementation reproduces the spec's `c5_cross_out.txt` to every printed digit in all 12 runs. At T = 50 it matches the reference script's `run` to 1e-10 relative in all four modes (tested).

**F1 criteria** (§4):

| | Criterion | Result |
| --- | --- | --- |
| (a) | certificate ≥ NC | **holds** in all 24 runs (both solvers, T = 50, 200, 800, four modes) |
| (b) | Δ ≡ 0 for cross and shared-cross | **holds** for both solvers, every round |
| (c) | Identity 1.3 to 1e-12·W | **holds**, ≤ 7e-17·W |
| (d) | own and shared mismatch/W > 0.05 at T = 800 | **pinned under spec-lp** (0.154, 0.101). **Counterexample under lp:** shared = 0.016 < 0.05 (own = 0.058 passes narrowly) |
| (e) | own and cross trunk trajectories bitwise identical | **holds** for both solvers at every T |

## The (d) counterexample is selection, not a solver defect: E (`training/c5_selection.py`, `results/c5-cross/selection.json`)

**1. Same ranges, both solvers exact.**
- Along the lp run (T = 200), every continuation solve was repeated with spec-lp at the same ranges.
- Own mode: 1,600 solves, of which 1,452 differ.
- Over all of them, the larger local gap of the two is 1.4e-15, and their seat-0 values differ by at most 2.2e-16. Every pair is an exact equilibrium with the same value.

**2. Where the plans differ.**
- In own mode, 1,153 rows differ on-path (positive own realization reach under either plan) and 2,218 off-path (zero reach). Total variation reaches 1 in both classes: pure-strategy vertex switches.
- The most frequent on-path differences:
  - obs 2, row 17 (seat 1, 390 solves);
  - obs 5, rows 5 and 27 (seat 0, about 350);
  - obs 9 and obs 12, seat-1 rows (8 each).
- Off-path differences are at obs 5 rows 6, 7, 18 and 19 (398 and 350), and at obs 9 row 9 and obs 12 row 12 (319).
- The per-row counts are in the JSON.

**3. The mismatch is selection jumps.**
- In own and shared modes, each Δ_i^t compares two continuations of the same solver (accumulated against used).
- A boundary state counts as a **jump** in a round when the two have different on-path supports. Δ is then recomputed with leaves at jump states only, and at the other states only.

| run (T = 800) | mismatch/W | jump part | rest | rounds with jumps / diagnostics |
| --- | ---: | ---: | ---: | --- |
| lp, own | 0.0575 | 0.0575 | 0 | 288 / 1599 |
| lp, shared | 0.0160 | 0.0159 | 7.8e-5 | 242 / 1599 |
| spec-lp, own | 0.1539 | 0.1539 | 0 | 632 / 1599 |
| spec-lp, shared | 0.1008 | 0.1007 | 1.6e-4 | 576 / 1599 |

- **Own:** all of the own-mode mismatch comes from selection jumps.
- **Shared:** all but about 1e-4 does; the small rest is shared's stale-y re-evaluation at the new range.
- **Why the sizes differ.** The two exact selections jump at different rates (288 against 632 rounds), which accounts for the different mismatch sizes.
- **Qualified interpretation (E, one fixture).** The size of the own and shared mismatch is solver- and selection-dependent. (d) is a property of the spec LP's vertex selection, consistent with the spec's mechanism finding (C).

**4. Selection robustness of (a)–(c) and (e).**
- HiGHS dual simplex and interior point with crossover select exactly as the default on F1 (recorded).
- Presolve-off Dantzig pricing selects a different exact vertex at 40 of 60 random range pairs (gap ≤ 8e-16).
- Under all three, (a), (b), (c) and (e) hold at T = 50 and 200.

## Matched strategic work: E (`training/c5_matched.py`, `results/c5-cross/matched.json`)

This is a brief comparison. **Matched work means matched continuation solves:**
- the two-solve modes (own, cross) run T rounds;
- the one-solve modes (shared, shared-cross) run 2T rounds, so they also get twice the trunk updates.

**Fixtures.**
- F1 with both LPs.
- Leduc at d2: native, eight boundary states, trunk terminals; independent LP.

**Measurements.** Single core, at nice 19, with the load recorded. Seconds are this Python driver's, comparable only to each other.

| fixture | solves | mode | NC | certificate | mismatch/W | Ω/W | s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| F1, lp | 3200 | own (400 rounds) | 8.93e-3 | 5.28e-2 | 4.38e-2 | −1.7e-4 | 16.0 |
| | | cross (400) | 8.93e-3 | 8.93e-3 | 0 | −1.7e-4 | 16.4 |
| | | shared (800) | 7.10e-3 | 2.27e-2 | 1.60e-2 | +6.6e-6 | 16.0 |
| | | shared-cross (800) | 6.68e-3 | 6.68e-3 | 0 | +6.6e-6 | 16.3 |
| F1, spec-lp | 3200 | own (400) | 1.19e-2 | 1.69e-1 | 1.59e-1 | −1.2e-4 | 10.7 |
| | | cross (400) | 9.95e-3 | 9.95e-3 | 0 | −1.2e-4 | 10.7 |
| | | shared (800) | 1.69e-2 | 1.14e-1 | 1.01e-1 | +3.3e-3 | 11.3 |
| | | shared-cross (800) | 1.30e-2 | 1.32e-2 | 0 | +3.3e-3 | 10.5 |
| Leduc d2, lp | 1600 | own (100) | 2.32e-2 | 2.43e-1 | 2.23e-1 | −1.1e-3 | 10.7 |
| | | cross (100) | 2.01e-2 | 2.01e-2 | 0 | −1.1e-3 | 11.0 |
| | | shared (200) | 2.06e-2 | 1.92e-1 | 1.31e-1 | +4.5e-2 | 11.7 |
| | | shared-cross (200) | 3.07e-2 | 6.04e-2 | 0 | +4.5e-2 | 11.0 |

The smaller budgets (800 and 400 solves) are in the JSON.

**Reading (E; finite runs, one fixture each, no ranking claim).**
- **Certificates.** Cross and shared-cross are the only modes whose certificate is informative: zero mismatch, and the certificate is within 1e-10 to 0.03 of NC. Own and shared certificates stay above 0.02–0.24 at every budget.
- **NC at equal solves.**
  - F1: shared-cross is lowest under lp, while cross is lowest under spec-lp.
  - Leduc d2: cross is lowest; shared-cross is worst in NC and has a large Ω/W (+4.5e-2). Ω is shared's price for best-responding against y solved at the old range (§1.3). It does not vanish at these budgets.
- **Wall time.** Equal at equal solves: the continuation LPs dominate.

**Identity 1.3 with trunk terminals.** In Leduc the trunk has terminals (folds), so v must include the trunk terminals' value under the profile the solve faced. With that term, Identity 1.3 holds to 2e-16·W on Leduc d2 (tested). On F1 there are no trunk terminals.

## Tests (`training/test_c5_cross.py`)

The default run takes 81 s; `NEGAMIX_C5_LONG=1` adds the T = 800 (d) test, which takes 79 s. The tests cover:
- the native G2 against the generator;
- the independent LP's exactness;
- reproduction of the reference script and of `c5_cross_out.txt`;
- (a), (b), (c) and (e) under both solvers;
- the selection evidence (same-ranges exactness, the jump split, third-selection robustness);
- (d), pinned under spec-lp with the lp counterexample asserted at its measured value;
- Leduc d2: (a), (b), Identity 1.3 with trunk terminals, and (e).

Boost Software License 1.0.
