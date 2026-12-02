# Native depth-limited recursive search (milestone S1)

A native (C++23), tabular, exact-belief, balanced depth-limited recursive PDCFR+ search on the #73 backend, with
exact boundaries, both topologies, the boundary contract for later range-conditioned (neural) evaluators, and the
stage A–D studies: correctness, Leduc search quality, depth × iterations with iterative deepening and optimizer-state
provenance, and an LD6 smoke test. No neural evaluation, learned beliefs or SoG code is involved.

> **S2 update.** From S2 on, the deployed profile of an equilibrium boundary is the exact complete-strategy average (below). #67's re-solve deployment, which the S1 tables below call "re-solve" or "stitched average", is kept as a control. S1 tables are unchanged.

## Result in brief

- **Correctness (stage A).**
  - **Full depth.** The native search reproduces #67's Python `RecursiveCFR` and the #73 backend bitwise: all four strategic arrays and the clocks at rounds 1, 2, 17 and 64 (KP3, KP13, Leduc; LD6 against #73).
  - **Fixed-profile boundaries.** These are also bitwise equal to #67, both trajectories and stitched profiles, and equal to the uncut critic on the retained rows under a randomized profile.
  - **Equilibrium mode.** #67's continuation LP, used as an external evaluator, drives the native search through #67's equilibrium-mode trajectory bitwise.
  - **Topologies.** The procedural and materialized backups agree bitwise everywhere.
- **Equilibrium boundaries (stage B).**
  - **Matches #67.** At #67's Leduc round cut, the native nested PDCFR+ boundary tracks #67's LP within a few mBB: 41.0 / 29.5 / 28.4 mBB at 64 / 128 / 256 rounds, against #67's 40.7 / 29.2 / 26.8.
  - **Speed.** This takes 3.1 s instead of 36 s at 256 rounds, single core against #67's concurrent processes.
- **Full depth dominates.** In Leduc, KP13 and LD6, full-depth PDCFR+ beats every balanced depth-limited configuration at matched work, matched wall time and comparable memory. Leduc: 0.44 mBB after 1024 rounds in 0.034 s. The best depth-limited run reaches 1.9 mBB after 1024 rounds, using 1e9 history visits and 6.8 s.
- **Negative result 1: re-solved deployment stalls or degrades.** #67 deploys an equilibrium boundary by re-solving the continuation at the deployed average prefix ranges. With that deployment, Leduc depths 3–6 stall or get worse with more rounds; d4 goes from 188 mBB at 256 rounds to 369 mBB at 1024. A CFR-D-style accumulated deployment uses the same search and the same values: the realization-weighted average of the continuation solutions that the updates actually used. It converges steadily: d4 23.7, d6 5.9, round 6.3, d1 1.9 mBB at 1024 rounds. Most of the deployed loss is a hand-off and selection error, not error in the boundary values.
- **Negative result 2: zero range is a selection, not a limit.** The native solver selects a zero-range deviation value of 4.5 BB at #67's widest legal Leduc boundary. The LP vertex there is 3.5 BB, and the positive-range limit is 1.5 BB. For entry factors 1e-6 and 1e-8 it is still at 3.9 and 4.5 BB after 20,000 nested iterations. Over the same runs the ranged conditional saddle gap is already 1.7e-6 and 1.5e-8. Solver tolerance certifies nothing about zero- or near-zero-range types.
- **Negative result 3: fixed-profile boundaries fail with a uniform blueprint.**
  - **Leduc.** Stitched exploitability is 680–1170 mBB at every depth. #67's 924.7 mBB round cut is reproduced exactly.
  - **LD6 obs 2.** At depths 2 and 4 the fixed profile fails the deterrence regression: margin +0.02 / +0.04, substitution gain 3.5 / 6.5 milli-units.
  - **Where it is harmless.** The LD6 depth-6 boundary states have public reach ≤ 1e-17, so the boundary does not matter (2.5e-8 at 256 rounds, equal to full depth).
- **Negative result 4: deepening does not beat uninterrupted full depth.**
  - **Matched rounds.** No ladder (cold, policy warm start, #67-compatible carry, heuristic all-row carry) beats uninterrupted full depth at matched total rounds. Leduc 384 rounds: 1.21 mBB uninterrupted against ≥ 4.55 mBB for every ladder.
  - **Leduc provenance.** No row is #67-compatible, so compatible = policy warm start, as in #67. Carrying all rows' regrets is the worst variant.

## Scope and fixed choices

| Item | Choice |
| --- | --- |
| Games | KP3 (`kuhn`), KP13 (`kuhn13`), Leduc, LD6 (#73 rules), plus a three-type control game |
| Beliefs | Exact: every compatible hidden history enumerated, including zero own reach |
| Optimizer | #73 `apply_seat`, `PredictiveDcfrPlus{alpha 2.3, beta 0, gamma 5, damping 1}` (= `schedule_named("pdcfr+")`, #67's `SCHEDULES['pdcfr+']`), alternating seat 0 then seat 1, zero initial regrets, current = blueprint (uniform), realization average with fade ((t−1)/t)^5, rt = at = clock |
| Depth | Public strategic decision depth: number of decision histories on the path; chance traversed, not counted |
| Boundaries | (1) full depth; (2) exact fixed profile; (3) independently solved continuation equilibrium (native nested PDCFR+); external (Python: #67's LP as an offline oracle) |
| Not done | Rollouts, PUCT, pruning, selective reductions, unbalanced trees and corrective re-search (interfaces only; see S2/S3), #67's typed caps, neural boundaries |

## Architecture (`cpp/include/negamix/search/`)

The search is additive to the #73 headers, which are unchanged. It uses static polymorphism throughout: `GameRules`, `ImplicitGame`, the new `RangeEvaluator` concept and compile-time topology selection. There is no virtual dispatch in any traversal. The pybind11 module has one small virtual interface at the Python boundary, called once per batch of rounds.

| Header | Role |
| --- | --- |
| `horizon.hpp` | `Horizon` = set of cut observations (public decision states). `balanced_horizon(game, d)`, `predicate_horizon` (Leduc `round`: cut where round = 1), `explicit_horizon` (any per-public-state assignment), `deepen_at` (S3 hook: deepen one boundary state by one decision level), `observation_depths` (verifies that depth is constant per observation). |
| `forest.hpp` | `Forest<R>`: root histories with private entry types plus a horizon. The prefix problem is `{game root}` cut at the horizon; a continuation problem is the uncut forest of one boundary state's hidden histories. Discovery records local rows (global Python order, local parents, entry sequences emptied), complete-information-set checks (`count == occurrences`, else "horizon splits an information set"), `BoundaryState`s, and provenance (`changed` = some occurrence's continuation reaches a cut). |
| `backup.hpp` | `ProceduralBackup<R>` (regenerated histories) and `MaterializedBackup<R>` (prefix or continuation stored in preorder arrays; boundary histories are leaves). Both implement seat CFVs with leaf values and root entry reaches, root values, and typed best responses. The arithmetic order is that of #73, so the topologies are bitwise equal and full depth equals #73. |
| `evaluators.hpp` | The boundary contract (`BoundaryRequest` / `BoundaryResponse`, `RangeEvaluator`, `DeployingEvaluator`), `Work` counters, `NoBoundary`, `FixedProfile<R, M, Typed>`, `ContinuationSolver<R, M>` + `NestedEquilibrium<R, M>`, `External`. |
| `solver.hpp` | `Solver<R, Materialized, Evaluator>`: rounds, seat updates (prepare → evaluate → leaves → backup → realization → `apply_seat` per clock group), stitching (re-solve and accumulated), export/import (resume), `transfer_from` / `transfer_global` (provenance), memory split. |
| `diagnostics.hpp` | Brute-force CFVs, counterfactual masses, public reach, sequence-form values (for best-response continuations). |
| `control.hpp` | `ThreeType`: #67's synthetic zero-range control as a game. |
| `cpp/python/search_module.cpp` | Module `negamix_search` (`Search`, `nested_solve`, `deepen_at`, `best_responses`, `exploit`, `counterfactual_values`, `reach_statistics`, `sequence_values`, `game_info`). |

**Seat update (round t, seat i)** — frozen-profile semantics as in #67 `RecursiveCFR.step` and #73 `Procedural::round`:

1. Own reach of every prefix row from the current profile (parent chain).
2. Both seats' boundary ranges: for each boundary state and type, x_s[t] is the own reach of the type's entry sequence. The masses are M_s[t] = Σ_{h: t_s(h)=t} c(h) x_{1−s}[t_{1−s}(h)].
3. One batched evaluator call over all boundary states.
4. Leaf values for seat i.
5. Seat-i CFV backup over the prefix.
6. Realization weights.
7. `apply_seat` for each distinct row clock.

Seat 1's update sees seat 0's updated profile, including at the boundary.

**Stitching.**
- **Prefix rows.** These take the normalized realization average (uniform where unobserved) or the current policy.
- **Fixed profile.** Rows below the horizon keep the blueprint.
- **Equilibrium boundary.** The rows below the horizon are replaced either by a fresh nested solve at the deployed prefix ranges (`stitch`, #67's semantics), or by the accumulated CFR-D continuation (`stitch_accumulated`, see stage C). Exploitability is exact global half-NashConv of the complete stitched profile (#73 best responses).

**Work counters** (`Work`, per search and separately for deployment):
- prefix history visits, including boundary leaves;
- setup visits (forest discovery and materialization);
- strategic rows updated;
- boundary calls, requests (public states) and histories, maximum batch, cache hits;
- fixed-profile continuation visits;
- nested solves, iterations, history visits, rows updated, unreached solves;
- maximum, mean and last nested gap.

**Memory** (`Solver::memory()`), in bytes:
- **Topology.** Implicit game representation, prefix forest tables, prefix history arrays when materialized.
- **Strategic.** Prefix optimizer arrays, clocks, blueprint.
- **Working.** Traversal and boundary buffers.
- **Evaluator.** Split the same way. A fixed-profile evaluator reports its setup peak (continuation forest and arrays); only u(h) persists.

## Boundary contract (and the neural plug-in contract)

The engine calls `evaluate(batch, out, work)` once per seat update. The batch has one request per public boundary state.

| Field | Meaning |
| --- | --- |
| `state->observation`, `actor`, `depth` | The public boundary state (C++ observation label = `Benchmark` / `LD6Benchmark` public-state index), the seat to act there, its public decision depth |
| `state->chance[h]`, `history_type[s][h]` | Every compatible hidden history h with absolute chance c(h) and private entry types. The history list *is* the compatibility structure (card removal: absent pairs) |
| `state->channel_of_type[s][t]` | Type t of seat s = its private channel at that public state: its complete private observation history (a card; LD6's tuple of own rolls, so LD6 types grow with depth: 6, 36, 216). Types are numbered in depth-first first-appearance order |
| `range[s][t]` | Own realization reach x_s of type t's entry sequence under the current prefix policy. Unnormalized, possibly zero |
| `mass[s][t]` | M_s[t] = Σ_{h: t_s(h)=t} c(h) x_{1−s}[t_{1−s}(h)], computed exactly by the engine |
| `seat` | The seat whose update asked (both seats are returned) |

**Returned values.**
- **Typed evaluators.** These return v_s[t] = B_s[t] / M_s[t] for both seats. This is a conditional counterfactual value in seat-s payoff units: rule payoff / units, positive = good for seat s (Leduc: big blinds).
- **Meaning of B_s[t].** B_s[t] is the counterfactual value of entering the boundary with type t. For an equilibrium boundary it is seat s's typed best response against the rival's selected continuation.
- **Rescaling.** Values must be invariant to positive rescaling of either range, so evaluators may normalize ranges into beliefs.
- **Zero counterfactual mass.** Where M_s[t] = 0, the value is ignored: the engine uses 0, so there is zero contribution and no replacement belief.
- **Zero own range.** Where x_s[t] = 0 but M_s[t] > 0, the value is used: it prices an off-support deviation, and this is where equilibrium selection matters (below).
- **Leaf values.** The engine forms leaf(h) = (1 − 2i) v_i[t_i(h)] for seat i's traversal. The parent accumulates q[I, a] += (1 − 2i) c(h) x_{1−i}(h) leaf(h), which pools B_i once per type.
- **History-resolved evaluators** (the exact fixed profile) return one player-0 value u(h) per hidden history instead.

**Plugging in a network later.**
- **Python route.** The `External` evaluator is already the route, and it is tested: `search.begin_round()`, then for each seat `requests = search.prepare(seat)`, where each request has `observation`, `range0/1` and `mass0/1`.
- **Network outputs.** The network returns `(v0, v1)` per request, and `search.finish(seat, values)` completes the update.
- **Static data.** `search.info()['boundary']` gives the static part of each boundary state: chance, types per history, channels.
- **Contract check.** `FixedProfile<..., Typed=true>` checks the typed path against the history-resolved one. It runs through the same contract and reproduces the fixed-profile trajectory within 1e-9 after 9 rounds (CFVs within 1e-12).
- **Native route.** A native network would implement `RangeEvaluator` directly. The batch is all boundary states of a seat update, and the call and batch counters are in `Work`.

## The three boundary kinds

| Boundary | What the leaf value is | Status |
| --- | --- | --- |
| Full depth | No boundary: terminal payoffs. | Bitwise = #73 and #67 |
| Exact fixed profile | u(h): conditional history payoff under both seats' fixed blueprint continuation, by one recursion per boundary history at setup. With the prefix it defines a fixed finite game. | Bitwise = #67; = uncut critic on retained rows |
| Continuation equilibrium (native nested PDCFR+) | v_s[t] from an independent PDCFR+ solve of the boundary state's continuation given both ranges. The solver runs #73 PDCFR+ from uniform with zero regrets, independently per request, for N iterations (or until a conditional saddle gap ≤ tolerance). Seat-i CFVs use c(h) and the rival entry reach; averaging weights use continuation-only own reach, so zero-range types also get a response and a deployable average. Ranges are rescaled by their maxima. Values are typed best responses against the rival's average continuation. A solve is reused when both ranges are bitwise unchanged (as #67's cache). | Not an oracle: selection, tolerance and zero range below |
| External | Python-supplied typed values. With #67's `ContinuationLP` this is an offline exact LP oracle. | Reproduces #67 equilibrium mode bitwise |

**Two kinds of boundary.**
- **Fixed profile: a fixed game.** The fixed-profile boundary turns the prefix into a fixed finite game, and the search solves that game. Its stitched exploitability is the true game's exploitability of "prefix equilibrium + blueprint continuation". With a uniform blueprint this is poor unless the boundary is unreachable.
- **Equilibrium: a range-dependent value function.** The equilibrium boundary changes the effective game every update. Its values depend on which continuation equilibrium is selected at the current ranges, and its gap certificate covers only ranged types.

## Zero range: native reproduction

From `results/native-search/zero-range.json` (`probe_native_zero_range.py`):

- **Three-type control, as a game.** With B and C absent, the rival is indifferent; PDCFR+ keeps its uniform initialization, so B's value is 0, the half mixture. With range ε = 1e-2, 1e-4 or 1e-6 on B, B's value is −1.000000; on C it is +1.000000. The scalar is −ε in both cases: continuous. The selected deviation vector jumps.
- **#67's 90 sparse Leduc tests** (15 round-cut leaves × 2 seats × 3 supported types):
  - **Inside the LP witness interval.** The native zero-range deviation values of the absent types lie inside the interval spanned by #67's two LP witnesses in 70/90 tests at 256 iterations and 82/90 at 4096 iterations.
  - **Outside.** The remaining tests are outside by up to 0.125 BB. Two witnesses do not bracket the whole equilibrium face.
  - **Distance.** Native and the nearer witness differ by up to 3 BB.
  - **Gap.** The ranged gap is ≤ 1.3e-4 at 256 iterations and ≤ 7.7e-12 at 4096.
- **#67's widest legal path** (kk|K, seat 0 holding J, K entering with factor ε):

| ε | LP (#67) deviation | native 256 it. | native 2048 it. | native 20000 it. | ranged gap at 20000 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.5 | 4.500 | 4.500 | 4.500 | ~0 |
| 1e-2 | 1.5 | 1.505 | 1.500 | 1.500 | 6.5e-16 |
| 1e-4 | 1.5 | 3.931 | 3.413 | 1.518 | 2.4e-6 |
| 1e-6 | 1.5 | 4.478 | 4.340 | 3.948 | 1.7e-6 |
| 1e-8 | 1.5 | 4.500 | 4.498 | 4.483 | 1.5e-8 |

The scalar value per unit joint mass moves smoothly from −0.4900 to −0.5000. The selected deviation is discontinuous at zero, and two selections differ there: LP 3.5, native 4.5. A finite nested solve reaches the positive-range limit only once ε × iterations is large: the rival's incentive to deter K is proportional to ε. The ranged gap still certifies to ~ε, so a gap tolerance does not detect the problem.

## Correctness evidence (stage A)

| Gate | Where | Result |
| --- | --- | --- |
| Full depth = #73 `Procedural` PDCFR+, all four arrays, rounds 1, 2, 17, 64 (LD6: 1, 2, 5) | CTest `test_search` | bitwise, KP3/KP13/Leduc/LD6, both topologies |
| Full depth and fixed-profile boundaries = #67 `RecursiveCFR`: four arrays + clocks at rounds 1, 2, 17, 64; stitched average and current; active/compatible masks | `test_native_search` | bitwise, KP3 full/d1/d2, KP13 full/d1/d2, Leduc full/round/d2/d4, both topologies |
| LD6 full depth = #73 `negamix_cpp` | `test_native_search` | bitwise |
| Fixed-profile cut q = uncut q on retained rows (random profile); = #73 materialized CFVs; = #67 `seat_backup` | both suites | bitwise (KP3 d1/d2, KP13 d1/d2, Leduc d1–d4/round, LD6 d2/d4) |
| CFVs, chance handling and realization accounting vs brute-force history enumeration | both suites | within 1e-12 (incl. LD6 d4) |
| Stitched best responses = `generic_neural_tree.best_responses` | `test_native_search` | bitwise |
| #67 LP as external evaluator = #67 equilibrium mode | `test_native_search` | bitwise (KP3 d1 6 rounds, KP13 d2 4, Leduc round 2) |
| Native nested vs LP | `test_native_search` | ranged gap < 2e-3 after 2000 iterations; native typed BR bounds bracket the LP value |
| Typed contract = history-resolved | both | 1e-12 (CFVs), 1e-9 (9-round trajectories) |
| Procedural = materialized with nested boundaries: states, stitched (re-solve and accumulated) | both | bitwise |
| Resume (export/import) = uninterrupted run | both | bitwise |
| Provenance: compatible rows KP3 3, KP13 13, Leduc 0; state after `transfer` = #67 `deepen(..., 'compatible')` | both | exact / bitwise |
| Three-type zero range; Leduc widest-path continuity | both | as above |
| `deepen_at` unbalanced horizon extends the prefix | both | yes |
| Existing #73 suite | CTest 5 + `test_cpp_backend` (16), `test_recursive_depth` (8) | all pass unchanged |

## Stage B: Leduc search quality (exact beliefs)

**Matched semantics.**
- **Shared settings.** All three methods run PDCFR+ with the same parameters, the same uniform start and #67's round cut, where applicable.
- **Deployment.** Deployment is the stitched realization average: re-solved at the average ranges for (3), as in #67.
- **Certificate.** The pinned-root certificate is #67's `PinnedOracle` (root rows of seat 0 pinned, every descendant free).
- **Unavoidable differences.**
  - The native equilibrium is a finite PDCFR+ average rather than an LP vertex, so it is a different selection with a nonzero gap.
  - History visits include setup (discovery, and materialization when materialized), so they differ slightly from #67's counts (65,824 vs 64,128 at 16 rounds).
  - Native times are single core. #67's are concurrent processes.

| Mode (round cut unless noted) | Rounds | Pinned loss | Stitched (re-solve) | Stitched (accumulated) | Search history visits | Nested iterations | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full depth | 16 | 7.624 | 102.8 | | 65,824 | | 0.0007 |
| Full depth | 64 | 0.810 | 14.86 | | 251,680 | | 0.0018 |
| Full depth | 1,024 | 0.0169 | 0.437 | | 3,968,800 | | 0.034 |
| Fixed profile | 256 | 54.26 | 924.7 | | 135,184 | | 0.0015 |
| Nested 256 | 16 | 15.18 | 69.14 | 107.8 | 2.50e7 | 103,680 | 0.18 |
| Nested 256 | 64 | 4.903 | 40.96 | 24.90 | 1.12e8 | 464,640 | 0.78 |
| Nested 256 | 128 | 2.944 | 29.47 | 16.23 | 2.30e8 | 952,320 | 1.60 |
| Nested 256 | 256 | 2.417 | 28.35 | 12.99 | 4.66e8 | 1.93e6 | 3.08 |
| Nested 256 | 1,024 | 0.293 | 21.92 | 6.31 | 1.89e9 | 7.82e6 | 12.7 |
| Nested 32 | 1,024 | 1.069 | 22.88 | 10.65 | 2.43e8 | 977,760 | 1.74 |
| Nested 2048 | 1,024 | 0.224 | 19.41 | 6.37 | 1.50e10 | 6.26e7 | 108 |
| Nested, tolerance 1e-4 (≤ 4096) | 256 | 1.984 | 27.52 | 11.82 | 1.37e9 | 5.36e6 | 8.4 |
| #67 LP equilibrium (Python) | 16 / 64 / 128 / 256 | 6.16 / 5.31 / 3.04 / 1.85 | 77.5 / 40.7 / 29.2 / 26.8 | | 12,424 … 135,304 + 978 … 15,828 LPs | | 2.7 … 36.3 |
| #67 full depth (Python) | 16 / 64 / 1,024 | 7.624 / 0.810 / 0.0169 | 102.8 / 14.86 / 0.437 | | 64,128 … 3,967,104 | | 0.6 … 14 |
| #67 fixed profile (Python) | 256 | 54.26 | 924.7 | | 135,304 | | 1.0 |

**Stage B comparison.**
- **Exact reproduction.** Full depth and fixed profile reproduce #67's numbers exactly; the trajectories are bitwise equal.
- **Native nested against #67's LP.**
  - **Stitched exploitability.** At 64–256 rounds it is within 0.3–1.6 mBB of #67's LP.
  - **Pinned loss.** This is higher at 16 rounds (15.2 vs 6.2) and similar afterwards.
- **Inner budget.** 32 vs 2048 nested iterations changes the 1024-round re-solved result only between 19 and 23 mBB. Solving the continuation more accurately does not fix the deployed profile.
- **Accumulated deployment.** It lowers the deployed exploitability by 40–70% from 64 rounds on.

## Stage C: depth × iterations (Leduc, KP13)

Stitched average exploitability. For nested (256 iterations), cells are "re-solve / accumulated". Leduc is in mBB/hand, KP13 in milli-units. Materialized backups. Complete tables, including the procedural topology, are in `results/native-search/report.md`.

| Leduc | @16 | @64 | @256 | @1024 | Search visits @1024 | Seconds @1024 | Prefix rows | Boundary states |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 102.8 | 14.86 | 2.698 | 0.437 | 3.97e6 | 0.034 | 288 | 0 |
| d1 nested | 11.2 / 13.3 | 10.6 / 8.47 | 8.82 / 2.93 | 7.22 / 1.87 | 1.01e9 | 6.8 | 3 | 2 |
| d2 nested | 35.2 / 36.4 | 26.8 / 19.9 | 16.6 / 8.92 | 11.4 / 5.68 | 1.97e9 | 12.9 | 9 | 8 |
| d3 nested | 81.3 / 97.1 | 171 / 43.3 | 170 / 20.0 | 89.9 / 8.00 | 1.86e9 | 12.7 | 33 | 19 |
| d4 nested | 253 / 245 | 192 / 109 | 188 / 42.2 | 369 / 23.7 | 1.53e9 | 9.1 | 90 | 27 |
| d5 nested | 155 / 154 | 145 / 73.8 | 260 / 38.6 | 268 / 16.0 | 9.56e8 | 6.4 | 171 | 24 |
| d6 nested | 162 / 175 | 64.1 / 68.2 | 28.8 / 14.6 | 70.7 / 5.91 | 3.80e8 | 3.1 | 243 | 12 |
| round nested | 69.1 / 108 | 41.0 / 24.9 | 28.4 / 13.0 | 21.9 / 6.31 | 1.89e9 | 12.7 | 18 | 15 |
| d1–d6, round fixed profile | 678–1170 | 703–1170 | 694–1170 | 696–1170 | ≤ 3.4e6 | ≤ 0.03 | | |

| KP13 | @16 | @64 | @256 | @1024 | Search visits @1024 | Seconds @1024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 3.82 | 9.3e-4 | 2.4e-7 | 5.8e-11 | 2.88e6 | 0.017 |
| d1 nested | 30.6 / 31.0 | 47.0 / 8.50 | 44.9 / 3.96 | 43.3 / 2.00 | 6.58e8 | 3.0 |
| d2 nested | 24.4 / 15.4 | 34.0 / 6.41 | 8.44 / 1.61 | 7.01 / 0.786 | 4.92e8 | 1.8 |
| d1 / d2 fixed profile | 326.9 / 136.0 | 326.9 / 135.7 | 326.9 / 135.7 | 326.9 / 135.7 | ≤ 2.2e6 | ≤ 0.012 |

**Matched work, wall time and memory** (best stitched average reached within the budget; Leduc; nested deployment re-solve / accumulated):

| Budget | full | d1 nested | d2 nested | d6 nested | round nested |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1e6 search visits | 2.70 | 85.6 / 475 | 163 / 615 | 979 / 1110 | 426 / 697 |
| 1e8 search visits | 0.437 | 8.56 / 8.47 | 28.7 / 25.8 | 28.8 / 14.6 | 47.8 / 44.3 |
| 0.01 s | 2.70 | 85.6 / 475 | 163 / 615 | 979 / 1110 | 426 / 697 |
| 1 s | 0.437 | 8.56 / 4.91 | 26.8 / 19.9 | 28.8 / 14.6 | 41.0 / 24.9 |
| 10 s | 0.437 | 7.22 / 1.87 | 12.7 / 4.85 | 28.8 / 5.91 | 21.0 / 11.7 |
| Native bytes (materialized) | 308 KiB | 273 KiB | 305 KiB | 360 KiB | 342 KiB |
| Native bytes (procedural) | 102 KiB | 110 KiB | 136 KiB | 153 KiB | 165 KiB |

**Memory.**
- **Depth limits do not save memory in Leduc.**
  - The prefix strategic state shrinks (36 KiB → 7–31 KiB).
  - The equilibrium evaluator keeps a continuation strategic table per boundary state (5–33 KiB) and its own topology.
- **Procedural backups** store no history arrays: Leduc full depth is 32 KiB of topology against 193 KiB materialized.
- **LD6.** Full depth is 1.8 MiB procedural against 34 MiB materialized (25 MiB of history arrays).
- **Process peak RSS** is ~320 MiB in every run, dominated by Python, SciPy and Numba (certificate imports).

**Single-core timing** (interleaved, median of 3 repeats, load average 1.2–1.9 from one other nice-19 job; `results/native-search/timing.json`):

| Configuration | Materialized round | Procedural round | Materialized ns / history visit | Procedural ns / history visit |
| --- | ---: | ---: | ---: | ---: |
| Leduc full depth | 0.0225 ms | 0.0552 ms | 5.8 | 14.3 |
| Leduc round, fixed profile | 0.0038 ms | 0.0078 ms | 7.5 | 15.3 |
| Leduc d1 / d2 / d4 / d6 / round, nested 256 | 5.9 / 11.7 / 8.0 / 2.0 / 10.2 ms | 16.3 / 26.3 / 19.6 / 3.3 / 23.7 ms | 5.4–6.9 | 9.2–15.5 |
| KP13 full depth / d2 nested 256 | 0.0127 / 1.49 ms | 0.0288 / 3.67 ms | 4.5 / 3.1 | 10.2 / 7.6 |
| LD6 full depth | 4.29 ms | 19.5 ms | 6.1 | 27.7 |
| LD6 d4 fixed profile / nested 32 | 0.046 / 301 ms | 0.193 / 1176 ms | 5.9 / 6.5 | 24.8 / 25.4 |

The #73 backend measured 0.021 ms (materialized) and 0.053 ms (procedural) per Leduc round on a loaded host; the search engine's full-depth path matches it.

### Iterative deepening and optimizer-state provenance

**State-provenance rules** (`Solver::transfer_*`; carried rows are recorded in every trace):

- **Exact continuation of the same problem.** Same game, same horizon, same evaluator: `export_state` / `import_state` carries all four arrays, clocks and the round count, and is bitwise equal to an uninterrupted run (tested). This is the only transfer with the original convergence guarantee. The accumulated (CFR-D) continuation of the nested evaluator is evaluator state outside this export.
- **cold.** New problem from the blueprint, zero memory.
- **policy.** The current policy of previously active rows is copied; regrets, averages and innovations are zero; clocks restart. This is a valid initialization only.
- **compatible (#67).** Rows whose continuation lay entirely inside the old horizon for every occurrence also keep regret, average, innovation and their own clock. Their local experiment is unchanged; they are carried as historical contributions for the historical rival profiles. This is partial reuse, with no convergence theorem for the combined run.
- **all (heuristic, labelled).** Every previously active row's arrays and clock are carried, including rows whose continuation payoffs changed. This is a transfer to a changed problem.

Ladders d2 → d4 → full and d2 → round → full (Leduc) and d1 → d2 → full (KP13) were run with 32 or 128 rounds per stage.

| Ladder (rounds per stage) | Boundary | cold | policy | compatible | all | Carried rows (compatible) | Uninterrupted full depth at the same total |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Leduc d2,d4,full (128) | profile | 6.79 | 5.24 | 5.24 | 28.7 | 0, 0 | 1.21 (384 rounds) |
| Leduc d2,d4,full (128) | nested | 6.79 | 5.79 | 5.79 | 24.4 | 0, 0 | 1.21 |
| Leduc d2,round,full (128) | profile | 6.79 | 4.55 | 4.55 | 31.5 | 0, 0 | 1.21 |
| Leduc d2,round,full (128) | nested | 6.79 | 5.41 | 5.41 | 12.7 | 0, 0 | 1.21 |
| Leduc d2,d4,full (32) | profile | 35.4 | 66.0 | 66.0 | 58.3 | 0, 0 | 9.38 (96 rounds) |
| Leduc d2,d4,full (32) | nested | 35.4 | 35.0 | 35.0 | 54.0 | 0, 0 | 9.38 |
| Leduc d2,round,full (32) | profile | 35.4 | 29.5 | 29.5 | 45.7 | 0, 0 | 9.38 |
| Leduc d2,round,full (32) | nested | 35.4 | 53.2 | 53.2 | 34.6 | 0, 0 | 9.38 |
| KP13 d1,d2,full (32) | profile | 0.056 | 0.047 | 0.214 | 3.58 | 0, 13 | 8.3e-5 (96 rounds) |
| KP13 d1,d2,full (32) | nested | 0.056 | 0.070 | 0.407 | 0.804 | 0, 13 | 8.3e-5 |

Final stitched average exploitability. Cold equals full depth restarted for the last stage. Per-stage values, current policies and pinned losses are in `report.md`.

**Deepening findings.**
- **Provenance in Leduc.** No row is ever #67-compatible in Leduc, so compatible = policy warm start, as #67 reported.
- **Policy warm start.** It gives a small gain at 128 rounds per stage (4.6–5.8 vs 6.8 mBB) and is mixed at 32 rounds: it loses in two of four ladders.
- **Compatible carry in KP13.** Carrying the 13 compatible KP13 rows is worse than policy warm start (0.21 / 0.41 vs 0.05 / 0.07 milli-units).
- **Heuristic all-row carry.** This is the worst variant in 8 of the 10 ladders.
- **Against uninterrupted full depth.** Every ladder loses to uninterrupted full depth at the same total rounds, by a factor of 3 or more in Leduc and more than 500 in KP13. With nested boundaries the uninterrupted run is also far cheaper, because the shallow nested stages cost 1e8–4e8 visits.

### Deterrence diagnostics: Leduc obs 50 (krrc|Q|r) and obs 53 (krrc|K|k)

Both are seat-1 responses at depth 5. The deviator is seat 0: a raise at krrc|Q| for obs 50 and a check at krrc|K| for obs 53. The reference is a full-depth PDCFR+ average after 20,000 rounds (2.6e-8 BB), with reach 1e-16 at both states.

**Columns.**
- **Margin.** The deviator's advantage of the deviation over its best alternative, per type, in conditional units, maximized over types. It uses the deviator's best-response continuation, so a positive value means not deterred.
- **Gain.** The substitution gain at obs 50, in mBB: the exploitability reduction when the candidate's obs-50 rows are replaced by the reference's.
- **Reach.** The public reach of the state.

Values are for the final stitched average (1024 rounds).

| Run | Deployment | Exploitability | obs 50 margin | obs 50 gain | obs 50 reach | obs 53 margin | obs 53 reach |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | – | 0.437 | −0.052 | 0 | 6.0e-9 | −0.071 | 1.8e-8 |
| d1 nested | re-solve / accumulated | 7.22 / 1.87 | −0.008 / −0.006 | 0 / −0.48 | 2.7e-6 / 3.7e-5 | −0.162 / −0.142 | 7e-8 / 2.5e-5 |
| d2 nested | re-solve / accumulated | 11.4 / 5.68 | −0.004 / −0.005 | −0.80 / −0.85 | 4.2e-5 | −0.105 / −0.107 | 4e-7 / 7e-7 |
| d3 nested | re-solve / accumulated | 89.9 / 8.00 | +0.0003 / −0.002 | 0 / −1.0 | 1.4e-3 | +0.003 / −0.044 | 2.6e-3 / 3.1e-3 |
| d4 nested | re-solve / accumulated | 369 / 23.7 | +0.0002 / **+0.089** | 0 / 0 | 2.9e-3 / 3.2e-3 | +1e-5 / −0.028 | 4.7e-3 / 3.6e-3 |
| d5 nested (obs 50/53 are boundary states) | re-solve / accumulated | 268 / 16.0 | **+0.59** / −0.032 | **13.0** / 0 | 9.0e-4 | **+0.24** / −0.039 | 5.9e-4 |
| d6 nested | re-solve / accumulated | 70.7 / 5.91 | −0.0004 / −0.0004 | 0 / −0.77 | 2.2e-4 | −0.165 / −0.063 | 2.4e-4 |
| round nested 256 | re-solve / accumulated | 21.9 / 6.31 | −0.003 / +0.002 | 0 / −2.05 | 1.2e-3 | +0.0004 / −0.067 | 2.4e-3 / 2.8e-3 |
| round nested 2048 | re-solve / accumulated | 19.4 / 6.37 | −2e-7 / +0.0003 | 0 / −1.98 | 1.1e-3 | +3e-5 / −0.073 | 2.4e-3 |

**What the diagnostics show.**
- **Full depth and shallow nested cuts.** Full depth deters with large negative margins at negligible reach. The shallow nested cuts (d1, d2), whose continuation contains these states, also deter.
- **Boundaries upstream of these states (d3, d4, round).** With re-solved deployment the deterrent is lost: margins of about 0 to +0.003 BB, and the states are reached with probability ~1e-3. The re-solved continuation makes the deviator indifferent instead of deterring it.
- **Fragile states at the boundary (d5).** The re-solved continuation fails outright: margins +0.59 and +0.24 BB, and a 13 mBB substitution gain at obs 50, the largest per-state gain observed. This is the zero-range selection problem at exactly the state the brief flags.
- **Accumulated deployment.** It restores deterrence at d3 and d5, but leaves obs 50 undeterred at d4 (+0.089 BB) and marginally at the round cut (+0.002 BB).
- **Negative substitution gains.** Patching a single state with the reference's rows can hurt, because the rest of the candidate profile is adapted to its own response there.

## Stage D: LD6 smoke test (exact beliefs)

The reference is full-depth PDCFR+ after 3000 rounds (9.8e-15). obs 2 = 1a: seat 0 opens with the dominated claim 1, seat 1 accepts and responds. It sits at depth 2, so it is a boundary state of the d2 cut. Exploitability is in milli-units.

| Run | Rounds | Stitched avg | obs 2 BR-continuation margin | obs 2 substitution gain | obs 2 reach | Search visits | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full (materialized) | 32 / 256 | 3.09 / 2.4e-5 | −0.024 | 0 | 6.3e-8 | 2.3e7 / 1.8e8 | 0.34 / 1.64 |
| full (procedural) | 64 | 0.145 | −0.024 | 0 | | 4.6e7 | 1.24 |
| d2 fixed profile | 256 | 247.7 | **+0.021** | **3.54** | 1.8e-9 | 8.5e5 | 0.06 |
| d4 fixed profile | 256 | 48.9 | **+0.040** | **6.49** | 5.5e-10 | 2.7e6 | 0.08 |
| d6 fixed profile | 256 | 2.5e-5 | −0.025 | 0 | 5.8e-8 | 1.5e7 | 0.21 |
| d2 nested 32 (re-solve = accumulated) | 32 | 4.48 | −0.030 | 0 | 0.028 | 7.6e8 | 5.5 |
| d4 nested 32 | 32 | 5.16 | −0.027 | 0 | 0.022 | 1.3e9 | 9.6 |
| d6 nested 32 | 32 | 3.07 | −0.028 | 0 | 0.015 | 1.1e9 | 7.0 |
| d6 nested 128 | 16 | 6.54 | −0.051 | 0 | 0.030 | 2.1e9 | 15.3 |

**Stage D findings.**
- **Fixed profile at d2 and d4.** It fails the obs 2 regression: the deviation is profitable, and patching obs 2 alone removes 3.5–6.5 milli-units.
- **Nested boundaries.** They deter at obs 2 even when obs 2 is itself the boundary (d2). The run is still young: claim 1 keeps up to 9% probability at 32 rounds.
- **The d6 cut.** It is harmless: its boundary states have public reach ≤ 1e-17 under the converged prefix, so the fixed-profile d6 run equals full depth (2.5e-8 at 256 rounds).
- **Cost.**
  - Full depth reaches 3.1 milli-units in 0.34 s, the level the nested runs reach in 5–10 s at 32 rounds.
  - At d4/d6, the re-solved and accumulated deployments give identical exploitability, because the boundary states are not reached by either best response.
- **Certificate.** The pinned-root certificate was not attempted for LD6: it needs the Python tree and an LP over the full LD6 sequence form.

## What works and what fails

**Works.**
- **Exact native depth-limited search.** It covers bitwise parity with #67 and #73, the typed range-conditioned contract, both topologies, and LD6's growing types.
- **Speed.**
  - Native nested equilibrium is roughly 10× faster than #67's Python LP at equal rounds.
  - Full-depth native PDCFR+ is ~400× faster than #67's Python full depth (0.034 s vs 14 s for 1024 Leduc rounds).
- **CFR-D-style accumulated deployment.** With an equilibrium boundary it converges steadily at every depth.

**Fails or does not pay off.**
- **Balanced depth limits in these games.** At matched work, time and memory, no balanced depth limit beats full depth in Leduc, KP13 or LD6.
- **Re-solved deployment (#67's hand-off).** It stalls or degrades at depths 3–6.
- **Fixed-profile boundaries with a uniform blueprint.** They are a fixed-game diagnostic only. They fail deterrence in LD6 at d2 and d4.
- **The equilibrium boundary is not an oracle.**
  - Its zero-range values are solver selections (4.5 BB native vs 3.5 BB LP), and its convergence to the positive-range limit is unbounded as ε → 0.
  - The gap tolerance does not see this.
  - It loses deterrence when the fragile state is at the boundary (Leduc d5).
- **Deepening and transfer.** Neither iterative deepening nor optimizer-state transfer across horizons beats uninterrupted full depth. Carrying changed rows' regrets is harmful.

## Deviations and limitations

- **History counts.** History visits include setup visits (forest discovery, and materialization when materialized), so they differ slightly from #67's counts. Deployment solves are counted separately (`deploy_work`); they are not in the search budget.
- **Accumulated deployment is an addition.** The CFR-D-style accumulated deployment is not #67's semantics. It is reported next to #67's re-solve semantics, as a diagnostic of the CFV hand-off, not as a replacement.
- **Nested strategic tables.** The nested evaluator keeps one continuation strategic table per boundary state (persistent, counted as evaluator strategic bytes). A shared scratch table would reduce this.
- **Timings.**
  - **Host conditions.** Timings are single core, with one other single-threaded nice-19 job on the host (load average 1.2–2.2, recorded per sample in every trace).
  - **Robust numbers.** The interleaved timing pass gives the robust per-round numbers. The run traces' seconds include sample-to-sample load drift.
- **Process RSS.** Peak RSS is dominated by the Python process. The native byte split is the meaningful memory measure.
- **Not reproduced.** #67's typed-cap LP and frozen neural boundary are out of scope here. KP3 appears in the tests only.
- **Small edits outside `cpp/include/negamix/search`.**
  - `cpp/CMakeLists.txt` adds `test_search` and the `negamix_search` module target.
  - No #73 header changed, and the #73 parity suites pass unchanged.

## Interfaces prepared for S2 and S3 (not exercised as experiments)

- **S2 iterative deepening.** Horizon changes with explicit provenance: `Search.transfer(old, 'cold' | 'policy' | 'compatible' | 'all')`, which returns the carried rows. Exact resume uses `state()` / `set_state()`. The `active` and `compatible` masks are in `info()`.
- **S3 corrective re-search.**
  - **Unbalanced horizons.** Any horizon may be an explicit per-public-state cut list. `deepen_at(game, horizon, observation)` deepens one boundary state by one decision level and yields an unbalanced horizon that the solver, evaluators and transfers accept (tested).
  - **Re-search policy inputs.** `boundary_values(policy, seat)` exposes per boundary state the ranges, masses, typed values and nested gap. A re-search policy would use these to decide where to deepen.

## S2: hand-off, averaging, storage, resume and iterative deepening

Traces and tables are in `results/native-search/s2s3/`: `raw/`, `report.md`, `decomposition.json` and `storage.json`. Everything stays tabular with exact beliefs. PDCFR+ is unchanged: α 2.3, β 0, γ 5, alternating.

**S2 in brief.**
- **Deployment.** The primary deployment is now the exact complete-strategy average. It equals a brute-force average of the complete profiles bitwise, including zero-range types.
- **Hand-off.** Re-solving at the average prefix ranges (#67) loses 5–345 mBB against it in Leduc from 256 rounds on, and 6–41 milli-units in KP13. At 64 rounds the re-solve is occasionally better (d6: −4.1 mBB). This loss is not equilibrium selection: exact LP continuation equilibria at the same ranges lose the same.
- **Boundary values.** Nested-256 values err by ≤ 1.3 mBB in total against exact continuation values. With 32 inner iterations the error is 4–34 mBB, and fixed-profile values err by 20–200 mBB.
- **Storage.** The continuation average is an oracle: it stores every row below the horizon. Prefix plus oracle is 24–88% of full-depth strategic state, a constant factor of at most ~4× rather than a scaling change (corrected in S3; see the storage section).
- **Resume.** Resuming is bitwise identical to an uninterrupted run, including accumulators and work counts.
- **Deepening.** No horizon ladder or state transfer beats the uninterrupted problem at its final horizon.

### S2a. Exact complete-strategy averaging (primary deployment)

**Definition.** Seat i's update in outer round t uses a complete profile σ_i^t:
- the prefix current policy p_i^t, frozen at that half-round;
- below each boundary state, the continuation policy of the nested solve that this update used, at the ranges induced by p^t.

**Accumulation.**
- **Numerator.** For every row I of seat i and action a: A(I, a) ← f_t A(I, a) + σ_i^t(a | I) x_i^t(I).
  - f_t = ((t − 1)/t)^5 is the PDCFR+ average fade.
  - x_i^t(I) is the own realization reach of I under σ_i^t, multiplied along the global own-sequence chain.
- **Prefix rows.** This is exactly #73's `apply_seat` average.
- **Continuation rows.** `ContinuationSolver::accumulate` adds the same quantity. It forms the reach as the type's entry reach (the prefix part), then multiplies the continuation policy along the own sequence.
- **Deployment.** The deployed behaviour is σ̄(a | I) = A(I, a) / Σ_b A(I, b).

**Zero-reach convention.**
- **Zero weight.** An iteration where x_i^t(I) = 0 contributes exactly 0. This covers zero-range types and own reach zero inside the continuation.
- **Uniform where no weight.** A row whose total weight Σ_a A(I, a) is 0 deploys the uniform policy (`normalize_policy`, the #67/#73 convention for unobserved rows).
- **Why it is harmless.** In a single-clock problem, all rows share the weights W_t = Π_{s>t} f_s. So Σ_a A(I, a) = (Σ_t W_t) × x̄_i(I), where x̄_i is the own reach under the average realization plan. Hence σ̄ is exactly the behavioural strategy of the average realization plan. A zero-weight row has zero own reach under σ̄, so its behaviour cannot affect any payoff.
- **Exception.** The heuristic `all` and `average` transfers carry per-row clocks, which break this equal-weight property.

**Tests** (CTest `averaging_parity`):
- **Brute force.** σ̄ equals a brute-force average of the explicitly assembled complete profiles σ_i^t: global arrays, global own-reach chain and the same fade. The match is bitwise.
- **Cases covered.**
  - KP3 d1, KP13 d2, Leduc round and d3: uniform blueprints and random blueprints with exact zeros.
  - LD6 d4 with a random blueprint.
- **Zero-range coverage.** Between 7 and 462 zero-range type entries are exercised per case.

**Side-effect-free sampling.**
- **The problem.** Deployment solves used to overwrite the nested reuse cache, so sampling a deployment changed later work counts (never results).
- **The fix.** The evaluator now restores its last solves and cache after deployment.
- **Checks.** A test confirms that sampling deployments every round leaves state and search work unchanged.

**Deployed (primary) vs re-solve (control)** (mBB/hand; work = search histories; materialized; native strategic = prefix optimizer + evaluator strategic state):

| Leduc, 1024 rounds | Deployed | Re-solve | Pinned loss (deployed) | Work | Seconds | Native strategic | Continuation average (oracle) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full depth | 0.437 | 0.437 | 0.017 | 3.97e6 | 0.022 | 36.0 KiB | 0 |
| d1 nested 256 | 1.874 | 7.219 | 0.661 | 1.01e9 | 7.0 | 40.5 KiB | 6.7 KiB |
| d2 nested 256 | 5.680 | 11.44 | 0.061 | 1.98e9 | 14.4 | 40.4 KiB | 6.5 KiB |
| d3 nested 256 | 7.995 | 89.89 | 1.42 | 1.87e9 | 11.7 | 40.0 KiB | 6.0 KiB |
| d4 nested 256 | 23.71 | 369.0 | 1.38 | 1.54e9 | 11.4 | 39.1 KiB | 4.6 KiB |
| d5 nested 256 | 15.95 | 268.0 | 1.11 | 9.61e8 | 5.8 | 37.8 KiB | 2.7 KiB |
| d6 nested 256 | 5.912 | 70.68 | 0.340 | 3.82e8 | 3.0 | 36.7 KiB | 1.1 KiB |
| round nested 256 | 6.310 | 21.92 | 0.293 | 1.89e9 | 12.4 | 40.2 KiB | 6.3 KiB |
| round nested 32 | 10.65 | 22.88 | 1.07 | 2.44e8 | 2.1 | 40.2 KiB | 6.3 KiB |
| KP13 d1 / d2 nested 256 (milli-units) | 2.003 / 0.786 | 43.34 / 7.009 | 3.34 / 0.0034 | 6.6e8 / 4.9e8 | 3.7 / 2.9 | 4.8 / 4.6 KiB | 624 / 208 B |
| LD6 d2 / d4 / d6 nested 32, 32 rounds (milli-units) | 4.48 / 5.16 / 3.07 | 4.48 / 5.16 / 3.07 | – | 8.1e8 / 1.5e9 / 1.2e9 | 6.5 / 11.5 / 9.3 | 911 / 906 / 887 KiB | 151 / 146 / 123 KiB |

**Early rounds and LD6.**
- **Early rounds favour re-solve.** The deployed average can be worse than the re-solve early on (Leduc d1 at 32 rounds: 10.3 vs 8.6 mBB; d4 at 32: 176 vs 154; d6 at 32 and 64), because the average still carries the early iterations. From 256 rounds on it is better in every Leduc and KP13 configuration.
- **LD6 at 32 rounds.** Deployed and re-solve agree to 1e-17. Neither best response gains anything below the horizon there, so the deployed loss sits entirely in the prefix.

### S2a. Decomposition of the deployed loss (`decompose_deployed_loss.py`)

For each configuration, at 64, 256 and 1024 rounds (Leduc; KP13 for d1 and d2), the following are measured exactly.

1. **Hand-off (averaging) error.**
   - **Definition.** exploit(re-solve) − exploit(deployed).
   - **Selection witnesses.** Re-solves at the same deployed prefix ranges with three exact LP continuation equilibria (#67's `ContinuationLP`, secondary objectives −1/0/+1) and with a 4096-iteration native solve. All of them are equilibria with the same ranged value.
2. **Region split.**
   - **Identity.** The performance-difference identity BR_i − u_i = Σ_I x_i(I) [max_a Q^BR(I, a) − Σ_a σ(a | I) Q^BR(I, a)], summed over prefix rows and over each boundary state's continuation.
   - **Accuracy.** The parts sum to NashConv within ≤ 1.3e-15.
3. **Boundary-evaluation error.**
   - **Exact reference.** Per boundary state, the exact continuation value V* from the LP at the same ranges. V* is selection-invariant.
   - **Nested solver.** Against V*, the nested solver's best-response bounds U = Σ_t x_0 B_0 and L = −Σ_t x_1 B_1.
   - **Fixed profile.** Against V*, the fixed-profile value Σ_h c x_0 x_1 u(h) of the uniform blueprint.
   - **Units.** All are absolute (BB per hand), summed over boundary states. They are measured at the current ranges, which are the values the optimizer actually uses, and at the deployed ranges.

| Leduc, 1024 rounds | Deployed | Re-solve | Hand-off | Re-solve, exact LP equilibria (−1/0/+1) | Re-solve, native 4096 | Prefix share of deployed loss | Prefix share of re-solve loss | Σ\|nested − V*\| current | Σ\|profile − V*\| deployed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d1 nested 256 | 1.874 | 7.219 | 5.35 | 6.376 (all three) | 6.390 | 0.08 | 0.82 | 1.02 | 20.6 |
| d2 nested 256 | 5.680 | 11.44 | 5.76 | 11.25 | 11.25 | 0.61 | 0.96 | 0.52 | 170 |
| d3 nested 256 | 7.995 | 89.89 | 81.9 | 108.4 (one witness failed) | 89.76 | 0.30 | 1.00 | 0.20 | 143 |
| d4 nested 256 | 23.71 | 369.0 | 345 | 369.9 | 369.2 | 0.67 | 1.00 | 0.14 | 82.7 |
| d5 nested 256 | 15.95 | 268.0 | 252 | 270.5 | 270.5 | 0.64 | 1.00 | 2e-5 | 61.8 |
| d6 nested 256 | 5.912 | 70.68 | 64.8 | 70.68 | 70.68 | 0.91 | 1.00 | 0.006 | 20.8 |
| round nested 256 | 6.310 | 21.92 | 15.6 | 20.80 | 20.78 | 0.40 | 0.98 | 0.67 | 74.4 |
| d2 nested 32 | 23.05 | 31.89 | 8.85 | 10.32 | 10.32 | 0.06 | 0.30 | 27.1 | 162 |
| d4 nested 32 | 26.78 | 242.1 | 215 | 240.2 | 240.2 | 0.63 | 0.99 | 4.99 | 75.7 |
| round nested 32 | 10.65 | 22.88 | 12.2 | 23.50 | 24.94 | 0.14 | 0.67 | 11.6 | 77.3 |
| d4 fixed profile | 867.8 | 867.8 | 0 | 662–850 | 716.0 | 0.61 | 0.61 | – | 155 |
| round fixed profile | 924.7 | 924.7 | 0 | 427–486 | 404.3 | 0.20 | 0.20 | – | 143 |
| KP13 d1 / d2 nested 256 (milli-units) | 2.003 / 0.786 | 43.34 / 7.009 | 41.3 / 6.22 | 43.34 / 7.009 | 43.34 / 7.009 | 0.22 / 0.56 | 1.00 / 1.00 | 1e-7 / 2e-12 | 219 / 77 |

All rounds (64, 256, 1024) are in `s2s3/report.md`.

**Findings.**
- **Hand-off error is not selection.**
  - **Witnesses agree.** At the deployed prefix ranges, exact continuation equilibria with different secondary objectives give the same re-solved exploitability within 0.1 mBB in every nested-256 configuration, and so does a 4096-iteration native solve.
  - **Exceptions.** The d3 witness is one where a face LP failed. At the round cut with 32 iterations, native and LP differ by 1.4 mBB, which is solver error.
  - **What causes the loss.** The equilibrium face at the averaged ranges is effectively unique. The loss comes from re-solving at averaged ranges itself: an equilibrium of the continuation at the average ranges is not the continuation that the prefix average was optimized against.
  - **Where it shows up.** Under re-solve the exploiter's gain sits almost entirely in prefix rows (82–100%). The deployed average's loss is split between prefix and continuation (8–91% prefix, growing with depth).
- **Boundary-evaluation error is small with an adequate inner budget, and it matters.**
  - **Nested 256.** The total value error at the ranges actually used is ≤ 1.3 mBB.
  - **Nested 32.** The error is 4–34 mBB, and the deployed loss is correspondingly larger: d2 23.0 vs 5.7 mBB, round 10.7 vs 6.3.
  - **Fixed profile.** Its values err by 20–200 mBB.
  - **KP13.** The values are essentially exact (≤ 1e-7), yet the hand-off still costs 6–41 milli-units.
- **Equilibrium selection.**
  - **At deployment.** For nested runs it is negligible at the deployed ranges.
  - **Fixed-profile-trained prefixes.** Their ranges contain zero and near-zero types. There, exact continuation equilibria at the same ranges differ by up to 190 mBB in exploitability (d4: 662–850), which is selection at zero range.
  - **During optimization.** The zero-range selection of the values the prefix trains against (S1: 4.5 vs 3.5 vs 1.5 BB at the widest Leduc path) acts on the optimization trajectory. Its effect there is not separable from boundary-evaluation error, because the two compound through every update. It is not decomposed exactly here.
  - **Measurement limit.** The selection measurements are at fixed ranges, and two or three witnesses only bound the face from inside.

### S2a. Continuation storage (`storage.json`, bytes)

> **Correction (S3).** The first S2 version of this table counted the stored blueprint array (rows × width) inside "prefix strategic" and "full-depth strategic". A nested boundary never needs it: its deployment overwrites every row below the horizon. A uniform blueprint is implicit. The blueprint is now reported separately (`memory()['blueprint']`), and the conclusion below is corrected. Earlier versions stated that depth limits buy no strategic-memory reduction.

| Game, horizon | Prefix rows / rows | Prefix strategic (4 arrays + clocks) | Continuation average (ORACLE) | Prefix + oracle / full depth | Nested solver tables (transient in principle) | Full-depth strategic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leduc d1 / d2 / d4 / d6 | 3 / 9 / 90 / 243 of 288 | 312 B / 936 B / 9.1 KiB / 24.7 KiB | 6.7 / 6.5 / 4.6 / 1.1 KiB | 24% / 25% / 47% / 88% | 26.7 / 26.2 / 18.6 / 4.2 KiB | 29.3 KiB |
| KP13 d1 / d2 | 13 / 39 of 52 | 936 B / 2.7 KiB | 624 / 208 B | 42% / 81% | 2.4 KiB / 832 B | 3.7 KiB |
| LD6 d2 / d4 / d6 / d8 | 12 / 132 / 612 / 1512 of 3240 | 2.3 / 25.8 / 120 / 295 KiB | 151 / 146 / 123 / 81 KiB | 24% / 27% / 38% / 59% | 605 / 583 / 493 / 324 KiB | 633 KiB |

**Storage findings.**
- **The average is an oracle.** The materialized continuation average stores one policy-sized entry for every information set below the horizon. It is a full-continuation object, not a bounded-memory construction.
- **Scaling.** It scales with the number of rows below the horizon, which is nearly the whole game for shallow cuts (LD6 d2: 3228 of 3240 rows).
- **What depth limits do save.** The persistent strategic state (prefix optimizer plus oracle average) is 24–88% of full depth: one average array instead of four optimizer arrays plus a clock for every continuation row.
- **What they do not save.** This is a constant factor of at most about 4×, not a change in scaling. The oracle term still grows with the game.
- **Solver tables.** The nested solver's four-array tables come on top. Our implementation keeps one per boundary state, which brings the evaluator above full depth. They are only needed during a solve, so a single shared transient table sized to the largest continuation would remove them from the persistent state.
- **Consequence.** With exact deployment, depth limits reduce strategic memory by a bounded constant factor at most. The only deployment that does not store the continuation, the re-solve, is the one that fails above. A bounded-memory deployment with a correctness guarantee remains open.

### S2b. Resume and iterative deepening

**Checkpoint.** A checkpoint consists of `state()` and `set_state(..., evaluator=, work=)`:
- **Strategic state.** The four strategic arrays, per-row clocks and the round count.
- **Evaluator state.** For every boundary state: the continuation-average accumulator, the last solve (policy, typed values, best responses, masses, rescaled ranges, gap, iterations) and the reuse cache.
- **Work counters.** Both the search and the deployment counters.

**Resume parity (exact reuse of an unchanged problem), all bitwise:**
- **CTest.** Nested procedural, nested materialized and fixed-profile solvers on KP3 d1, KP13 d2, Leduc round, Leduc d3 and LD6 d6. Strategic state, both stitched deployments and every work counter match.
- **Python.** Leduc d3, KP13 d2 and LD6 d6 in both topologies, including the evaluator state.
- **Traces.** `leduc-nested256-d4-resumed` checkpoints at round 100 into a fresh object. Its 12 samples are identical to the uninterrupted run in deployed, re-solved and current exploitability, work, diagnostics and storage.

**Changed horizons (heuristic transfer, provenance rule as in S1).**
- **cold.** No state is carried.
- **policy / compatible.** As in #67.
- **all.** Every previously active row's arrays and clock are carried.
- **average (new, heuristic).** Every newly active row starts from the previous deployed complete-strategy average:
  - previous prefix average numerators and clocks;
  - for rows that were below the previous horizon, the continuation accumulator, with the previous round count as clock;
  - current policy from the previous current or the deployed continuation;
  - regret and innovation reset.
- **Provenance check.** Only `compatible` carries optimizer state that the provenance rule allows (none in Leduc, 13 rows in KP13). Every carried row is listed in the traces.

| Ladder (rounds per stage) | cold | policy | compatible | all | average | Uninterrupted control, same total rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leduc nested d2 → d4 → d6 (128) | 31.0 | 52.9 | 52.9 | 53.5 | 46.5 | d6 nested: 11.6; full depth: 1.21 |
| Leduc nested d2 → round → full (128) | 6.79 | 5.41 | 5.41 | 12.7 | 15.1 | full depth: 1.21 |
| KP13 nested d1 → d2 → full (32; milli-units) | 0.056 | 0.070 | 0.407 | 0.804 | 4.69 | full depth: 8.3e-5 |

Final deployed (complete-strategy average) exploitability. The carried rows are 0/0 (Leduc compatible), 9/90 and 90/243 (Leduc all/average) and 0/13 (KP13 compatible). Per-stage values are in `s2s3/report.md`.

**Deepening findings.**
- **Against the uninterrupted control.**
  - **Leduc d2 → d4 → d6.** Every ladder ending at d6 is 2.7–4.6× worse than running d6 for all 384 rounds (11.6 mBB).
  - **Ending at full depth.** Every ladder ending at full depth is 4.5–12.5× worse than full depth for 384 rounds (1.21 mBB).
- **Heuristic transfers.**
  - **all / average.** These are worse than a cold restart in all three ladders.
  - **average in particular.** It is the worst variant in two of three ladders. Carrying the deployed average imports the earlier horizons' continuation, which was optimized for a different problem, with large weight.
- **Policy warm start.** It helps only in the ladder that ends at full depth (5.41 vs 6.79 mBB).
- **Conclusion.** Exact reuse of an unchanged problem is exact and cheap. No transfer across a changed horizon helps consistently, and none beats the uninterrupted problem at the final horizon.

## Reproduce

```bash
cd cpp && cmake --preset gcc-release && cmake --build --preset gcc-release -j3 && ctest --preset gcc-release && cd ..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
(cd training && python -m unittest test_native_search test_cpp_backend test_recursive_depth)
out=results/native-search                  # or an empty directory; runs are skipped if their trace exists
bash training/run_native_search.sh "$out" all   # stage B, stage C matrix, deepening, stage D, timing, zero range (~30 min)
python training/report_native_search.py "$out"   # report.md, summary.json, leduc-convergence.png
bash training/run_native_search.sh "$out" s2      # S2: runs, storage.json, decomposition.json under $out/s2s3 (~15 min)
python training/report_native_search_s2.py "$out/s2s3"
```

**Single runs.** For example: `python training/run_native_search.py --game leduc --horizon d4 --boundary nested --nested-iterations 256 --rounds 1024 --output /tmp/x.jsonl`. Deepening ladders use `--horizon d2,d4,full --reuse compatible --rounds 128`.

**References.** The reference policies, `results/native-search/reference/*.npz`, are regenerated automatically when missing.

[Results](../results/native-search/) · [Report tables](../results/native-search/report.md)
