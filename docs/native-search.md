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
- **Saving type.** Every difference in this list is constant-factor; none is asymptotic. The full scaling analysis is under "Conclusions on deployment and memory".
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

**Deployed (primary) vs re-solve (control)** (mBB/hand; work = search histories; materialized). Native strategic = prefix optimizer state + evaluator strategic state (solver tables + oracle average), blueprint excluded (corrected in S3). Savings against full depth are constant-factor, not asymptotic. Seconds are from the S3 re-run of the S2 track on an otherwise idle host:

| Leduc, 1024 rounds | Deployed | Re-solve | Pinned loss (deployed) | Work | Seconds | Native strategic | Continuation average (oracle) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full depth | 0.437 | 0.437 | 0.017 | 3.97e6 | 0.023 | 29.2 KiB | 0 |
| d1 nested 256 | 1.874 | 7.219 | 0.661 | 1.01e9 | 6.8 | 33.7 KiB | 6.7 KiB |
| d2 nested 256 | 5.680 | 11.44 | 0.061 | 1.98e9 | 11.9 | 33.6 KiB | 6.5 KiB |
| d3 nested 256 | 7.995 | 89.89 | 1.42 | 1.87e9 | 10.4 | 33.2 KiB | 6.0 KiB |
| d4 nested 256 | 23.71 | 369.0 | 1.38 | 1.54e9 | 8.3 | 32.3 KiB | 4.6 KiB |
| d5 nested 256 | 15.95 | 268.0 | 1.11 | 9.61e8 | 5.6 | 31.1 KiB | 2.7 KiB |
| d6 nested 256 | 5.912 | 70.68 | 0.340 | 3.82e8 | 2.2 | 30.0 KiB | 1.1 KiB |
| round nested 256 | 6.310 | 21.92 | 0.293 | 1.89e9 | 11.0 | 33.5 KiB | 6.3 KiB |
| round nested 32 | 10.65 | 22.88 | 1.07 | 2.44e8 | 1.4 | 33.5 KiB | 6.3 KiB |
| KP13 d1 / d2 nested 256 (milli-units) | 2.003 / 0.786 | 43.34 / 7.009 | 3.34 / 0.0034 | 6.6e8 / 4.9e8 | 2.4 / 2.1 | 4.0 / 3.8 KiB | 624 / 208 B |
| LD6 d2 / d4 / d6 nested 32, 32 rounds (milli-units) | 4.48 / 5.16 / 3.07 | 4.48 / 5.16 / 3.07 | – | 8.1e8 / 1.5e9 / 1.2e9 | 5.8 / 8.7 / 7.7 | 759 / 754 / 736 KiB | 151 / 146 / 123 KiB |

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

## S3: oracle-guided unbalanced trees and corrective re-search

Traces and tables are in `results/native-search/s2s3/`: `s3/` (selective deepening and horizon-change correction), `s3c/raw/` (provisional evaluation before commit), `s3-report.md`, `interaction.json` and `fixtures/`. Everything is tabular with exact beliefs. PDCFR+ is unchanged (α 2.3, β 0, γ 5, alternating). There is no best-response feedback in the optimizer. D1 is not used.

**S3 in brief.**
- **D2 port.** It reproduces #84's D2 vectors bitwise on the Leduc and LD6 Q1 fixtures.
- **S3a: no robust value for D2-guided allocation.** Across Leduc and LD6, with fixed-profile and nested-equilibrium boundaries, D2-guided deepening does not beat reach-guided, random or uniform (balanced) deepening consistently at matched memory or work. No depth-limited arm approaches uninterrupted full depth at a fraction of its work. The main reason is measurable: D2's largest values sit mostly in the already-searched prefix (retrospective errors from optimizing against wrong boundary values), not at a boundary that deepening could fix.
- **S3b skipped.** Its gate is not met, so no cheaper approximations to D2 were built.
- **S3c (A), provisional evaluation before commit.** This is exact for the committed trajectory and saves work: with τ = 1e-2, 19–46% fewer search histories at equal or better deployed exploitability.
- **S3c (B), horizon change after committed approximate feedback.** All heuristic accumulator carries (`all`, `discount`, `average`) are clearly worse than restarting or warm-starting only the policy.

### D2: the strategic refinement oracle (`d2_oracle.py`)

**Definition.** D2(o) = BR_d(σ_r) − min over σ_r' equal to σ_r off o of BR_d(σ_r').
- The defender r is the seat acting at public state o.
- The defender's rows at o are free; its continuation below o is held fixed behaviourally.
- The exploiter re-optimizes everywhere.
- It is one sequence-form LP per public state, and D2/2 is the exploitability reduction available at o.

**Provenance.** Ported from `training/machiavellian_audit.py` on branch `claude/machiavellian-audit` at 5ec65fe (rhalbersma/negamix#84). That branch is unmodified.
- **Unchanged.** The LP code.
- **New input.** The terminal arrays come from a new native `terminals` export (depth-first order, the same as #84's history arrays).
- **Additions.** Failed LPs are recorded as NaN with their message, never substituted. LP solves, best responses and wall time are counted. A pairwise variant is added.

**Tests** (`test_selective_search.py`, 8 tests):
- **Fixture parity.** D2 vectors equal #84's `negative-controls` values bitwise, on the Leduc Q1 reference (all 96 states; fixture under `s2s3/fixtures/`) and on the LD6 Q1 reference (first 12 states in the test; all 95 states were checked once by hand).
- **Repair consistency.** Applying the LP's repaired rows attains the LP value in exact native best responses (≤ 1e-8), leaves the defender's own best response unchanged, and satisfies 0 ≤ D2/2 ≤ exploitability.
- **Brute force.** On KP3, a 21-point-per-row grid over each public state's rows never beats the LP, and approaches it within 0.02.
- **Pairwise.** A joint same-seat D2 is at least each single D2.

**Cost.**
- About 0.75 s per Leduc snapshot (96 LPs) and about 5–7 s per LD6 snapshot (95 LPs). No LP failed in any S3 run.
- In the fixed-profile arms the detector costs 68 s (Leduc) and 62 s (LD6), against 0.4–0.7 s of search.

### Monitoring and forced-entry diagnostics

**Every stage records:**
- exact exploitability of the deployed profile (primary) and the current profile;
- #67's pinned-root certificate (Leduc and KP13);
- the best exactly evaluated deployed incumbent;
- search work and detector work, separately;
- memory;
- deterrence at Leduc obs 50/53 and LD6 obs 2.

**Deterrence diagnostics.** Substitution gain, margins with best-response continuation, counterfactual reach, and forced entry. Forced entry (`search_diagnostics.Diagnostics.forced`) has two modes:
- **Deviator-forced.** The deviator's rows on the public path to the state are forced, so every deviator type enters. The responder keeps its strategy.
  - **What it reports.** The deviator's per-type conditional values of the deviation and of its best alternative, with current and best-response continuations, plus the responder's per-type conditional action values at the state. These are defined even when the branch is unreached.
  - **Relation to the plain margin.** Where the branch has counterfactual mass, the deviator-forced margin equals the plain best-response-continuation margin (tested). A branch that is merely unreached cannot pass as deterred.
- **Path-forced.** Both seats are forced along the path (prior posterior). This is a robustness diagnostic, not deterrence: it is +0.196 BB at obs 50 even for the 2.6e-8 reference equilibrium.

### S3a. Allocation arms

**Protocol.**
- **Start.** Each arm starts from a balanced cut (Leduc d2, LD6 d2).
- **Stages.** A stage runs `--rounds` PDCFR+ rounds cold on the current horizon and deploys and evaluates exactly. A rule then picks one boundary state, and `deepen_at` deepens it by one public decision level, giving an unbalanced horizon.
- **Rules.**
  - **d2.** The largest D2 over the boundary's continuation region (the state and everything below it).
  - **reach.** The boundary's public reach under the deployed profile.
  - **random.** Seeds 0, 1 and 2.
  - **uniform.** All boundaries at once: balanced levels.
- **Why cold.** Every stage is cold, so its quality is the quality of the horizon the rule chose. Transfers are studied in S3c.
- **Baselines.** Uninterrupted full depth at the same rounds, and the best balanced cut.
- **Memory.** Persistent strategic state = prefix optimizer state (4 arrays + clocks) + continuation-average oracle. A fixed-profile boundary with a uniform blueprint stores only the prefix, because the blueprint is implicit.

**Leduc, fixed-profile (uniform) boundary, 256 rounds per stage.** Best deployed exploitability (mBB) within a persistent-memory fraction of full depth; only the prefix is stored:

| Arm | ≤ 10% | ≤ 25% | ≤ 50% | ≤ 75% | 100% (full prefix) | Stages | Cumulative search histories | Detector |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D2 | 944 | **623** | **453** | 453 | 2.70 | 93 | 5.3e7 | 8,928 LPs, 67.7 s |
| reach | 1171 | 975 | 529 | 438 | 2.70 | 93 | 5.2e7 | – |
| random (mean of 3) | 1050 | 946 | 651 | 474 (best seed 349) | 2.70 | 93 | 5.1e7 | – |
| uniform (balanced levels) | 1171 | 1140 | 867 | 694 | 2.70 | 6 | 4.0e6 | – |

The full-depth baseline at 256 rounds is 2.70 mBB. The best balanced fixed-profile cut is 678 mBB (d5, S1).

**Leduc fixed-profile findings.**
- **Absolute quality.** With a uniform continuation, every arm stays above ~350 mBB until the whole game is in the prefix. Any reachable uniform continuation is exploitable.
- **D2 against the others.** D2 is best at ≤ 25% and ≤ 50% memory (623 and 453 mBB, against 788–975 and 529–724), but only by being less terrible. It is not best at ≤ 10% (random seed 1: 899 vs 944) or at ≤ 75% (random seed 2: 349 vs 453).
- **Cost.** D2 needs 93 single-state stages and 68 s of LPs to reach the full prefix that uniform deepening reaches in 6 stages with 13× less search work.

**Leduc, nested equilibrium boundary (256 inner iterations), 256 rounds per stage** (deployed = exact complete-strategy average):

| Arm | Start (d2) | Best deployed (stage, persistent / full) | Final deployed (stage 10) | Cumulative search histories | Detector |
| --- | ---: | ---: | ---: | ---: | --- |
| D2 | 8.92 | **7.28** (s9, 0.33) | 17.6 | 5.2e9 | 1,056 LPs, 7.4 s |
| reach | 8.92 | 8.92 (s0) | 23.7 | 5.2e9 | – |
| random (3 seeds) | 8.92 | 8.92 (s0) | 15.9–18.9 | 5.2e9 | – |
| uniform | 8.92 | 2.70 (s6, full depth) | 2.70 | 1.7e9 | – |

The baselines are full depth at 256 rounds (2.70 mBB, 1.0e6 histories) and the best balanced nested cut (d1: 2.93 mBB at 256 rounds).

**Leduc nested findings.**
- **Single-state deepening makes things worse.** Deepening one boundary at a time worsens the deployed profile in every arm: finals of 16–24 mBB against 8.9 at the start. This is the depth non-monotonicity seen in S2.
- **D2 against the others.** D2 is the only rule that ever improves on the start (7.28 at stage 9), and it then degrades to 17.6.

**LD6, fixed-profile (uniform) boundary, 64 rounds per stage** (milli-units; persistent fraction in brackets):

| Arm | Best deployed (stage, persistent / full) | Final | obs 2 at the final stage | Detector |
| --- | ---: | ---: | --- | --- |
| D2 | 71.2 (s11, 0.03) | 77.4 | margin +0.128, substitution gain 21.3: not deterred | 1,235 LPs, 62 s |
| reach | 71.3 (s6, 0.01) | 82.2 | +0.170, 27.8: not deterred | – |
| random (seed 0) | 165 (s11, 0.04) | 165 | +0.220, 34.1: not deterred | – |
| uniform | **48.8 (d4, 0.04); 0.145 (d6, 0.19); 0.094 (s5, 0.30)** | 0.145 | −0.024: deterred | – |

The full-depth baseline at 64 rounds is 0.145 milli-units.

**LD6 nested (32 inner iterations, 32 rounds per stage).** D2: best = start (4.48), final 5.64. reach: best 4.39, final 4.39. Detector 570 LPs, 30 s.

**Why D2 guidance fails here.** D2 is a retrospective oracle: it measures what re-choosing one state's rows would gain. With a cheap or shallow boundary, the largest gains are in the prefix, which was optimized against wrong boundary values. Examples:
- **Leduc, fixed profile.** The root raise `r` at 512 mBB of D2.
- **LD6, fixed profile.** Prefix D2 exceeds the continuation maximum at 10 of 13 stages (up to 248 milli-units, against continuation values ≤ 49).
- **Leduc, nested.** Prefix and continuation maxima are comparable (0.2–5.6 mBB).

Deepening one boundary changes the values the whole prefix trains against. The next stage then has new prefix errors elsewhere. Single-state D2 is the right oracle for where a re-choice of rows pays (retrospective repair, as in #84's double oracle). It is not a predictor of where extra depth pays (prospective benefit).

**Memory (constant-factor, not asymptotic).**
- **Fixed-profile arms.** These store only the prefix, a genuine reduction: 3% of full depth in LD6 at 71 milli-units. The quality at such fractions is far from full depth.
- **Nested arms.** These store prefix plus oracle at 24–33% of full depth, a constant factor.
- **Unbalanced horizons.** They do not change the conclusion. Deepening moves rows from the oracle (one array) into the prefix (four arrays plus a clock), so persistent memory rises with every deepening. The oracle still scales with every row below the horizon.

### S3b. Practical detection: skipped

The gate requires S3a to show value for oracle-guided allocation, and it does not. No cheaper approximation to D2 was built.

**Exact pairwise interaction diagnostic** (`interaction_d2.py`). D2 on the top 8 Leduc states, then all same-seat pairs re-chosen jointly:

| Profile | Exploitability | Same-seat pairs | Joint > sum | Max interaction | Min interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| full depth, 64 rounds | 14.9 | 21 | 2 | +0.47 | −3.86 |
| fixed-profile d2, 256 rounds | 1171 | 13 | 0 | −4.32 | −97.0 |
| nested round, 256 rounds (deployed) | 13.0 | 21 | 0 | −2e-5 | −0.77 |
| nested d4, 1024 rounds (deployed) | 23.7 | 12 | 0 | −4e-6 | −5.83 |

**Interaction findings.**
- **Mostly substitutable.** Pairs among the top states are almost always substitutable: joint < sum.
- **Rare super-additive pairs.** Only two pairs, at the full-depth 64-round profile, are super-additive, and only by up to 0.47 mBB against single D2 values of 3.4–5.9 mBB.
- **Pair restriction.** Pairs with different acting seats have two defenders and are outside this single-defender LP. Hierarchical region detection was not built.

### S3c (A). Provisional evaluation before commit (exact for the committed trajectory)

**Mechanism.** In each seat update (`SearchConfig::provisional_tolerance`):
1. Each boundary state is first evaluated provisionally: the previous continuation solution is re-evaluated at the new ranges by one typed best-response pass, which yields its exact conditional saddle gap.
2. If that gap is ≤ τ, the provisional values are used. If it exceeds τ, or the public state has zero joint mass, a corrective fresh nested solve replaces them, and the provisional pass is counted as wasted.
3. Only then does the update commit its regret, innovation and average with the values actually used.

**Why it is exact.** The committed trajectory is exact given the final evaluation used. The complete-strategy average accumulates the continuation that was actually used.
- **Never-accept check.** With a tolerance nothing can meet (τ = 1e-300), every provisional pass is rejected and the trajectory equals the always-solve trajectory bitwise (CTest). Checkpoints resume bitwise with provisional evaluation on.
- **Deployment.** Deployments always solve.
- **Second variant.** An iteration-reduced first evaluation (16 nested iterations, continued to 256 while the gap exceeds 1e-3; `--nested-tolerance`) is the same idea with no wasted work.

| Leduc, 1024 rounds | Deployed | Pinned loss | Nested solves | Provisional accepted / evaluated | Wasted provisional histories | Total search histories | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| round, always solve (256) | 6.31 | 0.29 | 30,714 | – | – | 1.89e9 | 11.9 |
| round, provisional τ 1e-2 | 6.13 | 0.30 | 22,207 | 8,507 / 30,699 | 5.3e6 | 1.38e9 | 8.8 |
| round, provisional τ 1e-3 | 6.77 | 0.16 | 27,617 | 3,097 / 30,699 | 6.6e6 | 1.71e9 | 10.0 |
| round, 16 → 256 iterations while gap > 1e-3 | 6.39 | 0.25 | 30,714 | – | 0 | 1.25e9 | 7.7 |
| d2, always solve | 5.68 | 0.061 | 16,380 | – | – | 1.98e9 | 13.0 |
| d2, provisional τ 1e-2 | 5.36 | 0.093 | 9,847 | 6,533 / 16,372 | 4.1e6 | 1.07e9 | 6.8 |
| d2, 16 → 256 while gap > 1e-3 | 5.76 | 0.064 | 16,380 | – | 0 | 1.65e9 | 10.9 |
| d4, always solve | 23.7 | 1.38 | 55,064 | – | – | 1.54e9 | 9.2 |
| d4, provisional τ 1e-2 | 19.8 | 1.32 | 27,816 | 27,251 / 55,040 | 3.2e6 | 8.4e8 | 5.4 |
| d4, 16 → 256 while gap > 1e-3 | 23.2 | 1.41 | 55,058 | – | 0 | 6.7e8 | 4.4 |
| LD6 d4 nested 32, 32 rounds: always / τ 1e-3 | 5.155 / 5.155 | – | 553 / 205 | – / 347 of 542 | – / 3.4e7 | 1.47e9 / 1.19e9 | 10.6 / 7.8 |

**S3c (A) findings.**
- **Savings at τ = 1e-2.** Provisional evaluation with an exact gap criterion cuts search histories by 19–46% and time by 26–48% at equal or better deployed exploitability (Leduc round, d2 and d4; LD6 d4).
- **Iteration-continuation variant.** It cuts histories by 17–56%. Its deployed exploitability is within +0.08 mBB at round and d2, and better at d4.
- **Wasted work.** Rejected provisional passes cost 0.4% of the nested work in Leduc and 3% in LD6.
- **Tighter tolerances.** τ = 1e-3 and 1e-4 accept fewer re-evaluations and save less (6–28% of histories). They are slightly worse at round and d2 (6.77 vs 6.31; 6.0 vs 5.68 mBB) and better at d4 (rows in `s3-report.md`).
- **Limit.** It does not change the depth-limited picture: full depth remains far ahead (0.44 mBB in 0.02 s).

### S3c (B). Horizon change after committed approximate feedback (labelled heuristic)

**Setup.** D2 flags a continuation state; its boundary is re-searched one level deeper (`deepen_at`). The prefix accumulators that cross the changed horizon contain contributions computed against the previous, approximate boundary values. They are handled as follows:

| Transfer | Approximate contributions | Leduc fixed-profile, 64 rounds/stage: final (full prefix) | Leduc nested, 128 rounds/stage: final | Exact incumbent |
| --- | --- | ---: | ---: | --- |
| cold | reset (nothing carried) | **14.86** (= full depth at 64 rounds) | 21.3 | profile: improves stepwise, reaching 14.9 at the full prefix; nested: 10.06 (stage 0, never improved) |
| policy | reset (only the current policy is carried, #67 initialization) | 15.69 | 21.1 | nested 10.06 |
| all (heuristic) | kept: regret, average, innovation, clock | 211.5 | 19.1 | nested 10.06 |
| discount 0.5 (heuristic) | kept, multiplied by 0.5 | 63.2 | 29.2 | nested 10.06 |
| average (heuristic) | the deployed average is kept as average numerators; regret reset | 231.2 | 66.2 | nested 10.06 |

**S3c (B) findings.**
- **Carrying approximate accumulators across a corrected horizon is harmful.** With fixed-profile boundaries, every heuristic carry ends 4–16× worse than reset at the same final (full) prefix.
- **Nested boundaries.** No transfer ever produces a deployed profile better than the stage-0 incumbent (10.06 mBB). The certified-incumbent rule keeps that profile throughout, and the incumbent trajectories are in `s3-report.md`.
- **Exact versus heuristic.** Exact reuse remains confined to unchanged problems (S2b).

### Incumbent

**Rule.** Every S3 run keeps the best exactly evaluated deployed profile under its work budget. Its exact global exploitability is reported next to #67's pinned-root certificate incumbent (strict replacement rule) where available.

**Behaviour in these runs.**
- **Fixed-profile arms.** The incumbent improves stepwise as the prefix grows. The trajectories are in `s3-report.md`.
- **Nested selective arms.** It is mostly the starting horizon.

## Conclusions on deployment and memory (S1–S3)

- **Re-solving at average ranges is not a generally reliable deployment method.** S2 established this: #67's re-solve at the average prefix ranges loses up to 345 mBB (Leduc d4) and 41 milli-units (KP13) against the exact complete-strategy average. Exact continuation equilibria at the same ranges lose the same, so a better solver or a different equilibrium selection cannot repair it.
- **Exact deployment needs the continuation average.** It is a materialized oracle whose size scales with the number of full-game rows below the horizon:

| Game, horizon | Full-game rows | Oracle / full-game policy table | Oracle bytes per full-game row |
| --- | ---: | ---: | ---: |
| KP3 d1 / d2 | 12 | 0.75 / 0.25 | 12.0 / 4.0 |
| KP13 d1 / d2 | 52 | 0.75 / 0.25 | 12.0 / 4.0 |
| Leduc d1 / d2 / d4 / d6 | 288 | 0.99 / 0.97 / 0.69 / 0.16 | 23.8 / 23.2 / 16.5 / 3.8 |
| LD6 d2 / d4 / d6 / d8 | 3,240 | 1.00 / 0.96 / 0.81 / 0.53 | 47.8 / 46.0 / 38.9 / 25.6 |

- **Scaling.** At a fixed depth, the oracle fraction stays constant as the game grows (KP3 → KP13: 0.75 at d1) or approaches 1 (d2: KP 0.25, Leduc 0.97, LD6 1.00). The oracle is Θ(full-game rows): there is no asymptotic saving.
- **Constant factor.** Its only saving over full depth is a constant factor (one average array instead of four optimizer arrays plus a clock). Reusing one transient nested-solver table across boundaries removes the solver tables, also a constant factor, and leaves the oracle term.
- **Selective (unbalanced) horizons.** They do not change this. The only genuinely smaller persistent state in these experiments is a fixed-profile (uniform, implicit) boundary storing only the prefix, and its quality at small fractions is poor (Leduc ≥ 350 mBB below 100%; LD6 ≥ 49 milli-units at ≤ 5%).

## Future directions (recorded, not implemented)

- **Historical continuation replay.** This is a possible exact time–memory trade-off. The idea is to recompute the continuations used by past updates from stored compact state (e.g. per-round range summaries, or seeds of deterministic nested solves), instead of storing the continuation average. Deterministic, independent nested solves (S1–S2) make every used continuation reproducible from the ranges at which it was solved. The cost moves from memory (the oracle) to recomputation at deployment.
- **Learned continuation averaging.** This is a future approximate deployment mechanism: a function approximator trained on the continuations actually used, standing in for the materialized average. It is approximate by construction, and would need the exact average (where affordable) as its reference.

## S4: adaptive provisional evaluation and corrective re-search

S4 is on branch `claude/native-search-s4`; S1–S3 are frozen on `claude/native-search-s3` at 0de3f64.
- **Location.** Traces and tables are in `results/native-search/s4/`: `raw/`, `report.md` and `typed-errors.json`.
- **Fixed choices.** Everything stays tabular with exact beliefs. Chance and reveals are enumerated explicitly, with no rollouts. PDCFR+ is unchanged (α 2.3, β 0, γ 5, alternating). The exact complete-strategy average remains the deployment oracle.
- **D2.** It is not used to allocate horizons; it remains an offline oracle only.

**S4 in brief.**
- **Initial budget.** A fixed small initial nested budget (16 iterations) with reuse of the previous continuation and the exact corrective ranged-gap test (τ = 1e-2) before every commit is the best rule found. In Leduc it needs 14–21% of always-solve search work, with equal or better final deployed exploitability:

| Cut | fixed-16 rule | always-solve |
| --- | ---: | ---: |
| Leduc round | 6.01 mBB | 6.31 mBB |
| Leduc d2 | 4.91 mBB | 5.68 mBB |
| Leduc d4 | 20.3 mBB | 23.7 mBB |

  - **LD6 d4.** The same rule (4 initial iterations) needs 7% of the work: 4.68 against 5.16 milli-units.
- **Signal-guided budgets.** Previous gap, range change, surprise, suspense and fragility do not beat the fixed rule consistently.
- **Typed errors.** The exact ranged-gap criterion does miss typed errors:
  - **Controls.** Reused continuations are accepted at ranged gaps of 1e-6 to 1.5e-8 with typed errors of 1–3 BB.
  - **Trajectories.** Even always-solve commits positive-range typed errors up to 0.3 BB (round) and 1.7 BB (d4).
  - **A typed criterion.** An exact floored-range criterion detects the controls but costs 3–15× the work of the fixed rule in trajectories, without a consistent gain in deployed exploitability.
- **Memory.** Persistent memory is unchanged by S4: a constant-factor, not asymptotic, saving.

### S4a. Adaptive continuation budgets (`SearchConfig::budget_rule`)

**Per update and boundary state.** Each seat update proceeds as follows for every boundary state:
1. **Choice.** A native rule chooses (a) whether to try reusing the previous continuation and (b) the initial budget n0 of a fresh nested solve.
2. **Reuse.** Reuse re-evaluates the previous continuation at the new ranges with one typed best-response pass, as in S3c(A). It is accepted only if it passes the acceptance test.
3. **Fresh solve.** A fresh solve runs from uniform for n0 iterations. While the acceptance test fails, it continues in chunks of 16 (LD6: 4), up to 256 (LD6: 32). Continuing is identical to solving with more iterations from the start.
4. **Commit.** The seat update then commits with the evaluation actually used.

**Never-accept limit.** Signals choose budgets only; they never change the objective or bypass the test. With a tolerance no evaluation meets, every rule, schedule, error budget and the typed criterion reproduces the always-solve trajectory bitwise:
- 24 variants in CTest and 9 in Python, including the deployed average;
- checkpoints (now including the per-state evaluation records) resume bitwise.

**Signals**, all computed from current or previously computed quantities only:

| Rule | Signal | Calm (try reuse, n0 = 16) when | Otherwise |
| --- | --- | --- | --- |
| fixed | – | always (`fresh16`: never reuse) | – |
| previous | gap of the last evaluation | ≤ τ/2 | n0 = iterations the last solve needed |
| range | total variation of both normalized ranges since the last fresh solve | ≤ 0.1 (≈ median) | n0 = 64 |
| surprise | change of the conditional value between the last two evaluations | ≤ 0.08 | n0 = 64 |
| suspense | spread of the typed conditional values (types with mass) | ≤ 4.5 BB | n0 = 64 |
| fragility | counterfactual-mass share of types with range ≤ 1e-3 × max (at the current ranges) | ≤ 0.1 | n0 = 64 |

**Results.** Final deployed exploitability at 1024 rounds (Leduc, mBB) or 32 rounds (LD6, milli-units), with search work as a fraction of always-solve and single-core seconds. Rejected provisional work is included in the work fraction.

| Rule | Leduc round | Leduc d2 | Leduc d4 | LD6 d4 (nested 32) |
| --- | --- | --- | --- | --- |
| always solve (256 / 32) | 6.31 · 1.00 · 11.1 s | 5.68 · 1.00 · 12.3 s | 23.7 · 1.00 · 9.8 s | 5.16 · 1.00 · 11.4 s |
| S3c reuse τ 1e-2 | 6.13 · 0.73 · 9.2 s | 5.36 · 0.54 · 6.2 s | 19.8 · 0.55 · 5.2 s | 5.16 · 0.08 · 0.9 s |
| S3c continue (16 → 256 while gap > 1e-3) | 6.39 · 0.66 · 9.0 s | 5.76 · 0.83 · 10.5 s | 23.2 · 0.44 · 4.1 s | 4.71 · 0.97 · 10.2 s |
| **fixed 16, τ 1e-2** | **6.01 · 0.20 · 2.7 s** | **4.91 · 0.21 · 2.4 s** | **20.3 · 0.14 · 1.2 s** | **4.68 · 0.07 · 0.6 s** (n0 = 4) |
| fixed 64, τ 1e-2 | 6.20 · 0.22 | 5.73 · 0.20 | 19.2 · 0.19 | – |
| fresh 16 (no reuse), τ 1e-2 | 5.84 · 0.25 | 5.75 · 0.28 | 21.9 · 0.19 | – |
| fixed 16, τ 1e-3 | 6.65 · 0.65 | 6.09 · 0.83 | 22.2 · 0.38 | – |
| previous | 5.89 · 0.69 | 6.56 · 0.53 | 22.2 · 0.53 | – |
| range | 5.79 · 0.21 | 7.60 · 0.21 | 22.3 · 0.18 | – |
| surprise | 6.64 · 0.23 | 4.97 · 0.21 | 27.4 · 0.23 | – |
| suspense | 5.95 · 0.23 | 5.60 · 0.21 | 22.4 · 0.25 | – |
| fragility | 5.51 · 0.24 | 4.79 · 0.21 | 24.2 · 0.21 | 5.13 · 0.76 |
| decreasing τ_t = 0.1 t^(−1/2) | 6.40 · 0.35 | 4.62 · 0.40 | 21.8 · 0.20 | 5.05 · 0.09 |
| error budget Σ gap × mass ≤ 2 | 6.36 · 0.83 | 6.00 · 0.89 | 27.1 · 0.52 | – |
| typed (floor 1e-2, typed gap ≤ 1e-3) | 5.99 · 0.71 | 6.09 · 0.90 | 21.5 · 0.44 | 4.71 · 1.08 |

**Baselines.** Uninterrupted full depth reaches 0.437 mBB after 1024 rounds in 0.023 s (work 4.0e6). LD6 full depth reaches 2.4e-5 milli-units after 256 rounds in 1.2 s. Pinned losses, current exploitability and work to reach fixed levels are in `s4/report.md`.

**S4a findings.**
- **The fixed small budget wins.** Reuse plus a 16-iteration start with exact corrective continuation (τ = 1e-2) reduces search work by 79–93% at equal or better deployed exploitability in all four settings.
- **Matched quality.**
  - Leduc round, deployed ≤ 10 mBB: 3.9e8 histories against 1.9e9.
  - Leduc d4, deployed ≤ 25 mBB: 2.2e8 against 1.5e9.
- **Signal-guided budgets.**
  - **Work.** They spend about the same work (0.18–0.25).
  - **Quality.** No signal is better in all settings:
    - range is worst at d2 (7.6);
    - surprise is worst at d4 (27.4);
    - fragility is best at round and d2 but worse at d4.
  - **Overall.** The signals add no reliable value over the fixed rule in these games.
- **Rules that cost more.**
  - **previous gap.** It mostly retries reuse and continues long solves (0.53–0.69 of the work).
  - **τ = 1e-3.** It spends more for no better result.
  - **error budget.** Once a cumulative budget of 2 (gap × mass units) is exhausted, every later evaluation solves to the maximum, so it costs nearly as much as always-solve and is sometimes worse (d4 27.1). This is a negative result at this setting.
- **Decreasing tolerance.** τ_t = 0.1 t^(−1/2) is a reliable middle (0.09–0.40 of the work) and is best at d2 (4.62).

**Memory (S4 does not change it).**
- **Persistent.** Persistent state (prefix optimizer plus oracle average) is 8.2 / 7.5 / 13.8 KiB for Leduc round / d2 / d4, against 29.2 KiB at full depth. For LD6 d4 it is 172 KiB against 633 KiB. This is a constant-factor saving, not an asymptotic one: the oracle scales with the full-game rows below the horizon (S3 conclusions).
- **Peak transient.** Nested solver tables and scratch: 107–117 KiB in Leduc and 9.4 MiB in LD6 (materialized continuation backups). Provisional re-evaluation adds no persistent state; its per-state record is a few numbers plus two range vectors.

### S4b. Acceptance and error control: does the ranged gap miss typed errors?

`typed_error_audit.py` measures three errors separately.
- **Ranged error.** The conditional saddle gap of the evaluation actually used, at the actual ranges.
- **Conditional typed error.** |v_used − v_LP| per type with positive counterfactual mass, against #67's exact continuation LP at the same ranges (secondary objective 0), and the distance to the interval of the LP witnesses (secondary objectives −1/0/+1). It is split into positive-range types (x > 1e-3 max), low-range types (0 < x ≤ 1e-3 max) and zero-range types. For zero-range types the exact value is a selection (S1), and the witness interval bounds it only from inside.
- **Global strategic error.** Exact exploitability of the deployed and committed profiles (S4a runs).

**Controls: a continuation solved at zero range, reused at a tiny positive range.**

| Control | ε | Ranged gap (accepted) | Floored-range gap (typed criterion, floor 1e-2) | Uniform-tremble gap | Typed value used | Positive-range limit | Typed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| three-type, B at ε | 1e-6 | 1.0e-6 | 9.9e-3 | 9.7e-7 | 0 | −1 | 1 |
| three-type, C at ε | 1e-6 | 1.0e-6 | 9.9e-3 | 9.7e-7 | 0 | +1 | 1 |
| Leduc kk\|K\|, seat 0 J, K at ε | 1e-6 | 1.5e-6 | 1.5e-2 | 3.7e-2 | 4.5 | 1.5 | 3 BB |
| Leduc kk\|K\|, seat 0 J, K at ε | 1e-8 | 1.5e-8 | 1.5e-2 | 3.7e-2 | 4.5 | 1.5 | 3 BB |

**Committed evaluations along 256 rounds** (sampled every 32 rounds; maxima over samples and boundary states; BB):

| Configuration | Cut | Max ranged gap | Max positive-range typed error | Zero-range: max error vs LP sel. 0 / outside witness interval | Deployed @256 (mBB) |
| --- | --- | ---: | ---: | ---: | ---: |
| always 256 | round | 0.0048 | 0.29 | 0.55 / 0.48 | 13.0 |
| S3c reuse 1e-2 | round | 0.0098 | 0.31 | 0.44 / 0.02 | 11.3 |
| fixed 16, τ 1e-2 | round | 0.0100 | 0.54 | 0.19 / 0.19 | 15.4 |
| decreasing τ | round | 0.0172 | 0.82 | 0.62 / 0.62 | 11.9 |
| typed (floor 1e-2) | round | 0.0058 | 0.29 | 0.53 / 0.14 | 15.0 |
| fragility | round | 0.0100 | 0.78 | 0.71 / 0.71 | 14.0 |
| always 256 | d4 | 0.0076 | 1.68 | 2.33 / 0.003 | 42.2 |
| S3c reuse 1e-2 | d4 | 0.0097 | 1.18 | 8.83 / 0.07 | 41.3 |
| fixed 16, τ 1e-2 | d4 | 0.0099 | 0.66 | 8.60 / 0.24 | 44.8 |
| decreasing τ | d4 | 0.0118 | 1.59 | 8.97 / 0.25 | 38.0 |
| typed (floor 1e-2) | d4 | 0.0051 | 1.63 | 8.26 / 0.03 | 51.5 |
| fragility | d4 | 0.0100 | 1.19 | 3.42 / 0.38 | 43.6 |

**S4b findings.**
- **The ranged criterion misses typed errors.**
  - **Controls.** Reused continuations are accepted at ranged gaps of 1e-6 to 1.5e-8 while the deviation value of the low-range type is off by 1–3 BB.
  - **Trajectories.** Every configuration, including always-solve with 256 iterations, commits positive-range typed errors of 0.3–1.7 BB at ranged gaps ≤ 0.017.
  - **Cause.** The ranged equilibrium objective weights types by their range, so low-mass types are controlled only weakly. These are errors of the objective, not of the adaptive budget.
  - **Zero-range types.** Their values differ from one LP selection by up to 9 BB, but stay within the LP witness interval up to 0.003–0.71 BB: largely selection, not error.
- **A floored-range typed criterion detects the controls; a uniform tremble does not.** This criterion is the ranged gap after lifting every positive-range type to at least 1e-2 of the maximum. It is exact and reference-free.
  - **Controls.** It flags all four (1e-2 to 1.5e-2, against ranged gaps of 1e-6 to 1.5e-8).
  - **Uniform tremble.** Lifting all types including zero-range ones fails on the symmetric three-type control (9.7e-7), because absent B and C cancel. It is kept as a negative result.
  - **Zero-range types.** No direction exists for them, so a reference-free criterion cannot decide their values.
- **Cost against benefit.** In trajectories, the typed criterion costs 3–15× the work of the plain fixed rule (0.44–1.08 of always-solve) and rejects 1e5–2e5 typed checks per Leduc run. It does not lower the positive-range typed errors consistently (0.29 vs 0.54 at round, 1.63 vs 0.66 at d4), and it does not improve final deployed exploitability consistently (5.99 vs 6.01, 6.09 vs 4.91, 21.5 vs 20.3, 4.71 vs 4.68). Under an unchanged objective, extra iterations correct low-mass typed errors only slowly (S1: 4.48 → 3.95 BB after 20,000 iterations at ε = 1e-6).
- **Global strategic effect.** At 1024 rounds, no adaptive configuration has worse deployed exploitability than always-solve by more than 4 mBB, and most are better.
- **Deterrence.**
  - **Leduc d4.** The obs 50 deterrent under best-response continuation is broken in every configuration, including always-solve (+0.089 BB).
  - **Leduc round.** Every rule with a 16- or 64-iteration start and τ = 1e-2 restores it: fixed, fresh, range, surprise, suspense, fragility and decreasing τ, at −0.005 to −0.010 against always-solve's +0.0018. Configurations that are reuse-heavy or have tighter tolerances (S3c reuse and continue, previous, τ = 1e-3, error budget, typed) stay marginally undeterred (+0.0003 to +0.0015).
  - **Forced entry.** Deviator-forced margins equal the plain ones, because the branches are reached.
  - **LD6 obs 2.** It is deterred in every configuration (−0.026 to −0.028).

### S4c. Evaluation summary

- **Objective met.** Work drops by 79–93% without loss of strategic accuracy, using the exact corrective test before commit and the fixed small-budget rule with reuse.
- **Selective search against full depth.** It does not beat uninterrupted full depth in these small games, and was not required to: full depth remains far ahead on Leduc (0.44 mBB in 0.023 s).
- **Negative results kept.**
  - Signal-guided budgets give no consistent gain.
  - The previous-gap rule and τ = 1e-3 are expensive.
  - The cumulative error budget degenerates to always-solve once exhausted.
  - The uniform-tremble typed criterion fails on the symmetric control.
  - The floored typed criterion detects low-range typed errors but is costly without a consistent gain.
  - The obs 50 deterrent at Leduc d4 is broken under every budget rule.

## S5: bounded-memory deployment of the complete-strategy average

S5 is on branch `claude/native-search-s5` (S4 frozen at 7b8b7a7). Results are in `results/native-search/s5/`: `report.md`, `s5-0/`, `s5a/`, `s5b/`, `s5c/`. Everything stays tabular with exact beliefs and PDCFR+ is unchanged.
- **Reference rule.** The adaptive-search reference is the fixed rule from S4: provisional reuse, plus iteration continuation (16 → maximum) at τ = 1e-2.
- **Objective.** Bounded-memory strategic deployment that keeps the S2 consistency: deploying the exact realization-weighted average of the continuations actually used.

### S5-0. Tolerance satisfied vs budget exhausted (instrumentation only)

**Outcome classes.** Every evaluation used by a seat update is logged (`evaluation_log()`: round, observation, kind, residual gap, tolerance, iterations) and counted in `Work`:
- **reuse accepted.** The previous continuation re-evaluated at the new ranges, with gap ≤ τ.
- **early accepted.** A fresh solve with gap ≤ τ at a check before the maximum.
- **maximum, gap ≤ τ (satisfied).** Run to the iteration maximum, with the final gap meeting τ.
- **maximum, gap > τ (exhausted).** Run to the maximum with the final gap still above τ. **This continuation is used anyway**, and its residual gap is recorded.
- **maximum, no τ.** Always-solve, and the fresh solves of S3c reuse.
- **unreached (gap undefined)** and **cache hit (identical ranges).**

Deployment solves are not logged.

**Trajectories unchanged.**
- **Traces.** All 16 re-run S4 reference rows (Leduc round/d2/d4 × always, S3c reuse, S3c continuation and the fixed rule; LD6 d4 × the same four) are identical to the archived S4 traces: deployed, re-solved and current exploitability, certificates, work and diagnostics.
- **Tests** (`test_s5.py`): the first 64 rounds match the S4 trace; the classification invariants hold (accepted and satisfied gaps ≤ τ, exhausted gaps > τ, maxima at the iteration limit); the counters match the log.

**Outcomes over the whole run:**

| Run | Evaluations | Reuse / early accepted | Max, gap ≤ τ | Max, exhausted | Exhausted residual gap q50 / q90 / q99 / max | Max, no τ: gap q50 / q90 / max |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Leduc round, fixed rule (τ 1e-2) | 30,720 | 8,280 / 22,416 | 0 | **0** | – | – |
| Leduc d2, fixed rule | 16,384 | 4,951 / 11,425 | 0 | **0** | – | – |
| Leduc d4, fixed rule | 55,296 | 26,272 / 25,006 | 8 | **6** | 0.011 (all 6) | – |
| LD6 d4, fixed rule (4 → 32) | 640 | 408 / 19 | 0 | **0** | – | – |
| Leduc round / d2 / d4, S3c continuation (τ 1e-3) | 30,720 / 16,384 / 55,296 | 0 / 22,069 · 10,720 · 46,065 | 781 / 438 / 519 | **7,846 / 5,218 / 5,030** (26% / 32% / 9%) | 0.0020 / 0.0039 / 0.0055 / 0.011 · 0.0019 / 0.0032 / 0.0082 / 0.010 · 0.0020 / 0.0045 / 0.010 / 0.027 | – |
| LD6 d4, S3c continuation | 640 | 0 / 361 | 0 | 64 (10%) | 0.0013 | – |
| Leduc round / d2 / d4, always solve (256) | 30,720 / 16,384 / 55,296 | – | – | – | – | 3.0e-4 / 2.4e-3 / 0.015 · 5.5e-4 / 2.3e-3 / 0.010 · 1.3e-10 / 1.0e-3 / 0.032 |

The remaining evaluations are unreached public states or cache hits.

**S5-0 findings.**
- **Fixed rule.** With τ = 1e-2 the reference rule almost never uses an exhausted continuation: 6 of 55,296 at Leduc d4, with residual gap 0.011, just above τ.
- **S3c continuation with τ = 1e-3.** It uses exhausted continuations in 9–32% of evaluations, with residual gaps up to 0.027. Its "tolerance" is often not met, and its work saving comes partly from early acceptance and partly from simply stopping at the maximum.
- **Always-solve.** Gaps reach 0.010–0.032, the same order as τ = 1e-2. The reference rule's acceptance is therefore no looser than the fixed 256-iteration budget.

### S5a. Exact historical replay (`replay_scaling.py`, `s5a/replay.json`)

**Question.** Can the deployed continuation average be reconstructed exactly from range summaries plus deterministic solver provenance, without storing the S2 oracle (the materialized realization-weighted continuation average, Θ(rows below the horizon))? The fixed reference rule is used throughout (`adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2)`; LD6 4 → 32), on materialized topology. Tests cover both topologies.

**Mechanisms** (`SearchConfig::replay_log`, `SearchConfig::oracle`):
- **R1, log replay.**
  - What is logged:
    - every fresh nested solve, as (state, iterations, both raw ranges);
    - every accumulation event, as (round, seat, state, index of the solve whose continuation was used, seat range).
  - A reused continuation (provisional accept, cache hit) points to its originating solve, so the dependency chain is explicit.
  - **Deployment** (`stitch_replay()`) re-runs each referenced solve, plain PDCFR+ at the logged iteration count with no checks, then accumulates in the original order with the original fade.
  - The oracle can be switched off (`oracle=False`); the trajectory does not depend on it.
- **R2, re-run.** Nothing extra is stored. Deployment re-runs the whole deterministic search with the accumulator on.
- **R2, query-time.** The same re-run, but with `set_accumulation(mask)` so that only the queried boundary states accumulate.

**Parity.** Log replay equals the oracle **bitwise** in every measured case:
- all 28 rows below;
- in `test_s5.py`, on KP3 d1, KP13 d2, Leduc round/d4 and LD6 d4 × {fixed rule, S3c reuse, S3c continuation, always-solve} × {procedural, materialized};
- after a mid-run checkpoint and resume (the log travels in the evaluator checkpoint);
- with the oracle off.

The deterministic re-run is also bitwise. Query-time re-run reproduces the queried states' rows bitwise and allocates the accumulator only for them.

The replay redoes exactly the logged nested work: at KP3 r256 it makes the same 301 solves over 4,816 iterations and 230,316 histories as the search. It skips the prefix and the provisional checks.

**Stored bytes against rounds R** (selected rows; full table in `s5/report.md`):

| Game, cut | Rows below / all | Oracle | Last continuation per state (needed for reuse) | Replay log at R = 16 / 64 / 256 / 1024 | Log ÷ oracle at the last R | Evaluator checkpoint at the last R | Replay ÷ search time | Query re-run of one state |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| KP3 d1 | 9 / 12 | 144 B | 144 B | 4.1 / 15 / 54 / 193 KiB | 1,372× | 277 KiB | 0.7–3.2 | 4.5 ms, 96 B |
| KP13 d1 | 39 / 52 | 624 B | 624 B | 14 / 49 / 177 / 689 KiB | 1,130× | 777 KiB | 0.9–1.1 | 69 ms, 416 B |
| KP13 d2 | 13 / 52 | 208 B | 208 B | 7.0 / 28 / 113 / 450 KiB | 2,215× | 498 KiB | 0.8–1.2 | 65 ms, 208 B |
| Leduc d2 | 279 / 288 | 6.5 KiB | 6.5 KiB | 21 / 81 / 321 / 1,246 KiB | 186× | 1.6 MiB | 0.9–1.0 | 2.28 s (search 2.80 s), 432 B |
| Leduc round | 270 / 288 | 6.3 KiB | 6.3 KiB | 39 / 157 / 623 / 2,393 KiB | 369× | 3.0 MiB | 1.0–1.2 | 2.44 s (2.33 s), 432 B |
| Leduc d4 | 198 / 288 | 4.6 KiB | 4.6 KiB | 64 / 249 / 939 / 3,657 KiB | 770× | 4.7 MiB | 0.7–1.0 | 1.20 s (1.54 s), 144 B |
| LD6 d4 (R = 4 / 8 / 16 / 32) | 3,108 / 3,240 | 146 KiB | 146 KiB | 26 / 44 / 81 / 162 KiB | 0.18× at R 4, **1.11×** at R 32 | 488 KiB | 0.6–1.0 | 0.65 s (0.63 s), 75 KiB |

Columns:
- Full-depth strategic tables are 864 B (KP3), 3.7 KiB (KP13), 29 KiB (Leduc) and 633 KiB (LD6).
- The prefix's own strategic state is 216 B to 26 KiB.
- Timings: single core, one at a time, load average 0.2–0.7.

**Transient memory.**
- A log replay keeps one scratch continuation solver per boundary state: the same footprint as the search's own evaluator.
  - Leduc d4: 263 KB materialized, 139 KB procedural.
  - LD6 d4: 35.8 MB materialized, 1.8 MB procedural.
- The accumulators of different boundary states are independent, so a state-by-state replay would hold one solver at a time (not implemented). That would be a constant-factor change.
- The deployed output itself is still Θ(rows below) unless deployment is query-time.

**Accounting of all state the reference rule keeps (fixed game):**
- **Last continuation per boundary state, Θ(rows below).** The reuse rule must keep the last continuation policy of every boundary state in order to re-evaluate it at the next ranges. This is exactly the oracle's size, independent of whether the oracle is kept.
  - The implementation keeps all four PDCFR+ tables per state (current, regret, average and innovation) plus the oracle: 5× the oracle, 746 KB vs 149 KB in LD6. Only the last policy (one table) is needed for reuse.
  - **Dropping the oracle (R1 or R2) therefore saves at best one of two tables (last continuation plus oracle): a factor ≤ 2, constant.**
- **Replay log, Θ(R × Σ boundary types × (1 + fresh-solve share)) × 8 B.** It grows linearly and without bound in R: 0.2–6.5 KB per round here.
  - It is smaller than the oracle only while R < rows below × width ÷ (2 × boundary types × (1 + f)). That holds below ≈ 29 rounds in LD6 d4 and never beyond R = 16 in KP or Leduc.
  - At 1,024 rounds the log is 186–2,215× the oracle and 42–229× the **full-depth** strategic tables.
  - **This is not a saving. Memory is moved from Θ(rows below) into Θ(R × boundary types).**
- **Evaluator checkpoint.** It contains the log, so a resumable R1 search carries the log as well (2.3–2,451× the oracle).
- **R2, re-run.** It adds zero stored bytes beyond the search's own state, which already contains the Θ(rows below) last continuations. Deployment costs a full search: 0.65–2.4 s here, against 0 for reading the oracle.
  - Query-time cuts the transient accumulator to the queried states (96 B to 75 KiB) but still costs a full search per query.
  - Checkpointing every K rounds trades time for memory (R/K checkpoints, each Θ(rows below)). It does not beat the oracle.

**S5a findings.**
- **Exact historical replay is feasible and bitwise.** The dependency chain of reused continuations is the only non-obvious provenance; it needs one solve index per accumulation event.
- **It is not a memory reduction for this search.**
  - The log grows linearly in rounds and exceeds the oracle after 16–29 rounds in every game measured.
  - The deterministic re-run stores nothing, but it pays the whole search per deployment or query.
  - In both cases the search itself must already hold Θ(rows below) last continuations for its reuse rule.
- **Constant-factor savings only:** dropping the oracle table (≤ 2× on the minimal per-state state), and a state-by-state replay of the transient solvers. **No asymptotic saving.**

### S5b. Compact strategic commitments (`compact_commitments.py`, `commitment_witnesses.py`, `s5b/witnesses.json`)

**Question.** Can the continuation below each boundary state be reconstructed from compact constraints, one scalar per opponent type, instead of from the Θ(rows below) oracle? We use exact LP witnesses at the deployed prefix. The fixed reference rule is used throughout: 1,024 rounds for KP and Leduc, 32 for LD6.

**Commitment.** At boundary state b, for defender r and opponent d = 1 − r, the commitment is the opponent's typed counterfactual best-response value:

CFV_b(c) = Σ BR_d(j) over d's entry information sets j at or below b of private type c, plus the terminals below b that d reaches with its last own sequence above b.

Here d's own reach is excluded, while chance and r's complete-profile realization are included.
- **Monotonicity.** d's global best response is a maximum over d's trunk strategies of a function that is non-decreasing in every CFV_b(c). Any continuation with CFV_b(c) ≤ U_b(c) for all (b, c) therefore yields d a best response no larger than the trunk best response with U in place of the values.
- **Checked exactly.** `trunk_best_response` with the exact values reproduces `best_responses` to 1e-13 on KP3 d1, Leduc d2 and Leduc d4 (test).

**Theory: whose trunk is fixed.**
- **Burch, Johanson and Bowling (CFR-D re-solving).** They store the opponent's counterfactual values against a strategy σ and re-solve the subgame under a gadget. The guarantee is relative to σ with σ's trunk held fixed.
- **Moravčík et al. (DeepStack, continual re-solving).** The trunk is the history actually played. The opponent values are those of the previous re-solve, enforced by the gadget, and the error is the sum of the value and re-solve errors.
- **Brown and Sandholm (safe and nested subgame solving).** They use reach and max-margin gadgets. Safety is per opponent type at the subgame root, relative to a blueprint whose trunk and values are fixed.
- **Our alternating trajectory.** The trunk moves every round, and every nested solve is an equilibrium for that round's ranges only. The deployed object is the realization-weighted average over rounds, so the fixed-trunk guarantee applies only after the run, to the deployed trunk with the oracle's values. Two commitments follow:
  - **Exact (fixed trunk).** U = CFV of the oracle, computed once from the oracle after the run and then stored as Θ(boundary types). Guarantee: BR_d(reconstruction) ≤ BR_d(oracle) for each seat.
  - **Running bound (moving trunk, `SearchConfig::commitments`).** At each accumulation event, d's typed values against the continuation used, with r's raw range, are averaged with exactly the oracle's fade. The values are linear in r's realization, so this average is ≥ the values against the averaged continuation (convexity of the max), with equality after one round (tested).
    - It is Θ(boundary types) online and **never needs the oracle**.
    - Its guarantee is relative to the bound only: BR_d(reconstruction) ≤ `cert`_d, the exact trunk best response with U in place of the values. `cert` is ≥ the oracle's best response.

**Witnesses** (both seats, every boundary state, trunk = deployed prefix):
- **Max-margin LP.** Minimize ε subject to CFV_b(c) − U_b(c) ≤ ε. Variables: r's sequence form below b anchored at the trunk, and d's best-response values. The constraint rows are normalized by r's entry mass, which leaves r's rows uniform when the mass is zero.
- **Control 1: S2 re-solve** at the deployed ranges.
- **Control 2: the trunk-conditioned global LP.** For each seat, the exact minimum of d's global best response over all of the seat's rows below the horizon. It uses D2 minimax and needs no commitment, but it is one LP over the whole game below the horizon.

**Exploitability** (milli-units; Leduc in mBB; exact):

| Game, cut | Rows below | Oracle bytes | Commitment bytes | Oracle | Re-solve (S2) | Gadget, exact CFVs | Gadget, running bound | Running certificate | Trunk-conditioned LP | LP time, all states |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KP3 d1 | 9 | 144 B | 128 B | 3.56 | 84.6 | 2.02 | 2.02 | 4.81 | 1.22 | 0.01 s |
| KP13 d1 | 39 | 624 B | 448 B | 1.16 | 19.9 | 1.13 | 1.13 | 2.78 | 0.66 | 0.01 s |
| KP13 d2 | 13 | 208 B | 224 B | 0.79 | 7.01 | 0.79 | 0.79 | 1.99 | 0.79 | 0.003 s |
| Leduc d2 | 279 | 6.5 KiB | 512 B | 4.91 | 9.39 | 3.24 | 3.61 | 5.87 | 1.08 | 0.06 s |
| Leduc round | 270 | 6.3 KiB | 960 B | 6.01 | 19.4 | 5.06 | 5.42 | 7.23 | 2.06 | 0.08 s |
| Leduc d4 | 198 | 4.6 KiB | 1.7 KiB | 20.3 | 294 | 17.0 | 16.8 | 21.6 | 11.1 | 0.13 s |
| Leduc d5 | 117 | 2.7 KiB | 1.5 KiB | 14.9 | 276 | 13.9 | 13.9 | 15.2 | 8.32 | 0.11 s |
| LD6 d2 | 3,228 | 151 KiB | 560 B | 4.743 | 4.629 | 4.738 | 4.738 | 4.743 | 4.594 | 0.98 s |
| LD6 d4 | 3,108 | 146 KiB | 3.4 KiB | 4.683 | 4.682 | 4.682 | 4.682 | 4.683 | 4.682 | 0.86 s |

**Per-type checks** (exact typed values recomputed from each assembled profile):
- **Gadget with exact values.**
  - The excess over the commitment is ≤ 2.2e-16 absolute and ≤ 3.2e-16 relative to the entry mass in every row.
  - Each seat's best response is ≤ the oracle's.
  - Exploitability is lower than the oracle in all 9 rows: by 1.1e-8 (KP13 d2) to 34% (Leduc d2, 4.91 → 3.24 mBB).
- **Gadget with the running bound.**
  - The excess over its bound is ≤ 2.3e-15.
  - Exploitability is ≤ the certificate in all rows.
  - Here it is also ≤ the oracle in all 9 rows. **This is not guaranteed:** the certificate exceeds the oracle by 0.3–1.6 milli-units in KP and Leduc.
- **Running-bound looseness** (bound − exact value against the oracle):
  - minimum ≥ −2.3e-15, as an upper bound should be;
  - maximum 6.5e-4 to 2.5e-3 (KP), 6.7e-4 to 8.9e-3 (Leduc), 1.4e-4 (LD6 d2), and 2.6e-18 on LD6 d4 (tight at 32 rounds).
- **Re-solve (S2) is not safe per type.** Its typed values exceed the oracle's by up to 0.17 (KP3), 0.20 (Leduc d5) and 1.5e-3 (LD6 d4).
- **The trunk-conditioned LP is not per-type safe either.** It exceeds the oracle's typed values by 1.5e-3 to 7.7e-2 and redistributes value across types, yet it has the lowest exploitability everywhere because it optimizes the global best response directly.

**Controls.**
- **Zero range.** (state, seat) pairs where the defender never enters: 1 of 4 (KP3), 1 of 4 (KP13 d1), 1 of 2 (KP13 d2), 6 of 54 (Leduc d4), 12 of 48 (Leduc d5).
  - There all typed values are zero for any continuation, so the LP is skipped and the rows are uniform; the exact check covers them.
  - LD6 d4 has one tiny-mass pair (< 1e-6).
- **Tiny-range probe.** The same LP is solved at the range × 1e-9.
  - Normalized by the entry mass, the excess is ≤ 8.9e-11 relative.
  - Unnormalized, HiGHS's absolute tolerances let the per-type excess reach 1.5e-2 to 0.47 of the mass (KP13 to Leduc d5; KP3 is unaffected).
  - **A per-type statement at tiny ranges therefore needs normalization or an exact post-check;** every number above is post-checked.
- **Forced-entry deterrence.** Margins below are best-response-continuation / deviator-forced, in BB:

  | Leduc d5 (obs 50 and 53 are boundary states) | obs 50 | obs 53 |
  | --- | ---: | ---: |
  | Oracle | +0.018 | −0.034 |
  | Re-solve | **+0.564 / +0.564, gain 12.5 mBB** | **+0.240** |
  | Gadget, exact | **−0.015** | −0.078 |
  | Gadget, running | **−0.042** | −0.116 |

  - **Leduc d5.** The re-solve reproduces the S2 failure, while both gadgets deter both deviations.
  - **Leduc d2, round and d4** (obs 50 and 53 lie inside a continuation). The gadgets turn every margin into indifference (|margin| ≤ 1e-13). This loses the oracle's strict deterrence where it had it (d2: −0.023 and −0.125), and **repairs** the oracle's broken obs 50 at d4 (+0.043 → 0). The root constraints do not control interior margins.
  - **LD6 obs 2** is deterred by every witness: −0.027 (oracle) and −0.033 (gadgets, at d2).
  - **The trunk LP** makes every Leduc margin exactly indifferent.

**Instrumentation and cost.**
- Trajectories are bitwise unchanged with the running bound on (all 9 runs and a test); it travels in the checkpoint (resume test), and replay stays bitwise.
- Cost: one typed best-response pass per accumulation event. Repeated single-core minima: +8% (Leduc round, 2.18 → 2.37 s) and +38% (LD6 d4, 0.48 → 0.66 s). Load average 0.3–0.5.
- The LPs at deployment take ≤ 1 s for all LD6 states and both seats; the largest LP has 2,893 variables (LD6 d2).

**Storage, labelled.**
- **The commitment is Θ(Σ_b boundary types).** It is 128 B to 3.4 KiB here, against the oracle's Θ(rows below): 13× smaller (Leduc d2), 42× (LD6 d4) and 277× (LD6 d2), but the same size in KP, where boundary types ≈ rows below.
- **This is an asymptotic saving in the stored deployment artifact** when subgames are large compared with their roots.
  - The gadget re-solve at deployment is transient Θ(rows below one state) plus LP time.
  - The exact-value commitment still needs the oracle once, at the end of the run.
  - The running bound needs no oracle at any time.
- **It is not by itself a saving in search memory.** The reuse rule still holds the last continuation per state (S5a); see S5c.

**S5b findings.**
- **Yes, at the deployed prefix.** With the trunk held fixed, max-margin LPs under one scalar per opponent type reconstruct continuations that meet the commitment per type, to ≤ 1e-15 after an exact check. They are never more exploitable than the oracle (exact values, by monotonicity), and in these runs they are less exploitable.
- **The running bound removes the oracle entirely.** Its guarantee is relative to the bound, which is loose by up to 1.6 milli-units of certificate in Leduc and tight in LD6. The fixed-trunk safety of Burch et al. or Brown and Sandholm does not transfer to the moving trunk; convexity gives only an upper bound.
- **Per-type root constraints do not preserve interior deterrence.**
  - Strict margins collapse to indifference.
  - At boundary states the gadgets deter where the re-solve fails (Leduc d5).
- **Naive re-solve remains unsafe** (S2): it violates the commitments by up to 0.2 per type and is 1.9–24× more exploitable in KP and Leduc. In LD6 it is within 2.5% of the oracle.
- **The trunk-conditioned global LP is the best witness in exploitability,** but it is not decomposed by boundary state and is not per-type safe.

### S5c. Scaling assessment: does any reconstruction change asymptotic memory? (`scaling_assessment.py`, `s5c/scaling.json`)

**Notation.**
- **Row counts:** N rows in total, P prefix rows, B = N − P rows below the horizon, S boundary states, T = Σ_b (types₀ + types₁), max_b = the rows below the largest boundary state, w the width, R outer rounds.
- **Byte counts are native and in doubles.** The PDCFR+ state is 4 tables. A fresh nested solve cold-starts its tables (S4 code), so the nested iteration count changes time, never memory.

**Stored bytes as functions of rows and rounds.** Measured where marked; the minimal variants are accounted from measured counts.

| Option | Persistent bytes | Grows with R? | Deployment cost | Label vs full depth 4Nw |
| --- | --- | --- | --- | --- |
| Full depth (reference) | 4Nw | no | none | – |
| S2–S4 as implemented (oracle, reuse; measured) | 4Pw + 4Bw (solver tables) + Bw (last policies) + Bw (oracle) | no | read | **worse** (×1.08–1.44) |
| Minimal with oracle and reuse | 4Pw + Bw (last policy, needed by reuse) + Bw (oracle) | no | read | constant factor (≈ 2× at most: 4N / (4P + 2B)) |
| Drop the oracle: R1 log replay (S5a) | 4Pw + Bw + ≈ 8·R·(T/2)·(2 + f) | **linearly** | re-run the logged solves | **not a saving**: Θ(N + R·T); exceeds the oracle after 16–29 rounds |
| Drop the oracle: R2 re-run (S5a) | 4Pw + Bw | no | the whole search, per deployment | constant factor (one table) |
| Query-time deployment (S5a) | unchanged | no | re-run; accumulator Θ(rows of the queried state) | asymptotic in the **output** only |
| One boundary solver at a time (accounted) | 4·max_b·w transient instead of 4Bw | no | – | constant factor in these games (max_b/B = 0.07–1.0) |
| Exact-value commitment (S5b) | stored artifact 8(T + 2S) | no | one LP per state, transient Θ(max_b) | **asymptotic in the stored artifact**, but needs the oracle once (Θ(N) during the run) |
| Running commitment + always-solve + one state at a time (S5b) | 4Pw + 8(T + 2S); transient 5·max_b·w | no | LP per state | **the only option with asymptotically smaller search memory**: Θ(P + T + max_b) vs Θ(N) |

**Measured per game** (bytes; full table in `s5/report.md`):

| Game, cut | N / P / B | S / T / max_b | Full depth | As implemented | Minimal with oracle and reuse | Always-solve + commitment: persistent + transient | Full ÷ peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| KP3 d1 | 12 / 3 / 9 | 2 / 12 / 6 | 864 | 1.1 KiB | 504 | 344 + 480 | 1.05 |
| KP13 d1 | 52 / 13 / 39 | 2 / 52 / 26 | 3.7 KiB | 4.6 KiB | 2.1 KiB | 1.4 + 2.0 KiB | 1.08 |
| KP13 d2 | 52 / 39 / 13 | 1 / 26 / 13 | 3.7 KiB | 4.0 KiB | 3.1 KiB | 3.0 + 1.0 KiB | 0.92 |
| Leduc d2 | 288 / 9 / 279 | 8 / 48 / 114 | 29.2 KiB | 40.1 KiB | 14.0 KiB | 1.4 + 13.4 KiB | 1.98 |
| Leduc round | 288 / 18 / 270 | 15 / 90 / 18 | 29.2 KiB | 39.8 KiB | 14.5 KiB | 2.8 + 2.1 KiB | **6.0** |
| Leduc d4 | 288 / 90 / 198 | 27 / 162 / 18 | 29.2 KiB | 37.0 KiB | 18.4 KiB | 10.8 + 2.1 KiB | 2.26 |
| Leduc d5 | 288 / 171 / 117 | 24 / 144 / 9 | 29.2 KiB | 33.8 KiB | 22.9 KiB | 18.9 + 1.1 KiB | 1.47 |
| LD6 d1 | 3,240 / 6 / 3,234 | 6 / 42 / 2,293 | 633 KiB | 911 KiB | 304 KiB | 1.6 + 537 KiB | 1.17 |
| LD6 d2 | 3,240 / 12 / 3,228 | 5 / 60 / 2,292 | 633 KiB | 910 KiB | 305 KiB | 2.9 + 537 KiB | 1.17 |
| LD6 d4 | 3,240 / 132 / 3,108 | 10 / 420 / 1,608 | 633 KiB | 900 KiB | 317 KiB | 29.2 + 377 KiB | 1.56 |

**Topology is separate (a representation choice, not averaging).** The evaluator's topology is Θ(histories below) when materialized (LD6 24.8 MiB) and Θ(rows) when procedural (183–383 KiB).

**Cost and guarantee of the asymptotic option** (always-solve with the running commitment vs the fixed reference rule; exploitability in milli-units; single core, one run at a time, load 0.2–0.7):

| Game, cut | Always ÷ fixed histories | Seconds always / fixed | Fixed: oracle / gadget-run / certificate | Always: oracle / gadget-run / certificate |
| --- | ---: | ---: | --- | --- |
| KP3 d1 (1,024 rounds) | 36.9 | 0.17 / 0.005 | 3.56 / 2.02 / 4.81 | 2.39 / 2.39 / 2.92 |
| KP13 d1 | 32.1 | 2.51 / 0.08 | 1.16 / 1.13 / 2.78 | 2.00 / 2.00 / 2.42 |
| Leduc d2 | 4.8 | 14.0 / 2.78 | 4.91 / 3.61 / 5.87 | 5.68 / 5.20 / 6.05 |
| Leduc round | 4.9 | 12.9 / 2.50 | 6.01 / 5.42 / 7.23 | 6.31 / 5.85 / 6.80 |
| Leduc d4 | 7.2 | 11.6 / 1.86 | 20.3 / 16.8 / 21.6 | 23.7 / 18.8 / 25.4 |
| LD6 d4 (32 rounds) | 14.6 | 10.3 / 0.73 | 4.683 / 4.682 / 4.683 | 5.155 / 5.155 / 5.155 |

**S5c findings.**
- **Every reconstruction that keeps the reuse rule stays Θ(N).** Reuse must hold the last continuation per boundary state (Bw), which is exactly the oracle's size. Dropping the oracle (R1 or R2) is therefore at best a constant factor (≤ 2× on the minimal state). The R1 log shifts memory into Θ(R·T), which grows without bound; R2 shifts it into time, a full search per deployment.
- **The one asymptotic change** is the running commitment with always-solve, one boundary solver at a time and gadget LPs at deployment: persistent Θ(P + T), peak Θ(P + T + max_b).
  - **Measured, it is only a constant factor in these games.** Full ÷ peak is 0.92–1.08 (KP), 1.47–6.0 (Leduc) and 1.17–1.56 (LD6), because one boundary subtree holds 50–71% of LD6's rows (max_b ≈ 0.7·B at d1 and d2) and T ≈ B in KP. It would become asymptotic only in game families where max_b/N → 0 and T/N → 0, such as many balanced public subtrees, the Leduc round cut being the closest case here (6×).
  - **It costs 4.8–37× the search work** of the fixed rule.
  - **Its guarantee is relative to its own certificate** (2.42–25.4 milli-units), not to any oracle.
  - **Its gadget deployment is mixed against the fixed rule's oracle:** better in KP3, Leduc round and d4, and worse in KP13 d1 (+72%), Leduc d2 (+6%) and LD6 d4 (+10%).
- **The exact-value commitment shrinks the stored deployment artifact asymptotically,** to Θ(T): 1.8–13× smaller than the oracle in Leduc and 42–277× in LD6. It does not shrink the search, which needs the oracle at the end.
- **Bytes do not depend on the nested iteration count.** Only the R1 log depends on R.

### S5 conclusion

- **Instrumentation (S5-0).** The fixed reference rule uses an exhausted continuation in only 6 of 55,296 evaluations. The S3c continuation rule uses one in 9–32% of evaluations.
- **Replay (S5a).** Exact replay is bitwise but does not reduce memory. The log grows Θ(R·T), and the re-run trades memory for a full search per deployment.
- **Commitments (S5b).** One scalar per opponent type and boundary state is enough to reconstruct, by exact LP at the deployed prefix, a continuation that is per-type no worse than the oracle and here less exploitable.
  - The fixed-trunk guarantee needs the oracle's values.
  - The oracle-free running bound is certified only by itself.
  - Interior deterrence becomes indifference.
- **Scaling (S5c).** Any rule that reuses continuations keeps Θ(rows below) per-state policies, so every saving is constant-factor except the running commitment with always-solve. That option has persistent Θ(P + T) and peak Θ(P + T + max_b), costs 4.8–37× the work, and in KP, Leduc and LD6 is still only a 0.9–6× constant factor, because single boundary subtrees are large.

## S6: frozen NNUE integration into native recursive search

S6 is on branch `claude/native-search-s6`, created from S5 (70fc715) with #71 (LD6 three-headed NNUE) merged in (66b5908). Results are in `results/native-search/s6/` (`report.md`, `s6a/`, `s6b/`, `s6c/`, `s6d/`).

**What is frozen and what is not.**
- No network is trained. PDCFR+ (α 2.3, β 0, γ 5, alternating) is unchanged and remains the parity reference. There are no optimizer variants and no D2-guided deepening.
- The networks are #64/#66/#71's three-headed NegamixNNUE checkpoints, loaded through their own training code (`nnue_loop.NNUELoop`). Features, chance compatibility, type masks, legal actions and scales are therefore exactly those of training.
- **Objective.** Replace the persistent continuation store of S3–S5 (the last continuation per boundary state, Θ(rows below)) with on-demand reconstruction from the network, keeping:
  - provisional evaluation and correction before commit;
  - exact best-response acceptance;
  - the S5 running and exact commitments.

### S6a. Frozen-network parity (`neural_boundary.py`, `neural_parity.py`, `s6a/parity.json`)

**Checkpoints.** Every native-search game has a trained three-headed checkpoint; no game lacks one.

| Game | Checkpoints (seed 0; seed 42 also archived) | Use here |
| --- | --- | --- |
| KP3 | `negamix-nnue/q3/R-E/kuhn` (phase E) | primary |
| KP13 | `q3/A-equal/kuhn13` (phase A), `q3/E/kuhn13` (phase E) | E primary |
| Leduc | `quantal-logspace/E-quantal-log-1024` (configuration 4, the adopted reference), `negamix-nnue/q3/A-equal-t1e-4` (phase A, ε = 1e-4) | E-quantal primary, A for comparison |
| LD6 | `ld6-nnue/E-uniform` (primary control), `ld6-nnue/E-quantal` | both |

Further Leduc phases (A–D, q4, quantal A2–A5) and LD6 phases A and D are archived but not used.

**Integration** (S1 contract, External-compatible; `FrozenNetwork`, `Provider`):
- **Rows, observations, types.**
  - Native information-set rows are in exactly the training chart's row order, and native observation labels are the chart's public-state indices.
  - A native type t of seat s at a boundary state is chart channel `channels_s[t]`: a card, or LD6's base-6 own-roll index.
  - The chance compatibility rebuilt from the native boundary histories equals the chart's (tests, all four games).
- **Ranges.** Raw search ranges are passed per channel. The network normalizes them on the compatible types, exactly like its training contexts.
- **Values.** The value head returns u_s(k) in pot units (conditional value / scale, seat-s perspective). The contract wants v_s[t] = B_s[t] / M_s[t] in rule units, so v_s[t] = scale · u_s(channels_s[t]), with scale 2 (KP), 6.5 (Leduc) and 1 (LD6).
- **Policy.** The untrembled policy head is used. Quantal or uniform perturbations were part of training deployment and are not applied here.
- **Batching.** The boundary evaluator makes one forward per call over all requested states. Reconstruction makes one forward per depth level over all requested subtrees. Calls, queries and batch sizes are counted in `Work`.
- **Native route.** For S6b–S6d the provider is a Python callback called from the native evaluator, once per seat-update batch (`Search.set_neural`). `External` (S1) also works for the value-only contract.

**Parity** (exact numbers in `s6/report.md`):

| Check | Result |
| --- | --- |
| Search-path forward (per-state and per-level subsets) vs the training path (one forward over every public state), same ranges | max \|Δ\| ≤ 1.8e-15 on all 7 checkpoints. Not bitwise: batch shape changes the BLAS summation order. |
| Native typed fixed-profile boundary values (blueprint = prefix = the checkpoint's strategy snapshot) vs the procedural training targets (`game.targets`, conditional / scale) × scale | ≤ 4.4e-16 (Leduc round cut), 0 elsewhere: units and scale conventions match |
| Network value error in native units at the boundary states, teacher contexts, types with counterfactual mass | KP 8.9e-7 – 2.2e-6 mean; Leduc 4.5e-4 – 6.1e-4 BB mean (max 2.6e-3); LD6 3.9e-4 – 4.3e-4 mean (max 2.2e-3) |
| ... at **zero-own-range** types | KP ≤ 3.4e-6; Leduc 8.0e-4 mean (max 1.3e-3); **LD6 0.053 mean, max 0.66 (E-uniform) and 0.024 mean, max 0.13 (E-quantal)** |
| Exact ranged gap of the reconstructed continuation (policy head propagated from the boundary ranges) at the teacher contexts | KP ≤ 1.5e-6; Leduc E-quantal: all 30 ≤ τ = 1e-2, median 1.5e-4, max 9.7e-3; Leduc A: 28/30 ≤ τ, max 0.065; LD6: all 8 reached ≤ τ, max 1.7e-4 |
| The snapshot's own continuation at the same contexts (perfect imitation) | ≤ 8.4e-5 everywhere |

**Inference cost.**
- Full-game forward: 0.3 ms (KP3), 1.4 ms (Leduc, 96 states) and 9–10 ms (LD6, 95 states), single core, float64.
- Parameters: 44,888 (KP3), 61,608 (KP13), 105,182 (Leduc) and 342,784 (LD6), i.e. 0.35–2.6 MiB.

**A native forward pass is warranted for wall time but not for correctness, and is not implemented here.**
- In S6b the Python provider costs 2–5 ms per seat update on Leduc (S6d), 69–84% of the neural runs' wall time; on LD6 it costs 18–22 ms, 12–13%. Neural search wall time in Leduc is therefore dominated by the callback, while the history work is native.
- The network is tiny (Leduc: two 256-wide sparse accumulators, then 512 → 64 → 64 dense), so a C++ forward would cost microseconds per state.
- Every S6 conclusion below is in history visits, network evaluations and exact exploitability, which a native forward would not change. Its parity target would be ≤ 1e-15 against the training path, the tolerance used here.

**S6a findings.**
- **The frozen networks integrate with the native contract without unit or indexing changes.** Forward parity holds to 1e-15, and native exact typed values equal the training targets × scale to 4e-16.
- **At the teacher's contexts the policy head reconstructs continuations that pass τ = 1e-2 almost everywhere,** and the value head is accurate to about 1e-3 BB in Leduc.
- **Value error at zero-range types is large in LD6 (up to 0.66)**, the S1 zero-range selection problem seen from the network side.

### S6b. Neural continuation reconstruction (`neural_reconstruction.py`, `s6b/*.json`)

**Setting.** S4 fixed-rule acceptance throughout: exact ranged conditional saddle gap ≤ τ = 1e-2, first check at n0 = 16 (LD6: 4), then chunks to the maximum of 256 (LD6: 32). Runs are 1,024 rounds (LD6: 32), materialized, with running commitments and the oracle on as diagnostics; neither changes a trajectory.

**Modes** (new `SearchConfig` flags `neural`, `neural_init`, `neural_values`, `forget`):

| Mode | What carries a continuation across updates | Per evaluation |
| --- | --- | --- |
| always | – | S5 reference: always-solve at the full budget (with #67's bitwise range cache) |
| 1 stored | the last continuation per state (S4) | provisional reuse, exact check, corrective solve |
| 2 cold | nothing (`forget`: solvers drop their solution after commit; no range cache) | fresh solve with early acceptance |
| 3a check | nothing but the frozen network | the network's reconstructed continuation is checked exactly; on rejection a cold corrective solve |
| 3 init | nothing but the network | as 3a, and the corrective solve starts from the reconstructed policy |
| 4 values | nothing but the network | as 3, and on acceptance the boundary values are the value head's, which must also lie within τ of the candidate's exact typed best-response values (same weighting as the gap); otherwise re-search |
| cold-cache | the range cache only (diagnostic) | cold, but a state whose ranges are bitwise unchanged reuses its solve |

**Mode details.**
- **Reconstruction is on demand.** One provider call per seat-update batch receives the raw ranges of every requested boundary state. It returns that state's whole continuation, propagated level by level from those ranges with the network's own policy, plus its typed values. Nothing survives the batch.
- **Warm start in mode 3 changes only the initial current policy.** Regrets, average and innovation are zero and the iteration clock is that of a fresh solve. Uniform rows reproduce a fresh solve bitwise (test).
- **No cache is used in the neural modes.** Tests show that runs with and without `forget` are bitwise identical in every neural mode, as are runs with a freshly loaded network.
- **Exact checks never relax.** An unreached state (zero joint mass, gap undefined) is never accepted, in any mode.

**Work and exploitability** (histories = prefix + nested + exact checks; full table with outcome classes in `s6/report.md`):

| Run (network) | Always: histories, deployed | Stored ÷ always | Cold ÷ always | Neural check ÷ always (recovered) | Neural init (recovered) | Neural values (recovered) | Deployed, milli-units: stored / cold / check / init / values |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| KP3 d1 (R-E) | 2.5e7, 2.39 | 0.027 | 0.133 | 0.073 (+0.57) | 0.058 (+0.71) | 0.106 (+0.26) | 3.56 / 2.62 / 3.72 / 3.48 / 2.64 |
| KP13 d1 (E) | 6.6e8, 2.00 | 0.031 | 0.133 | **0.013 (+1.18)** | **0.013 (+1.18)** | 0.141 (−0.08) | 1.16 / 2.09 / **0.43** / 0.53 / 2.18 |
| Leduc round (E-quantal) | 1.9e9, 6.31 | 0.205 | 0.253 | 0.245 (+0.15) | 0.271 (−0.37) | 0.287 (−0.72) | 6.01 / 5.84 / 5.86 / 6.72 / 6.82 |
| Leduc round (A, ε 1e-4) | 1.9e9, 6.31 | 0.205 | 0.253 | 0.243 (+0.21) | 0.272 (−0.40) | 0.290 (−0.77) | 6.01 / 5.84 / 6.25 / 7.32 / 6.87 |
| Leduc d2 (E-quantal) | 2.0e9, 5.68 | 0.209 | 0.275 | 0.228 (+0.72) | 0.333 (−0.87) | 0.344 (−1.04) | 4.91 / 5.75 / 4.63 / 5.02 / 4.71 |
| Leduc d4 (E-quantal) | 1.5e9, 23.7 | 0.140 | 0.192 | 0.181 (+0.21) | 0.191 (+0.00) | 0.208 (−0.31) | 20.3 / 21.9 / 21.8 / 21.4 / 25.6 |
| Leduc d5 (E-quantal) | 9.6e8, 16.0 | 0.092 | 0.142 | 0.110 (+0.63) | 0.121 (+0.42) | 0.144 (−0.05) | 14.9 / 16.5 / 14.8 / 14.7 / 16.9 |
| LD6 d2 (E-uniform) | 8.1e8, 4.48 | 0.116 | **1.945** | 1.772 (+0.09) | 1.979 (−0.02) | 2.167 (−0.12) | 4.74 / 4.74 / 4.53 / 4.51 / 4.81 |
| LD6 d4 (E-uniform) | 1.5e9, 5.16 | 0.068 | 0.748 | 0.747 (+0.00) | 0.745 (+0.00) | 0.807 (−0.09) | 4.68 / 4.68 / 5.13 / 5.15 / 4.84 |
| LD6 d4 (E-quantal) | 1.5e9, 5.16 | 0.068 | 0.748 | 0.747 (+0.00) | 0.747 (+0.00) | 0.809 (−0.09) | 4.68 / 4.68 / 5.13 / 5.13 / 4.90 |

**How to read the table.**
- **"Recovered"** is (W_cold − W_mode) / (W_cold − W_stored): the share of the stored-continuation saving recovered without any persistent continuation.
- **The S4 reuse advantage** (stored ÷ always) is 0.027–0.21, as in S4.
- **Part of it is the bitwise range cache, not provisional reuse.** Cold-cache, which keeps only the cache, halves cold's work in KP (1.7e6 vs 3.4e6; 4.4e7 vs 8.8e7) and LD6 d2 (8.4e8 vs 1.6e9), but changes Leduc and LD6 d4 by less than 7%.
- **In KP the cache saves the seat update that does not move the ranges.** At d1, seat 1 has no prefix rows, so its update leaves the boundary ranges unchanged.
- **Without a cache, an unreached state is re-solved at the full budget on every update.** Its gap is undefined, so no exact check can accept it. This is why cold exceeds always-solve on LD6 d2 (1.9×).

**Outcomes and residual gaps** (S5-0 classes):
- **Exhausted continuations are rare in every mode:** at most 7 of 55,296 at Leduc d4 (residual q50 0.011, max 0.012), 0–2 elsewhere.
- **Mode 3 (init)** has none at Leduc d4.
- **The other accepted evaluations** are neural accepted or early accepted. Unreached states are solved at the maximum.

**Where the network helps and where it fails.** Late-run (last half) candidate acceptance and gaps:
- **KP3 and KP13.** Acceptance is 0.77–1.0, with median candidate gap 7.7e-4 to 9.4e-3. On KP13 the network's continuation beats the stored one: work 0.013 of always vs 0.031, and deployed 0.43 vs 1.16 milli-units.
- **Leduc.** Acceptance is 0.09–0.44, with median gap 0.02–0.11 BB and q90 0.09–0.97 BB.
  - Second-round states are almost never accepted: e.g. obs 8, 14, 27, 33, 40 and 46 at the round cut, with median gaps 0.04–0.31 BB.
  - At the teacher's contexts the same network passes τ at every round-cut state (S6a). **The failure is distribution shift:** the search evaluates at the alternating current iterate's ranges, not at the converged average's ranges the network was trained on.
- **LD6.** Acceptance is 0.54–0.80, yet nothing is recovered.
  - **The largest boundary subtree, obs 2 at d2 (2,292 of 3,228 rows) and its descendant obs 4 at d4 (1,608 rows), is never accepted** (median gaps 0.39 and 0.25; E-quantal 0.14 at q90).
  - Obs 2 is exactly #71's off-path own-strategy failure state.
  - The accepted states are small subtrees.
- **The value head is almost never usable in search.** Its late-run discrepancy against the candidate's exact typed best responses has median 0.06–0.54 BB in Leduc, 0.01–0.27 in LD6 and 0.066–0.075 in KP13, against τ = 1e-2. Mode 4 accepts almost nothing beyond KP3 (Leduc: 0–171 of 30,720–55,296; KP13 and LD6 d4: 0) and only adds the cost of the check.

**Warm start (mode 3 vs 3a): a negative result in Leduc.**
- Starting the corrective PDCFR+ solve from the network's policy, with fresh regrets, makes Leduc solves slower: work rises by +10% (round), +46% (d2), +6% (d4) and +9% (d5).
- Exploitability is mixed: worse at the round cut and d2 (6.72 vs 5.86 and 5.02 vs 4.63 mBB), about equal at d4 and d5.
- It helps only in KP3 (−21% work). KP13 and LD6 are unchanged.
- The predictive optimizer's first iterate carries the warm policy, but its regrets do not. The warm start therefore perturbs the early iterates rather than shortening the solve.

**Second networks.**
- Leduc phase A (ε 1e-4) recovers +0.21 at the round cut, against +0.15 for E-quantal.
- LD6 E-quantal behaves like E-uniform: the same 363 of 640 acceptances, with a smaller but still rejected gap at obs 4.

**S6b findings.**
- **Neural reconstruction without a cache recovers 57–118% of the reuse advantage in KP and 15–72% in Leduc** (check mode; d2 and d5 at 63–72%), **and none in LD6.** In LD6 the saving sits in one large off-path subtree that the network reconstructs badly and that cannot be skipped without a stored solution.
- **Exploitability is comparable** (check mode against stored and cold):
  - better than both in 4 runs (KP13, Leduc d2 and d5, LD6 d2);
  - between them in 2 (Leduc round, Leduc d4);
  - worse in 4: KP3 +5%, Leduc round with network A +4%, and LD6 d4 +10% with both networks (5.13 vs 4.68 milli-units).
- **The value head and the warm start do not help** under exact acceptance. Mode 3a is the useful mode.

### S6c. Compact deployment: neural reconstruction under the running commitments (`neural_deployment.py`, `s6c/deployment.json`)

**Setting.** For every S6b run, the deployed prefix (the PDCFR+ average of the prefix) is held fixed and the continuation below every boundary state is deployed for both seats. Only the running commitment (Θ(boundary types), 128 B – 3.4 KiB) and the network are needed; the oracle is a diagnostic reference only.

**Deployments:**
- **Oracle** (diagnostic): the materialized average.
- **Gadget, exact**: the S5b max-margin LP under the oracle's exact typed values. This needs the oracle once.
- **Gadget, running**: the same LP under the running bound.
- **Neural**: the network's continuation reconstructed at the deployed (average) boundary ranges, uncorrected.
- **Neural + LP**: the neural continuation for each (state, seat) whose exact typed values meet the running commitment, and the running-bound LP witness for the rest.

All per-type checks are exact post-checks (S5b `Exact`). The certificate is d's exact trunk best response with the running bound.

**Exploitability** (milli-units, Leduc mBB; one row per network and cut, search mode check; all 50 rows in `s6/report.md`):

| Run | Oracle | Gadget exact | Gadget running | Neural | Neural + LP | Certificate | Neural kept / corrected | Neural per-type excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KP3 d1 | 3.72 | 2.15 | 2.15 | 4.14 | 2.15 | 3.89 | 0 / 3 | 7e-4 |
| KP13 d1 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | 0 / 3 | 9e-11 |
| Leduc round | 5.86 | 4.79 | 5.59 | **32.6** | 5.59 | 7.59 | 0 / 30 | 0.02 |
| Leduc d2 | 4.63 | 2.78 | 3.68 | **11.3** | 3.39 | 6.08 | 3 / 13 | 0.009 |
| Leduc d4 | 21.8 | 18.3 | 18.3 | **77.2** | 18.3 | 22.9 | 9 / 39 | 0.05 |
| Leduc d5 | 14.8 | 13.7 | 13.6 | 15.9 | 13.6 | 14.9 | 12 / 24 | 0.07 |
| LD6 d2 | 4.53 | 4.45 | 4.45 | **9.57** | 4.53 | 4.58 | 2 / 8 | 0.005 |
| LD6 d4 (E-uniform) | 5.13 | 5.13 | 5.13 | 6.05 | 5.13 | 5.13 | 7 / 13 | 0.001 |

**Across all 50 deployments:**
- **Uncorrected neural continuations are unsafe.**
  - They exceed the running commitment per type by up to 0.07 (Leduc d5).
  - They are up to 5.8× as exploitable as the oracle: Leduc round 28–39 mBB against 6, and d4 77 against 20.
  - The exceptions are KP13, where they equal or beat the oracle (0.57–1.0×), and LD6 d4, at 1.1–1.2×.
- **Neural + LP is safe by construction and checked.**
  - Excess over the commitment ≤ 2e-12, and exploitability ≤ the certificate in every row.
  - It is within 0.81–1.11× of the pure running-bound gadget.
  - The neural continuation survives the exact check at only 0–13 of 4–54 (state, seat) pairs, so the deployment is mostly the LP.
- **The gadgets reproduce S5b.**
  - The running-bound gadget is ≤ the oracle in all 50 rows. This is measured, not guaranteed; the certificate exceeds the oracle by up to 1.8 milli-units.
  - The exact-value gadget is ≤ the oracle by monotonicity.

**Controls.**
- **Zero range.** (state, seat) pairs with zero entry mass: 1 of 4 (KP), 6 of 54 (Leduc d4), 12 of 48 (Leduc d5). There the rows are uniform and payoff-irrelevant.
- **Tiny range.** One pair below 1e-6 (LD6 d4). The LP is normalized by entry mass, so tiny ranges are as safe as large ones (S5b probe). Every number above is post-checked.
- **Forced-entry deterrence** (best-response-continuation / deviator-forced margins, BB; negative = deterred):
  - **Leduc d5** (obs 50 and 53 are boundary states):
    - Neural uncorrected leaves obs 53 undeterred in all five search modes (+0.031 to +0.054).
    - Neural + LP deters both: obs 50 −0.048 to −0.099, obs 53 −0.049 to −0.116.
  - **LD6 obs 2** (a boundary state at d2):
    - Neural uncorrected breaks it (+0.0008 to +0.0016), which is #71's off-path failure again.
    - Neural + LP and the gadgets deter it (−0.033 to −0.034).
    - At d4, where obs 2 is in the prefix, every deployment deters it (−0.026 to −0.028).
  - **Interior states** (Leduc d2, round and d4, where obs 50 and 53 lie inside a continuation): the gadgets give indifference (0), as in S5b.
    - Neural + LP inherits the neural continuation's margin wherever that continuation passed the root check. At Leduc d2 this leaves obs 53 undeterred: +0.016 (stored search) and +0.034 (check search).
    - Root commitments do not control interior deterrence. The repair of the oracle's broken obs 50 at d4 (+0.04 to +0.07 → 0) comes from the LP, not the network.
- **Value head at the deployed ranges,** against the exact typed best responses to the deployed continuation:
  - KP: mean 0.01–0.04, max 0.31.
  - Leduc round: mean 0.055–0.063, max 0.68.
  - Leduc d4: mean 0.30, max 4.9 BB.
  - **Tiny-range types** (< 1e-6 of the seat's maximum range): Leduc d4/d5 mean 0.48–1.29, max 3.75; LD6 d4 mean 0.04–0.10, max 0.47.
  - Zero-range types do not occur at the average ranges. At the teacher's contexts LD6's zero-range error reaches 0.66 (S6a).
  - **The scalar ranged accuracy of S6a (≈ 6e-4 BB) says nothing about these typed errors,** and no claim is made from it.

**S6c findings.**
- **The compact deployment is complete without the oracle:** the running commitment (≤ 3.4 KiB) plus the frozen network plus a correction LP. Its per-type safety is the exact post-check, and its global guarantee is the running certificate.
- **The network's continuation adds nothing to the deployment's quality here.**
  - It fails the per-type check at most states.
  - Where kept, it is not better than the LP.
  - Where it passes at the root it can still break interior deterrence.
  - Its role is to save search work (S6b), not to replace the commitment LP.

### S6d. Scaling and performance (`neural_scaling.py`, `s6d/scaling.json`)

**Measurement conditions.**
- Wall time is single core, one run at a time (OPENBLAS/OMP and torch at 1 thread), with load average 0.2–0.8 recorded before each batch.
- Full depth means uninterrupted materialized PDCFR+ for the same number of rounds.
- Pinned-root certified loss is #67's security interval of the deployed (oracle) profile. Every mode's deployment replaces the uniform incumbent under the strict rule; LD6 is not attempted.

**Performance** (check mode = the useful neural mode; all modes in `s6/report.md`):

| Run | Full depth: exploit, histories, seconds | Stored: exploit, histories, seconds | Neural check: exploit, histories, seconds (provider share) | Provider per call | Corrective re-search frequency: stored / neural | Pinned certified loss (milli): stored / check |
| --- | --- | --- | --- | --- | --- | --- |
| KP3 d1 | 1e-13, 1.1e5, 0.00 s | 3.56, 6.9e5, 0.01 s | 3.72, 1.9e6, 1.3 s (97%) | 0.6 ms | 0.40 / 0.44 | 2.44 / 3.50 |
| KP13 d1 | 6e-14, 2.9e6, 0.02 s | 1.16, 2.0e7, 0.1 s | **0.43**, 8.5e6, 1.4 s (95%) | 0.7 ms | 0.51 / **0.03** | 1.31 / **0.84** |
| Leduc round | 0.44, 4.0e6, 0.03 s | 6.01, 3.9e8, 2.2 s | 5.86, 4.6e8, 10.2 s (71%) | 3.6 ms | 0.73 / 0.92 | 0.27 / 0.28 |
| Leduc d2 | 0.44, 4.0e6, 0.03 s | 4.91, 4.1e8, 2.3 s | 4.63, 4.5e8, 12.2 s (76%) | 4.6 ms | 0.70 / 0.80 | 0.065 / 0.11 |
| Leduc d4 | 0.44, 4.0e6, 0.03 s | 20.3, 2.2e8, 1.3 s | 21.8, 2.8e8, 8.0 s (77%) | 3.0 ms | 0.52 / 0.80 | 1.30 / 1.43 |
| Leduc d5 | 0.44, 4.0e6, 0.03 s | 14.9, 8.8e7, 0.5 s | 14.8, 1.1e8, 5.5 s (84%) | 2.3 ms | 0.35 / 0.57 | 1.05 / 0.96 |
| LD6 d2 (32 rounds) | 3.09, 2.3e7, 0.14 s | 4.74, 9.4e7, 0.9 s | 4.53, 1.4e9, 12.3 s (12%) | 22 ms | 0.02 / 0.23 | – |
| LD6 d4 | 3.09, 2.3e7, 0.14 s | 4.68, 1.0e8, 0.7 s | 5.13, 1.1e9, 8.8 s (13%) | 18 ms | 0.25 / 0.43 | – |

**Notes on performance.**
- **Neural evaluations.** One provider call per seat update: 2,048 calls (KP, Leduc) or 64 (LD6). Batch size equals the number of boundary states, at most 27. There are 2 (KP) to 10 (LD6 d2) forwards per call, one per subtree depth level, evaluating 3–93 public states per call.
- **Exact acceptance is never relaxed.** The "corrective re-search frequency" is the share of evaluations whose reconstructed or stored continuation failed the exact check: neural 0.03 (KP13) to 0.92 (Leduc round); the value mode is 0.64–1.0.
- **Full depth dominates every depth-limited configuration at these sizes,** at equal rounds:
  - by 4–120× in histories;
  - in exploitability by 10–50× (Leduc) and 1.5–1.7× (LD6), while KP full depth is exact. This was already true in S1–S5. The depth-limited architecture is about memory, not speed, in games this small.

**Memory** (bytes, 8-byte doubles; N rows, P prefix rows, B rows below, max_b rows below the largest boundary state, T boundary types, S states):

| Run | N / P / B / max_b | Full depth 4Nw | Stored, persistent: 4Pw + Bw | Neural, persistent search state: 4Pw + 8(T + 2S) | Network (float64) | Peak transient, neural: one solver 5·max_b·w + reconstruction buffer (batch) + inference workspace |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| KP3 d1 | 12 / 3 / 9 / 6 | 864 | 360 | 344 | 351 KiB | 480 + 240 + 12 KiB |
| KP13 d1 | 52 / 13 / 39 / 26 | 3.7 KiB | 1.5 KiB | 1.4 KiB | 481 KiB | 2.0 + 1.0 + 17 KiB |
| Leduc round | 288 / 18 / 270 / 18 | 29.2 KiB | 8.2 KiB | 2.8 KiB | 822 KiB | 2.1 + 7.0 + 181 KiB |
| Leduc d2 | 288 / 9 / 279 / 114 | 29.2 KiB | 7.5 KiB | 1.4 KiB | 822 KiB | 13.4 + 6.9 + 163 KiB |
| Leduc d4 | 288 / 90 / 198 / 18 | 29.2 KiB | 13.8 KiB | 10.8 KiB | 822 KiB | 2.1 + 5.9 + 163 KiB |
| LD6 d2 | 3,240 / 12 / 3,228 / 2,292 | 633 KiB | 154 KiB | **2.9 KiB** | 2.6 MiB | 537 + 152 KiB + 1.2 MiB |
| LD6 d4 | 3,240 / 132 / 3,108 / 1,608 | 633 KiB | 172 KiB | 29 KiB | 2.6 MiB | 377 + 149 KiB + 1.2 MiB |

The implementation keeps every solver allocated (34 KiB Leduc, 755–759 KiB LD6; S5c). The minimal versions above are accounted from measured row counts.

**Labels.**
- **Persistent search state: asymptotic in principle, constant-factor here.**
  - The neural modes keep only the prefix and the running commitment, Θ(P + T), against Θ(P + B) for the stored continuation and Θ(N) for full depth: 2.9 KiB against 154 KiB and 633 KiB on LD6 d2 (53× and 218×).
  - This is the first S-stage configuration that keeps the S4-style corrective search with no Θ(rows below) persistent state.
  - But peak transient memory still contains one boundary solver, Θ(max_b): 537 KiB on LD6 d2, where one subtree holds 71% of the rows below. So **peak** memory is only a constant factor below full depth for the search part.
- **The reconstruction buffer is constant-factor.** As implemented it holds every subtree of one batch, Θ(B) transient; one state at a time is Θ(max_b), at the cost of more provider calls.
- **The network is not constant in game size.**
  - Its embedding grows with the public-feature vocabulary (256 per token).
  - Its policy and value heads grow with T·A: LD6's policy head alone is 64 × 2,592.
  - Its strategic input grows with T² in the dense-joint KP and Leduc networks.
  - Parameters are 44,888 (KP3), 61,608 (KP13), 105,182 (Leduc) and 342,784 (LD6), which is **28× (Leduc) and 4.2× (LD6) the full-depth strategic tables** (and 130–420× in KP).
  - The inference workspace of the widest forward is 12 KiB – 1.2 MiB.
  - Network bytes would be a game-size constant only for an architecture whose vocabulary and type and action dimensions are fixed. These are not, so here the network is the largest memory item in every game.
- **Error at rare and zero-range types.**
  - At the teacher's contexts: LD6 zero-range value error up to 0.66 (S6a).
  - At the deployed ranges: tiny-range types up to 3.75 BB in Leduc and 0.47 in LD6 (S6c).
  - In search, the largest LD6 subtree (obs 2 / obs 4) is never accepted (S6b).
  - The ranged scalar accuracy (6e-4 BB in Leduc at teacher contexts) does not bound any of these.

### S6 conclusion

- **The neural depth-first architecture is complete and checked.**
  - A frozen three-headed NNUE serves the S1 contract and reconstructs continuations on demand with no cache. It is checked bitwise or to 1e-15 against its training path, and to 4e-16 against the procedural targets in native units.
  - The S4 exact acceptance and correction, the S5 running commitments and an exact LP correction are kept.
  - Never-accept limits, no-cache identity and resume parity are tested.
- **The network replaces the stored continuation for search work only where its training contexts match the search's.**
  - It recovers 57–118% of the reuse advantage in KP, 15–72% in Leduc, and 0–9% in LD6.
  - In LD6 the saving lies in the off-path obs 2 subtree that #71's network reconstructs badly.
  - Warm starts and the value head do not help under exact acceptance.
- **For deployment the network adds nothing over the commitment LP.** Uncorrected it is unsafe: up to 5.8× the oracle's exploitability, with broken deterrence at Leduc obs 53 (d5) and LD6 obs 2 (d2).
- **Memory.** Persistent search state falls to Θ(P + T) (an asymptotic change, 53× below the stored continuation on LD6 d2). Peak memory is still Θ(max_b) for one solver, and the network itself (0.35–2.6 MiB, growing with vocabulary, types and actions) exceeds the full-depth tables of every game studied. **No end-to-end memory saving is realized at these sizes.**

## S7: search-conditioned NNUE learning

S7 is on branch `claude/native-search-s7`, created from S6 (8329b13). Results are in `results/native-search/s7/` (`report.md`, `s7a/`, `s7b/`, `s7c/`, `s7d/`, `s7e/`; S7f's evaluations are in `s7b/eval-*.json`).

**Fixed constraints.** PDCFR+ (α 2.3, β 0, γ 5, alternating) is unchanged and is the optimizer control. There is no D2-guided deepening, no native inference and no architecture change.

**Motivation (S6).** The equilibrium-trained networks are accurate at their teacher's contexts but are queried by the search at the moving outer iterate's ranges. S7 changes only the data distribution and measures what that buys.

The dataset, target semantics, checkpoint format and evaluator interface are specified for reuse by other optimizers in [`docs/search-conditioned-nnue.md`](search-conditioned-nnue.md). That page also says which parts are PDCFR+-specific (the trajectories) and which are optimizer-agnostic (formats, targets, training and evaluator code).

### S7a. Search-context dataset (`search_contexts.py`, `s7a/<game>-<cut>.npz`)

**Contexts.** A context is (cut, boundary state, raw entry ranges of both seats). Cuts are Leduc round/d2/d4/d5 and LD6 d2/d4, with S6b's fixed rule (τ = 1e-2) and budgets.

| Source | What | Split |
| --- | --- | --- |
| search | outer-iterate ranges at every boundary state and seat update (Leduc: 22 rounds on a fixed grid of 1–1,024; LD6: all 32) | by trajectory seed |
| rejected | the subset from neural-check trajectories (S6 frozen network) where the candidate failed the exact check, with its gap | by seed |
| rare-tiny / rare-zero | one positive type of one seat set to 1e-6 × max, or 0 (every 4th context) | as source |
| forced | the deviator's range set to 1 for every type at Leduc obs 50/53 (d5), LD6 obs 2 (d2) and its descendant obs 4 (d4) | as source |
| equilibrium | ranges of the full-depth reference equilibrium at every boundary state | train |
| perturbed / dirichlet | held-out ranges × exp(N(0, 1)) per type; Dirichlet(1) ranges | test |

**Trajectories.**
- Seed 0 is S6's uniform-start benchmark trajectory, in both stored and check modes. It is never trained on, and it is reported as `benchmark` (S6's acceptance-test contexts).
- Seeds 1–4 start PDCFR+ from a random current policy (Dirichlet(1) rows): train is seeds 1 (stored) and 2 (check); held-out is seeds 3 (stored) and 4 (check).
- **Coinciding inputs.** Some inputs coincide exactly across splits: 17 of 26,529 Leduc contexts, and 28 (LD6 d4) and 271 (LD6 d2) of the LD6 contexts. They are excluded from every evaluation (tested).
  - In Leduc these are degenerate ranges reached by different trajectories.
  - In LD6 d2, 248 of the 271 are forced obs-2 copies whose ranges equal the prior (every type 1 for both seats).
  - As a result, held-out forced entry at LD6 obs 2 is mostly not evaluable.

**Targets.**
- Fresh nested PDCFR+ at the context's ranges, run until the exact conditional saddle gap is ≤ 1e-5 (every 32 iterations, at most 8,192).
- Stored per context:
  - the residual gap and iteration count;
  - the target continuation (float32);
  - typed best-response and on-policy conditional values (rule units);
  - masses.
- Semantics are in `docs/search-conditioned-nnue.md`.

**Dataset** (per-cut and per-kind tables in `s7/report.md`):

| Game, cut | Contexts | train / held-out / test / benchmark | Rejected by the S6 network (of checked) | Target residual gap q50 / max | Unreached (gap undefined; run to the cap) | Reached, at the iteration cap | LD6 obs 2/4 | File | Generation |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Leduc round | 5,287 | 1,647 / 1,648 / 330 / 1,662 | 1,853 / 1,980 | 7.8e-6 / 3.5e-4 | 108 | 367 | – | 1.4 MB | 68 s |
| Leduc d2 | 2,824 | 880 / 880 / 176 / 888 | 935 / 1,056 | 8.0e-6 / 1.9e-4 | 31 | 194 | – | 1.0 MB | 93 s |
| Leduc d4 | 9,457 | 2,942 / 2,950 / 594 / 2,971 | 2,959 / 3,564 | 9.4e-7 / 5.3e-4 | 1,085 | 191 | – | 1.5 MB | 50 s |
| Leduc d5 | 8,961 | 2,804 / 2,799 / 528 / 2,830 | 2,052 / 3,168 | 2.8e-8 / 1.1e-4 | 890 | 89 | – | 1.1 MB | 25 s |
| LD6 d2 | 2,941 | 924 / 926 / 160 / 931 | 228 / 960 | 2.9e-6 / 1.6e-5 | 67 | 1 | 896 | 1.8 MB | 6,309 s |
| LD6 d4 | 5,310 | 1,657 / 1,660 / 320 / 1,673 | 831 / 1,920 | 3.5e-9 / 1.0e-5 | 1,503 | 0 | 833 | 1.6 MB | 4,692 s |

**Notes on the targets.**
- **Residual gaps.** Targets reach the stated 1e-5 residual except where they stop at the cap. Those are recorded and are at most 5.3e-4, 19× below τ.
- **Unreached contexts** (zero joint mass) have an undefined gap, so their solve always runs to the cap. Their continuations still price zero-range types. They dominate LD6's generation time: 1,503 LD6 d4 contexts at 8,192 iterations.
- **Size.** The dataset is 8.1 MB compressed in total, with policies in float32.
- **Rejection rate of the S6 network.** It rejects 88–94% of the checked Leduc search contexts at the round, d2 and d4 cuts, and 65% at d5. On LD6 it rejects 24% (d2) and 43% (d4), including every checked obs-4 context.

**S7a findings.**
- **The search contexts exist in quantity and are cheap to label** in Leduc, but cost 1.3–1.8 hours per LD6 cut.
- **The S6 network fails at most of them.**
- **Ranges are seldom degenerate,** except forced entry at LD6 obs 2, which often equals the prior.

### S7b. Controlled retraining (`search_training.py`, `search_evaluation.py`, `s7b/`)

**Setup.**
- **Architecture and recipe.** Unchanged three-headed NNUE: dense joint input for Leduc, factorized for LD6. The #64/#71 recipe: persistent Adam, fits of 64 full-network plus 64 sparse embedding steps, cosine schedule, lr = 1e-3 (1 + R/16)^−½.
- **Bases.** Every arm starts from the frozen phase-E checkpoint of its seed: Leduc E-quantal configuration 4, LD6 E-uniform, seeds 0 and 42.
- **Matched compute.** Every arm gets the same Adam steps × rows per step:
  - Leduc: 128 fits × 128 steps × 512 rows = 8.4M row-steps.
  - LD6: 32 fits × 128 steps × 256 rows = 1.05M row-steps.
  - A fresh batch is drawn every step. The lr schedule starts at R = 0 (lr 1e-3; after the last fit 8.6e-5 Leduc, 1.7e-4 LD6).
- **Arms** (fixed in advance):
  1. **eq**: the original distribution. The reference equilibrium's contexts at every public state, with each network's own perturbation and phase-E conventions.
  2. **search**: rows of the S7a train-split contexts. Every public state of the context's subtree, at ranges propagated by the exact target; policy targets everywhere and on-policy value targets at the boundary.
  3. **mixed**: half and half.
  4. **weighted**: mixed, with search rows drawn with weight (1 + 3·[rare or forced]) (1 + [rejected]) (rows_below / mean)^½.

**Measures** (held-out by trajectory; S6's benchmark contexts reported separately):
- Exact conditional gap of the network's reconstructed continuation, and its acceptance at τ = 1e-2.
- Work-weighted acceptance: the share of the cold fixed-rule corrective work that the accepted contexts would save.
- Per-type value error by own-range class.
- #64/#71's teacher-conditioned, own-strategy and learned-belief exploitability.

**Leduc results** (seeds 0 / 42; acceptance = share of contexts whose reconstructed continuation passes; work = share of cold corrective work saved):

| Arm | Equilibrium play, mBB: teacher / own / learned | Held-out acceptance (work-weighted) | S6 benchmark contexts | Held-out gap q50 (BB) | Value error vs exact, regular / zero-range types (BB, mean) |
| --- | --- | --- | --- | --- | --- |
| original (frozen) | 0.22 / 0.24 / 0.21 · 0.19 / 0.21 / 0.18 | 0.169 (0.027) · 0.176 (0.038) | 0.169 (0.062) · 0.173 (0.046) | 0.32 | 0.82 / 1.52 |
| eq | 0.56 / 0.55 / 0.57 · 0.26 / 0.30 / 0.25 | 0.168 (0.030) · 0.170 (0.047) | 0.178 (0.067) · 0.178 (0.060) | 0.34 · 0.31 | 0.81 / 1.51 |
| search | 188 / 197 / 348 · 206 / 170 / 344 | 0.016 (0.001) · 0.004 (0.000) | 0.012 · 0.004 | 0.25 | 0.59 / 1.10 |
| mixed | 56 / 47 / 47 · 54 / 44 / 50 | 0.019 (0.002) · 0.014 (0.001) | 0.012 · 0.009 | 0.26 | 0.67 / 1.22 |
| weighted | 62 / 54 / 54 · 73 / 78 / 68 | 0.024 (0.002) · 0.020 (0.002) | 0.017 · 0.015 | 0.26 | 0.67 / 1.24 |
| mixed, consistent-selection targets | 44 / 45 / 39 · 48 / 45 / 43 | 0.020 (0.002) · 0.020 (0.002) | 0.015 · 0.017 | 0.26 | 0.65 / 1.23 |
| mixed, BR value targets (S7f) | 55 / 47 / 45 · 55 / 46 / 51 | 0.019 (0.002) · 0.014 (0.001) | 0.014 · 0.009 | 0.26 · 0.27 | 0.66 / 1.21 |

**Leduc findings.**
- **Search-context training lowers acceptance by about 10×** (0.17 → 0.02) on training, held-out, test and S6 benchmark contexts alike. The work-weighted acceptance falls from 0.03–0.06 to 0.002.
- **It degrades equilibrium play by two orders of magnitude**: 45–80 mBB mixed, 170–350 mBB search-only, against 0.2 mBB.
- **The equilibrium-only arm keeps both** (0.26–0.57 mBB, acceptance 0.17). Rare-type weighting, consistent-selection targets and BR value targets change nothing.
- **First recipe** (Leduc, 64 fits, one batch per fit, lr 1e-4 → 7.7e-5, i.e. R = 1,584 + 17 × fit): the same collapse, archived in `s7b/recipe-v1/`.

**Diagnosis** (`selection_diagnostic.py`, `s7b/selection-leduc.json`, `s7b/memorize-leduc.json`).
- **Imitation improves but acceptance does not.** The imitation loss falls 5–8× and generalizes (train = held-out):
  - boundary rows 1.42 → 0.29 nats;
  - rows 1–3 levels deeper 0.7–1.0 → 0.12–0.14.

  The held-out median gap even falls (0.32 → 0.26 BB), yet acceptance collapses. A smaller average KL to the solver's target buys no exact-gap acceptance: τ requires every reached row of the continuation to be accurate.
- **Memorization.** 40 contexts fitted to KL 0.007 nats still give a median gap of 0.20 BB at those very contexts, and 7.5% acceptance. Fitting only their boundary rows (KL 0.0014) gives 0.47 BB.
- **Not target discontinuity.** Nearby contexts (ranges within TV 0.02) have targets within TV 0.024 on average (q90 0.043). Consistent-selection targets, warm-started from the reference equilibrium, are equally continuous and train no better.
- **Why the frozen network passes 17%.** It is accepted almost only in late, near-equilibrium contexts, where its own equilibrium family applies (S6). Imitation replaces that family by an average over the solver's per-context selections and loses those acceptances.

**LD6 results** (seeds 0 / 42; units ±1 per game, milli-units for play):

| Arm | Equilibrium play: teacher / own / learned | Held-out acceptance (work-weighted) | Benchmark | Held-out gap q50 | Value error, regular / tiny / zero types | Held-out obs 2 / obs 4 acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| original | 0.144 / 0.144 / 0.146 · 0.144 / 0.144 / 0.143 | 0.506 (0.020) · 0.494 (0.021) | 0.467 · 0.455 | 0.0035 · 0.015 | 0.157 / 0.134 / 0.160 | 0 / 0 |
| eq | 12.9 / 12.2 / 11.3 · 12.1 / 13.7 / 8.7 | 0.181 (0.000) · 0.322 (0.007) | 0.159 · 0.325 | 0.11 · 0.12 | 0.30 / 0.17 / 0.34 | 0 / 0 |
| search (seed 0) | 167 / 177 / 173 | 0.415 (**0.036**) | 0.380 | 0.012 | **0.047** / 0.112 / 0.051 | 0 / 0 |
| mixed | 14.2 / 14.3 / 12.9 · 17.9 / 15.6 / 11.9 | 0.234 (0.009) · 0.237 (0.001) | 0.212 · 0.194 | 0.022 · 0.038 | 0.070 / 0.125 / 0.072 | 0 / 0 |
| weighted | 11.3 / 9.3 / 9.1 · 25.8 / 21.7 / 20.8 | 0.225 (0.004) · 0.325 (0.009) | 0.188 · 0.290 | 0.029 · 0.038 | 0.071 / 0.133 / 0.081 | 0 / 0 |
| mixed, BR values | 14.4 / 14.5 / 13.1 · 17.9 / 15.6 / 11.9 | 0.231 (0.008) · 0.237 (0.001) | 0.214 · 0.203 | 0.022 · 0.038 | 0.070 / 0.125 / 0.072 | 0 / 0 |

**LD6 findings.**
- **The context-weighted acceptance falls** (0.50 → 0.18–0.42), but the search-only arm raises the work-weighted acceptance from 0.020 to 0.036. That is its only gain, and it costs 1,200× worse equilibrium play (0.14 → 170 milli).
- **No network is ever accepted at obs 2 or obs 4**, the subtrees that carry LD6's corrective work. The work-weighted acceptance stays below 4% everywhere.
- **The value head does improve on search contexts:** the regular-type error halves (0.157 → 0.070) and the zero-range error halves (0.160 → 0.072).
- **Even the eq arm degrades LD6 play** (0.14 → 9–14 milli). It retrains on the reference equilibrium at lr 1e-3, its belief loss rises to 0.06–0.11, and play is measured at the checkpoint's own teacher contexts, which no longer match.

**S7b conclusion.**
- **Changing the data distribution alone does not make the frozen architecture's reconstructions acceptable at search contexts.** This holds within the fixed architecture, recipe family and matched compute.
- **Search-context training trades equilibrium play** (two to three orders of magnitude worse) for better values and lower average imitation loss. It does not deliver exact-gap acceptance, the quantity that saves corrective work.
- **This is a negative result for S7's premise as tested here.** It is retained, together with its diagnosis: average imitation is the wrong objective for exact acceptance.

**Compute and storage.**
- Training: about 200 s per Leduc arm and 270–390 s per LD6 arm, single-threaded, up to three in parallel.
- Checkpoints: state dicts only, float64, gzip. 0.80 MB (Leduc) and 2.6 MB (LD6) each; 21 checkpoints, 33.3 MB (31.8 MiB).
- The first recipe's checkpoints were deleted; their logs and evaluations are kept.

### S7c. S6b benchmarks with the S7 networks (`s7_repeat.py`, `s7c/`)

**Setting.**
- The same S6b configurations (uniform start), fixed rule and τ = 1e-2. Exact checks and tolerances are unchanged.
- The stored, cold and always-solve references are S6b's, which are network-independent.
- Only the frozen network changes.
- With the original networks the runs reproduce S6b exactly: e.g. Leduc d2 check 4.626 milli, recovered +0.72, as in S6b.

**Leduc, check mode** (histories ÷ cold; "recovered" = the share of the stored-continuation saving recovered without any stored continuation):

| Network | round | d2 | d4 | d5 |
| --- | --- | --- | --- | --- |
| original, seed 0 | 0.97 (+0.15) | 0.83 (+0.72) | 0.94 (+0.21) | 0.78 (+0.63) |
| original, seed 42 | 0.97 (+0.17) | 0.93 (+0.31) | 0.93 (+0.24) | 0.78 (+0.63) |
| eq, seed 0 | 0.97 (+0.17) | 0.88 (+0.51) | 0.95 (+0.18) | 0.77 (+0.64) |
| mixed, seed 0 / 42 | 1.02 (−0.08) · 1.02 (−0.08) | 1.01 (−0.06) · 1.01 (−0.06) | 1.01 (−0.02) · 1.02 (−0.09) | 1.02 (−0.07) · 0.99 (+0.03) |
| weighted, seed 0 | 1.02 (−0.08) | 1.01 (−0.06) | 1.01 (−0.04) | 1.02 (−0.05) |
| mixed, BR values, seed 0 | 1.02 (−0.08) | 1.01 (−0.06) | 1.01 (−0.05) | 1.00 (−0.01) |

**Leduc observations.**
- **The search-trained networks accept almost nothing.** Their acceptance is 0–4% in the last half of the run, against 9–44% for the original networks, so they recover none of the stored-continuation advantage.
- **Exhaustion and value mode.** Exhausted continuations stay rare: at most 14 of 55,296, with residual ≤ 0.015. Value mode is never usable with any network.
- **Compact deployment (S6c checks).** Every deployment is post-checked: neural + LP excess ≤ 4e-14 and below the certificate. The uncorrected neural continuation of the search-trained networks is more exploitable than the original's at the deployed ranges: Leduc d2 44–53 mBB against 11.

**LD6** (histories ÷ S6 cold, with recovered shares; S6 stored is 0.06 (d2) and 0.09 (d4) of cold):

| Network | d2 check | d2 values (with warm start) | d4 check | d4 values |
| --- | --- | --- | --- | --- |
| original, seed 0 | 0.91 (+0.09) | 1.11 (−0.12) | 1.00 (+0.00) | 1.08 (−0.09) |
| original, seed 42 | 0.90 (+0.11) | 1.13 (−0.14) | 1.01 (−0.02) | 1.03 (−0.03) |
| eq, seed 0 | 1.02 (−0.02) | 0.90 (+0.10) | 1.04 (−0.04) | 1.00 (−0.00) |
| mixed, seed 0 | 0.94 (+0.06) | **0.80 (+0.21)** | 1.03 (−0.04) | 1.09 (−0.10) |
| weighted, seed 0 | 0.94 (+0.06) | 0.91 (+0.10) | 1.04 (−0.04) | 1.09 (−0.10) |
| mixed, BR values, seed 0 | 0.95 (+0.05) | 0.82 (+0.19) | 1.03 (−0.04) | 1.09 (−0.10) |
| search, seed 0 | 0.90 (+0.11) | 1.09 (−0.10; 57 exhausted) | 1.02 (−0.02) | **0.81 (+0.21)** |

**LD6 observations.**
- **Check mode never recovers more than +0.11 with any network**, because obs 2 and obs 4 are never accepted.
- **The gains come from the warm start, not from acceptance.** Value mode also warm-starts the corrective solve from the network's policy (S6 "init"), and almost no value is ever accepted (0–2 of 320–640). With the search-trained networks this warm start does recover work:
  - +0.21 with mixed at d2, and +0.21 with search at d4;
  - the original network's warm start costs work instead (−0.09 to −0.14).

  The search-trained policies are closer to the corrective solution even when they are not accepted. S7e separates this effect.
- **Exhaustion.** A few corrective solves exhaust their budget (up to 57 at LD6 d2 with the search network, residual ≤ 0.015). They are recorded and used, as under the S4 rule.
- **Compact deployment** (neural + LP, running commitments) stays exactly safe: excess ≤ 2e-12 and below the certificate in every run. The uncorrected neural continuation at LD6 d4 improves from 6.05 to 4.85–4.90 milli with the trained networks, against an oracle of 4.69–4.75.

**S7c finding.**
- **The primary target is not met.** No S7 network recovers the stored-continuation work advantage without full continuation tables.
- **Exact acceptance at the expensive LD6 states stays at zero.**
- **The only positive effect is indirect:** policies trained on search contexts are better warm starts for the corrective solve (LD6 +0.21; Leduc k = 4 compatible start, S7e). That is 21% of the reuse advantage at best, against S4's stored continuation.

### S7d. Recursive correction feasibility (`window.hpp`, `ns.window_correct`, `window_correction.py`, `s7d/window-*.json`)

**Prototype: a window corrector (`WindowSolver<R, M>`).**
- **Forest.** Rooted at the boundary state's hidden histories, with entry ranges per root type. It is cut at an inner horizon k public decision levels below the boundary.
- **Solve.** Unchanged PDCFR+ runs on the window rows. The inner boundary is valued at every seat update by the network's value head at the window's current ranges: one batched provider call, the S1 contract.
- **Below the window.** The network reconstructs the continuation at the inner ranges of the window's average policy.
- **Acceptance stays exact.** The composed continuation is accepted only by the exact typed best-response check over the full subtree (`Local.check`).
- **Budget.** Restarts with doubled budgets (n0, 2·n0, …, maximum) until accepted, at most twice the final budget's work.
- **Reference.** The exact full-subtree corrective solve of S3–S6.
- **Interfaces for S8.** The forest gains a `root_type` per boundary type, so nested forests can carry entry ranges. `WindowSolver` takes a horizon and a provider and exposes its policy and its inner states with their ranges.
- **Exactness limit (tested).** With no inner cut (`inner = 'full'`), the window solve equals the exact corrective solve bitwise (Leduc and LD6).

**Results** (held-out contexts whose network candidate fails; inner horizon k levels below the boundary; histories include the window solves and every exact check):

| Game, state | Network | Inner horizon | Exact accepted | Window accepted | Window gap q50 | Window ÷ exact histories |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Leduc d2 (all states) | original · mixed | +2 | 1.00 | 0.13 · 0.00 | 0.97 · 0.057 | 5.5 · 6.3 |
| Leduc d2 | original · mixed | +3 | 1.00 | 0.25 · **0.42** | 0.11 · 0.038 | 3.7 · 3.3 |
| Leduc round | original · mixed | +2 | 1.00 | 0.00 · 0.00 | 0.61 · 0.39 | 4.2 |
| LD6 obs 2 (d2) | original · mixed | +2 / +3 | 1.00 | **0.00** | 0.04–0.13 | 0.12–0.13 |
| LD6 obs 4 (d4) | original · mixed | +2 / +3 | 1.00 | **0.00** | 0.06–0.13 | 0.18–0.24 |

**Storage, kept separate** (bytes, largest case; float64; procedural topology excluded on both sides):

| Item | Leduc d2 (+3) | LD6 obs 2 (+2) | LD6 obs 4 (+2) |
| --- | ---: | ---: | ---: |
| Persistent strategic storage | 0 (both correctors are transient per evaluation) | 0 | 0 |
| Exact corrector: 4 PDCFR+ tables + policy + q + weights of the full subtree | 18.7 KiB | 752 KiB | 528 KiB |
| Window corrector: tables + scratch of the window | 10.8 KiB | 25.0 KiB | 61.8 KiB |
| Reconstruction buffer + composed continuation (full subtree) | 4.4 KiB | 213 KiB | 148 KiB |
| Exact check accumulators (full subtree) | 2.7 KiB | 107 KiB | 75 KiB |
| Inference workspace (largest forward) | 72.5 KiB | 595 KiB | 357 KiB |
| Network parameters | 822 KiB | 2.6 MiB | 2.6 MiB |

**S7d findings.**
- **The window corrector cuts the allocated solver storage by 1.7–30×** (LD6 obs 2: 25 KiB against 752 KiB). It cuts the solve's history work by 4–8× on LD6 (0.12–0.24 of the exact correction, including the exact checks).
- **No LD6 window correction is accepted** (median gap 0.04–0.13 against τ = 1e-2). The network's typed values at the inner boundary are the binding error, the S6/S7b value-head error at search ranges.
- **In Leduc** the windows cost 3–6× the exact work: restarts plus a full exact check per attempt. They are accepted in 13–42% of the cases at +3 and never at the round cut.
- **No bounded-memory claim is made.**
  - Total accounting does not support it. Accepting a window requires the exact check over the full subtree, and both the composed continuation and the check's accumulators are Θ(rows of the subtree).
  - Summed without the network, the window path's peak (window + buffers + workspace) is 940 KiB against 752 KiB for the exact corrector on LD6 obs 2. Without the inference workspace it is 345 KiB, a 2.2× constant factor.
  - The network itself (2.6 MiB) exceeds both.
- **What a bounded-memory version would need** (left to S8): a streaming exact check that evaluates the composed continuation public state by public state, keeping only the path, and generates the network's continuation on the fly.

### S7e. Optimizer-compatible warm starts (`warm_starts.py`, `s7e/warm-*.json`, `s7c/*-warm.json`)

**Setting.**
- PDCFR+ is unchanged. Only the initial state of the fresh corrective nested solve differs.
- **Offline.** Held-out S7a contexts where the network's candidate π fails the exact check (initial gap > τ). The corrective solve uses the S4 fixed rule: checks at n0, 2·n0, … up to 256 iterations (LD6: n0 = 4, at most 32), τ = 1e-2.
- **Variants.** Each solve starts from one of five states:
  - cold;
  - policy (S6 "init"): current = π;
  - compat-k, k = 1, 4, 16: current = π, regrets k·G(I)·π(·|I) and the iteration clock offset by k. G(I) is the L1 instantaneous regret of row I under π at the context's ranges.
- **Why the clock offset.** At clock 0 the PDCFR+ discount is d(0) = 0, so any initial regret is erased by the first update.
- **Separating the two qualities.** The initial gap measures equilibrium-policy accuracy. The work to acceptance (nested history visits, including compat's extra typed pass per seat) measures optimizer-state quality. To separate them, π also comes from a controlled source: the exact target continuation mixed with uniform (λ = 0.02, 0.1).
- **In search** (`s7_repeat.py --modes init,compat4,compat16 --suffix=-warm`): the S6b configurations with the network's candidate as the warm start of every corrective solve (`adaptive` keys `regret_scale`, `clock`), at the same τ.

**Initialization conditions.**

| Variant | Initial current | Regrets | Innovation | Average | Clock | Nonnegative regrets | Zero initial average | Discount-clock consistency | Covered by the PDCFR+ convergence analysis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold | uniform | 0 | 0 | 0 | 0 (t = 1, 2, …) | yes | yes | yes | yes (the standard fresh start) |
| policy (S6 init) | π | 0 | 0 | 0 | 0 | yes | yes | yes | Formally yes: it is cold with a different first iterate, which the bound does not depend on. Its regrets carry no information about π, so π is forgotten after one update. |
| compat-k | π | k·G(I)·π(·\|I) | 0 | 0 | k (t = k + 1, …) | yes | yes | **no**: the regrets claim k iterations of history that never happened, and the discounts d(k), d(k + 1), … weight a fabricated sum | **no**: the bound assumes regrets accumulated by the solver's own iterations from zero at t = 1. No guarantee is claimed; the exact acceptance check is the only safeguard. |
| learned regret or innovation | – | – | – | – | – | – | – | – | **Not done.** Regret and innovation are trajectory- and clock-dependent optimizer state, not functions of (public state, ranges). The S7a targets store only converged averages and values. A head predicting that state would need targets from snapshots of nested solves at stated clocks: a new dataset and architecture, outside S7's constraints. Compat-k is the cheapest optimizer-consistent construction from the existing policy head. |

**The never-accept limit is kept and tested** (`test_s7`): with tolerance 0, every warm-started solve, offline (policy and compat-16) and in search (compat-16), runs to its maximum and nothing is accepted. A warm start never changes how a result is accepted or used, and with `regret_scale` 0 and `clock` 0 the search reproduces S6's policy init bitwise.

**Offline results** (work relative to cold, summed over contexts; solves that end exhausted, i.e. gap > τ at the maximum, in brackets; cold is never exhausted):

| Game, cut | Initial policy | Contexts | Initial gap q50 | Policy only (S6) | Compat k = 1 | k = 4 | k = 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leduc (4 cuts) | original network | 240 | 0.31 BB (q90 2.0) | 1.03 | 1.08 | 1.15 (3) | **1.96 (27)** |
| Leduc | mixed network | 240 | 0.17 BB (q90 0.72) | 1.18 | 1.17 | **0.92** | 1.20 (4) |
| Leduc | target + 2% uniform | 240 | 0.031 BB | 1.16 | 1.16 | 1.05 | **0.84** |
| Leduc | target + 10% uniform | 240 | 0.17 BB | 1.13 | 1.07 | 0.94 | **0.74** |
| LD6 d2 (obs 2) | original network | 60 | 0.39 | 1.08 | **0.66 (3)** | 0.99 (14) | 1.12 (58) |
| LD6 d2 | target + 2% uniform | 60 | 0.023 | 1.10 (**46**) | 0.75 | 0.48 | **0.46** |
| LD6 d2 | target + 10% uniform | 60 | 0.12 | 1.10 (1) | 0.77 (10) | 0.49 | **0.35** |
| LD6 d4 (obs 4) | original network | 60 | 0.19 | 0.98 | 0.74 | 0.70 | **0.65** |
| LD6 d4 | target + 2% uniform | 60 | 0.012 | 1.00 | 0.87 | 0.71 | **0.23** |
| LD6 d4 | target + 10% uniform | 60 | 0.062 | 1.00 | 0.87 | 0.71 | **0.23** |

**In search** (S6b configurations, seed 0; histories ÷ S6 cold; the share of S6's stored-continuation advantage recovered in brackets, as in S7c; deployed exploitability in milli; S6 cold deploys LD6 4.74 / 4.68, Leduc 5.84 / 5.75 / 21.9 / 16.5):

| Game, cut | Network | Check (cold correction) | Policy init (S6) | Compat k = 4 | Compat k = 16 |
| --- | --- | --- | --- | --- | --- |
| LD6 d2 | original | 0.91 (+0.09) | 1.02 | 0.85 (+0.16) | 1.05; **69 exhausted, 18.3 milli** |
| LD6 d2 | mixed | 0.94 (+0.06) | 0.71 (+0.31) | **0.59 (+0.44)**; deploys **7.86 milli** | 0.64 (+0.39); 6 exhausted |
| LD6 d4 | original | 1.00 | 1.00 | 0.73 (+0.30) | 0.58 (+0.46) |
| LD6 d4 | mixed | 1.03 | 1.08 | 0.78 (+0.24) | **0.36 (+0.70)**; 4.93 milli |
| Leduc round / d2 / d4 / d5 | original | 0.97 / 0.83 / 0.94 / 0.78 | 1.07 / 1.21 / 1.00 / 0.85 | 0.99 / 1.07 / 1.04 / 0.93 | 1.40 / 1.22 / 1.98 / 1.87; 2,214 / 351 / 3,597 / 1,357 exhausted |
| Leduc round / d2 / d4 / d5 | mixed | 1.02 / 1.01 / 1.01 / 1.03 | 1.08 / 1.14 / 1.11 / 1.08 | **0.86 / 0.94 / 0.90** / 1.04 | 1.00 / 0.96 / 1.39 / 1.51; 43 / 57 / 390 / 173 exhausted |

Every row is exact under the same rule: each evaluation is accepted at τ or, at the maximum, used and counted as exhausted (S5-0 semantics), exactly as in S4–S6.

**S7e findings.**
- **Policy-only warm starts (S6 init) do not help offline** (Leduc 1.03–1.21×, LD6 0.98–1.10×).
  - The policy is forgotten after one update: d(0) = 0 erases the regrets and the next current policy is rebuilt from π's own instantaneous regrets.
  - From a near-exact π this can be **worse than cold**. At LD6 d2 with target + 2% uniform, 46 of 60 policy-only solves exhaust 32 iterations that cold accepts: π's instantaneous regrets are near zero, so the second iterate follows their noise.
  - The in-search exception (LD6 d2 mixed, 0.71) is one configuration of eight.
- **Compatible regrets (compat-k) make π persist** (p ∝ k·G·π ∝ π). The saving grows with π's accuracy and with k:
  - from target + 10% uniform: Leduc 0.74, LD6 0.35 (d2) and 0.23 (d4) at k = 16;
  - from the networks' own candidates: best k = 4 in Leduc (mixed, 0.92), k = 1 at LD6 d2 (0.66) and k = 16 at LD6 d4 (0.65).
- **The scale must match π's accuracy.** A strong prior on an inaccurate π is the worst case:
  - offline, the original Leduc network with k = 16 needs 1.96× the work, with 11% exhausted, and LD6 d2 network k = 16 exhausts 58 of 60 solves;
  - in search, k = 16 exhausts thousands of Leduc evaluations, and 69 at LD6 d2 with the original network, where the deployed exploitability rises to 18.3 milli.
- **Equilibrium-policy accuracy and optimizer-state quality are different things.** Lower initial gaps do not imply less work, and they move in opposite directions under k when π is inaccurate.
- **Primary S7c target, partly met through S7e.** With the search-trained (mixed) LD6 network, compat warm starts cut the corrective work to **0.36× (d4, k = 16)** and **0.59× (d2, k = 4)** of cold. That recovers **70% and 44% of S6's stored-continuation advantage** (S6 stored: 0.09 / 0.06 of cold), against at most +0.21 in S7c (values mode) and +0.11 in check mode. This combines S7b's training (the mixed network) with S7e's optimizer state: with the original network the best is 0.58 (d4, +0.46).
- **Caveat.**
  - At LD6 d2 mixed k = 4, every evaluation is accepted at τ, but the deployed exploitability after 32 outer rounds is 7.86 milli against 4.5–5.0 for the other modes.
  - τ bounds each local conditional gap. It does not bound the outer trajectory, which changes with the selected ε-equilibria.
  - A single seed is measured, so this is recorded and not explained away.
- **Compat-k is outside the convergence analysis** (discount-clock consistency fails). Its use rests on the exact acceptance check alone.

### S7f. Typed best-response value learning (`search_training.py` arm `mixed-br`, `search_evaluation.py`, `s7b/eval-*.json`)

**Target semantics** (details in `docs/search-conditioned-nnue.md`). All values are per type t of seat s, conditional (counterfactual value ÷ counterfactual mass M_s(t)), in rule units, at the context's raw ranges rescaled per seat:
- **Equilibrium (on-policy) values** `onpolicy`, the existing value semantics: both seats follow the target continuation.
- **Typed best-response values** `br`: seat s best-responds, type by type, to the other seat's target continuation.
  - This is S5's commitment semantics; S5 stores the counterfactual (mass-weighted) form.
  - `br` ≥ `onpolicy` holds for every type with M_s(t) > 0, exactly and not only at equilibrium. It is tested on all S7a files: smallest difference −3e-15.
  - Where M_s(t) = 0 both are undefined, stored as 0 and masked.
- **How far apart the targets are.** At the targets' residual gaps (median ≤ 1e-5), BR − on-policy averages 2e-5 BB in Leduc and 1e-6 in LD6. The largest differences are 0.055 BB (Leduc d2) and 2e-4 (LD6 d2), at zero own-range types: an off-support type's value depends on which ε-equilibrium is selected.

**Comparison.**
- **As targets.** The `mixed-br` arm is the mixed arm with BR boundary value targets for the search rows; the equilibrium rows keep their on-policy targets. Compute and seeds are the same.
- **As outputs.** Every network's value head is scored per type against both exact targets, by own-range class:
  - regular;
  - tiny (≤ 1e-6 × the seat's maximum: the rare-type control);
  - zero, with M_s(t) > 0 (the zero-range control).
- **Upper-bound violations.** A prediction below the exact BR value counts as an upper-bound violation. The rate and the mean shortfall over the violations are reported.

**Results** (mean absolute error per type in rule units, Leduc BB and LD6 ±1; held-out split; seed 0 · seed 42):

| Game | Network (value targets) | Error vs on-policy, regular | Error vs BR: regular | tiny | zero | Violation rate: regular | zero | Mean shortfall: regular | zero |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Leduc | original (S6) | 0.81 · 0.80 | 0.81 · 0.80 | 1.07 · 1.07 | 1.52 · 1.56 | 0.55 · 0.58 | 0.71 · 0.71 | 0.50 · 0.54 | 1.22 · 1.27 |
| Leduc | eq | 0.80 · 0.82 | 0.80 · 0.82 | 1.13 · 1.14 | 1.51 · 1.58 | 0.56 · 0.57 | 0.72 · 0.75 | 0.50 · 0.53 | 1.21 · 1.31 |
| Leduc | mixed (on-policy) | 0.665 · 0.676 | 0.665 · 0.676 | 0.887 · 0.864 | 1.218 · 1.234 | 0.48 · 0.49 | 0.60 · 0.59 | 0.36 · 0.37 | 0.81 · 0.83 |
| Leduc | **mixed-br (BR)** | 0.664 · 0.675 | 0.664 · 0.675 | 0.886 · 0.874 | 1.212 · 1.233 | 0.49 · 0.49 | 0.60 · 0.60 | 0.36 · 0.37 | 0.81 · 0.83 |
| LD6 | original (S6) | 0.157 · 0.118 | 0.157 · 0.118 | 0.134 · 0.147 | 0.160 · 0.121 | 0.48 · 0.44 | 0.60 · 0.46 | 0.089 · 0.048 | 0.133 · 0.077 |
| LD6 | eq | 0.300 · 0.252 | 0.300 · 0.252 | 0.168 · 0.199 | 0.341 · 0.298 | 0.55 · 0.52 | 0.70 · 0.62 | 0.19 · 0.15 | 0.31 · 0.23 |
| LD6 | mixed (on-policy) | 0.070 · 0.072 | 0.070 · 0.072 | 0.125 · 0.127 | 0.072 · 0.079 | 0.38 · 0.42 | 0.52 · 0.48 | 0.021 · 0.027 | 0.042 · 0.045 |
| LD6 | **mixed-br (BR)** | 0.070 · 0.072 | 0.070 · 0.072 | 0.125 · 0.127 | 0.072 · 0.079 | 0.38 · 0.41 | 0.52 · 0.48 | 0.021 · 0.027 | 0.042 · 0.045 |

The benchmark split (S6's acceptance-test contexts, never trained on) gives the same picture: Leduc mixed-br 0.643 / 0.76 / 1.17 against mixed 0.643 / 0.76 / 1.18; LD6 0.069 / 0.124 / 0.055 for both. In search (S7c, values mode), mixed-br and mixed differ by at most 0.02 in work ÷ cold (Leduc 1.06–1.13 against 1.08–1.14; LD6 0.82 / 1.09 against 0.80 / 1.09). No value-head value passes the exact check in either: values used 0.

**S7f findings.**
- **BR and on-policy targets are interchangeable at these residuals.** They differ by 2e-5 on average, while the value heads err by 0.07 (LD6) to 0.66 BB (Leduc). The `mixed-br` networks differ from `mixed` in weight space but match it to within 0.01 in every class, both seeds, both games. Neither semantics is easier to learn.
- **No upper-bound property, as either target or output.**
  - Trained on BR targets, the network still falls below the exact BR value at 38–49% of regular types and 48–60% of zero-range types.
  - The mean shortfall is 0.021–0.027 (LD6) and 0.36–0.37 BB (Leduc) at regular types, and twice that at zero-range types.
  - A regression head is an unbiased estimate, not a bound. A margin that covered these shortfalls would be an empirical calibration, not a rigorous bound.
- **Rare and zero-range types remain the weakest classes.**
  - In Leduc, zero-range errors are 1.8–1.9× the regular error for every network, and tiny-range errors 1.3×.
  - In LD6, the search-trained networks err 1.8× more at tiny types (mixed 0.125 against 0.070); the original does not (0.134 against 0.157).
  - Search-context training reduces the zero-range error (Leduc 1.52 → 1.22, LD6 0.160 → 0.072) but leaves the tiny class almost unchanged in LD6 (0.134 → 0.125).
- **Deployment rule.** No network value is used as a commitment or an accepted value anywhere in S7 (value-head values used: 0 in every S7c run).
  - Any later use of typed BR outputs, e.g. as S5 commitments, must be post-checked exactly.
  - The exact check that accepts a continuation (`Local.check`, `Search`'s acceptance) already returns its exact typed BR values (`values0/1`) at no extra cost. Those, not the network's, are what S5's commitments store.

### S7 conclusion

- **Data (S7a).** 34,780 contexts (26,529 Leduc, 8,251 LD6) with exact local targets (median residual ≤ 1e-5), split by trajectory, with the S6 acceptance-test trajectory held out. The S6 networks' candidates fail the exact check at 88–94% of the Leduc search contexts (65% at d5) and 24–43% of the LD6 ones; LD6 obs 4 always fails.
- **Search-conditioned training (S7b) improves imitation, not acceptance.**
  - Policy KL falls 1.42 → 0.29 at the boundary rows, and the LD6 value error halves (0.157 → 0.070).
  - Held-out acceptance at τ = 1e-2 falls (Leduc 0.169 → 0.016–0.024; LD6 0.506 → 0.234–0.415), and play degrades.
  - Even memorizing 40 contexts (KL 0.007) leaves the gap at 0.20, with 7.5% accepted. The exact conditional gap at τ demands a local accuracy that imitation of a selected ε-equilibrium does not deliver.
  - This is a negative result for "train on the search distribution" as an acceptance lever.
- **Benchmarks (S7c).** Without warm starts, the S7 networks recover at most 21% of S6's stored-continuation advantage (LD6 values mode), and none in Leduc. Deployment stays exact.
- **Recursive correction (S7d).** A window corrector cuts allocated solver storage 1.7–30× but is never accepted on LD6, because the network's inner values are the binding error. Total memory does not support a bounded-memory claim. The interfaces (`WindowSolver`, per-type `root_type`) are ready for S8.
- **Warm starts (S7e) are the one positive lever.** They combine a search-trained policy with optimizer-compatible regrets: the mixed LD6 network with compat warm starts recovers 70% (d4) and 44% (d2) of the stored-continuation advantage at unchanged τ. This lies outside the convergence analysis, and one run deploys a worse outer policy (7.86 against about 4.7 milli). Policy-only warm starts never help.
- **BR values (S7f).** Typed best-response targets equal the on-policy targets to 2e-5 and train identical heads, with no upper-bound property (38–60% violations). Network values are never deployed without the exact check.

## S7 follow-up diagnostics

These diagnostics are on branch `claude/native-search-s7-followup`, created from the frozen S7 head (78c19ed).
- Code: `training/s7_followup.py`. Tests: `training/test_s7_followup.py`.
- Results: `results/native-search/s7-followup/{f1,f2,f3}/*.json`.
- PDCFR+ (α 2.3, β 0, γ 5, alternating) is unchanged and τ = 1e-2. Every gap and exploitability is exact (native best responses, `Local.check`).

**Scope under CPU constraints.** The machine was shared with other jobs, so these diagnostics ran without any new search run and without any network training. Each computation took at most a few minutes, single-threaded, under `nice -n 19`. F1 is a static analysis of the archived S7e deployments, F2 uses a small fixed subset of held-out contexts, and F3 uses S7b's 40-context memorization fixture. What was deferred, and its cost, is listed at the end. F4 (documentation reconciliation) is commit 80abb2e; its corrections are listed in that commit message. In the continuation of PR #106, F1b re-ran the seed-0 LD6 d2 searches (about 1 CPU-minute, load < 1); still no training.

### F1. The 7.86-milli LD6 d2 compat-4 deployment (`f1/f1.json`)

**Inputs.**
- The archived deployed complete-strategy averages after 32 outer rounds: `s7/s7c/profiles/ld6-*-0-*.npz`, seed-0 networks.
- S6 cold from `s6/s6b/profiles`; cold is network-independent.

**Measures.**
- **Exact performance-difference split.** NashConv = 2 × exploitability, split into prefix public states and boundary continuations per seat. The parts sum to NashConv; this is checked and tested.
- **Per boundary state:**
  - the exact conditional saddle gap of the deployed continuation average at the deployed prefix ranges;
  - the exploitability after substituting a tight re-solve (fresh nested PDCFR+, ≤ 2,048 iterations, gap ≤ 1e-7) at those ranges.
- **Cross-substitution** of continuation rows between runs.

**LD6 d2, seed 0** (milli; the NashConv parts sum to 2 × exploitability). At d2 the seat-0 prefix gain lies entirely at the root, and the seat-1 prefix gain lies at its first decision after the opening bids 3, 4, 5 (public states 73, 85, 91: the parents of boundary states 74, 86, 92):

| Deployment | Exploitability | Prefix, seat 0 | Prefix, seat 1 | All continuations | Deployed obs-2 conditional gap | All continuations re-solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold (S6) | 4.743 | 7.07 | 1.64 | 0.78 | 0.0117 | 4.594 |
| original, check | 4.535 | 7.17 | 1.57 | 0.34 | 0.0117 | 4.372 |
| original, policy init | 4.506 | 7.17 | 1.55 | 0.29 | 0.0098 | 4.364 |
| original, compat k = 4 | 4.985 | 6.85 | 2.83 | 0.28 | 0.0103 | 4.915 |
| original, compat k = 16 (69 exhausted) | 18.249 | 34.08 | 1.63 | 0.79 | **0.151** | **2.211** |
| mixed, check | 4.774 | 7.14 | 1.61 | 0.79 | 0.0117 | 4.427 |
| mixed, policy init | 4.814 | 7.24 | 1.58 | 0.80 | 0.0110 | 4.453 |
| **mixed, compat k = 4** | **7.857** | **9.13** | **5.88** | 0.71 | 0.0111 | **7.251** |
| mixed, compat k = 16 | 4.826 | 7.70 | 0.57 | 1.38 | 0.0078 | 4.389 |
| weighted, values (S7c; 4 exhausted) | 8.998 | 5.81 | **9.50** | 2.69 | 0.0733 | 8.514 |
| search, values (S7c; 57 exhausted) | 2.244 | 2.36 | 1.36 | 0.77 | 0.0131 | 1.804 |

**Seat-1 prefix gain by public state** (milli; cold → mixed compat-4): obs 85: 0.68 → 2.46; obs 73: 0.57 → 1.85; obs 91: 0.39 → 1.57.

**Cross-substitution** (milli):

| Prefix | Continuations | Exploitability |
| --- | --- | ---: |
| mixed compat-4 | any other run's (excluding original compat-16) | 7.31–7.69 |
| any other run's (excluding original compat-16) | mixed compat-4 | 4.98–5.53 |

**Fade weights of the complete-strategy average after 32 rounds.** Rounds 1–8 carry 0.03% of the weight, rounds 1–16 carry 1.7%, and rounds 25–32 carry 81.7%.

**Spread across the archived runs.**
- **LD6 d2.** The 27 archived deployments (S6b, S7c and S7e; seed 0, plus S7c original seed 42) span 2.24–18.25 milli, median 4.8. Every evaluation in them is either accepted at τ or counted as exhausted.
- **LD6 d4.** The 25 deployments span only 4.68–5.38. Mixed compat-4 at d4 deploys 4.70. The d4 anatomy (split and gaps, without re-solves) is in `f1.json`.

**Mechanism (located; its trajectory-level cause is unresolved).**
- **The excess is in the outer prefix average, not in the deployed continuations.**
  - Re-solving every continuation exactly at the deployed ranges removes only 0.61 of the 3.11 milli excess over cold.
  - Any other run's continuations under the compat-4 prefix still deploy 7.3–7.7. The compat-4 continuations under other prefixes deploy 5.0–5.5.
  - Seat 1's prefix gain triples, from 1.6 to 5.9 milli, at its responses to opening bids 3/4/5. Seat 0's root gain rises from 7.1 to 9.1.
- **Ruled out:**
  - **Exhausted budgets.** The compat-4 run has 0 exhausted evaluations.
  - **Residual gaps of the deployed continuations.** At obs 2 the deployed conditional gap is 0.0111, against 0.0117 for cold, and the continuations hold 0.71 of 15.7 milli of NashConv.
  - **Early, heavily warm-started solves.** Rounds 1–16 carry 1.7% of the average's weight, and swapping all continuations does not remove the excess.
  - **Deployment-vs-search mismatch in the continuations.** The hand-off control, an exact re-solve at the deployed ranges, gives 7.25.
  - **Which continuation was deployed.** It is the fade-weighted average of the network candidate (when accepted: 96 of 320 evaluations) and the corrective solve averages. By the cross-substitution, it does not matter.
- **A different failure mode from the original-network k = 16 outlier.** That run's excess (18.2 milli) is in the continuations: 69 exhausted solves and a deployed obs-2 gap of 0.15, and re-solving them gives 2.2 milli.
- **The weighted values-mode outlier (9.0 milli) shares the compat-4 signature.** It too has seat-1 prefix gains (9.5 milli) at the same states.
- **Interpretation.** τ bounds each local conditional gap at 1e-2, which exceeds the whole deployed exploitability (≈ 5e-3). Every accepted continuation is one of many ε-equilibria with different typed values, and those values drive the outer PDCFR+ iterate. After only 32 rounds the prefix average is sensitive to which ones were selected. At d2 the spread across exact-τ runs is 2.2–9.0 milli without exhaustion effects. The compat-4 run's trajectory also differs visibly: 8 unreached (zero joint mass) evaluations, against 3–4 in every other archived d2 run.
- **Which rounds.** The archived artefacts store no per-round log. The traced re-run below (F1b) answers the question, and it revises the attribution: the seat-1 gains are caused by seat 0's root average.
- **Seed 42** is replicated in F1c below.

### F1b. Traced re-run of the seed-0 LD6 d2 runs (`f1/trace-ld6-d2-0-mixed.json`)

**Setup.**
- The S7e/S6b configurations (mixed seed-0 network; modes compat-4, policy init, compat-16 and check) are stepped one outer round at a time (`s7_followup.py f1trace`).
- Logged per round:
  - the prefix current policy and average numerator (`Search.state()`);
  - the new evaluation-log entries per boundary state;
  - the evaluations of the round's last seat update;
  - the deployed exploitability.
- Run with load average < 1; about 1 CPU-minute.

**Reproduction.** All four deployments equal the archived S7c/S7e profiles **bitwise** (max |Δ| = 0). Compat-4 deploys 7.8566 milli.

**Exact round attribution.**
- **Telescoping identity.** The prefix average numerator obeys A_t = f_t A_{t−1} + c_t, with f_t = ((t − 1)/t)^5. Hence A_T = Σ_t (Π_{s>t} f_s) c_t, with residual 8.9e-16 (tested).
- **Gain split by round.** The deployed prefix row is A_T / Σ_a A_T, linear in the contributions. So each seat's prefix gain own(I) (max_a Q^BR − σ̄ · Q^BR) splits exactly over rounds, and the parts sum to the F1 region split (tested).

**Result 1: seat 1's gains have no culprit round.** At public states 73/85/91, weight-normalized, compat-4's seat-1 deviation is about 3.6× init's in every round from round 1 (compat-4 5.5–8.0 milli per unit weight; init 1.4–2.2; compat-16 0.5–0.9). Seat 1's own iterates there are nearly identical across runs: at obs 73 in round 25, (0.368, 0.632) against (0.371, 0.629). Its responses are equally good or bad in every round. What differs is the final best-response value Q^BR it is measured against, which is set by seat 0's policy.

**Result 2: seat 0's root average carries the excess** (exact prefix-row swaps between deployments, milli):

| Into compat-4 (7.857), from | Seat-0 root rows | Seat-1 rows at 73/85/91 |
| --- | ---: | ---: |
| policy init (4.814) | **5.586** | 7.336 |
| check (4.774) | **5.609** | 7.289 |
| compat-16 (4.826) | **5.103** | 7.754 |

The reverse swaps agree. Compat-4's root rows inside init give 7.073, inside check 7.013, and inside compat-16 7.586. Compat-4's seat-1 rows inside the others give only 4.93–5.34.

**Result 3: which rounds built that root average.** Compat-4's weighted root contributions of a window of rounds were replaced by init's (exact, renormalized; milli):

| Rounds swapped | None | 1–8 | 9–16 | 17–24 | 25–32 | 17–32 | 1–32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exploitability | 7.857 | 7.857 | 7.943 | 7.459 | **5.897** | 5.500 | 5.586 |

- **Same pattern with the other controls:** with check, the 25–32 swap gives 5.922; with compat-16, 5.246.
- **Single-round swaps of rounds 25–28** each remove 0.30–0.37 milli.
- **Size of the difference.** The root iterates of compat-4 and init differ by a mean TV per type of:
  - ≤ 0.03 in rounds 1–11;
  - 0.04–0.12 in rounds 12–19, the divergence;
  - 0.003–0.019 in rounds 20–32.

  The final root averages differ by TV 0.011 (die 1) and 0.028 (die 2), and by ≤ 0.003 for the other dice: the low-die bluff mix of the opening bid.

**Mechanism.**
- **The excess is built in the late rounds, not the early warm-started ones.** Compat-4's boundary values, each within τ, send seat 0's opening-bid iterate on a different path from round 12. The late iterates (rounds 25–32, 82% of the average's weight) keep a small offset in the low-die bluff mix, about 1–2% TV. That offset alone moves the deployment from 5.9 to 7.86 milli, by making seat 1's otherwise ordinary responses at 73/85/91 exploitable against it.
- **Co-occurrence, not proven cause.** The divergence starts at the rounds where only compat-4 has extra unreached (zero joint mass) obs-2 evaluations: rounds 11, 12, 18 and 19, against 15–16 (init, check) and 14–15 (compat-16). Obs 50 is also unreached at rounds 15–16 under compat-4.
- **Sensitivity of the outer average.** Roughly 1 milli of deployed exploitability per 1% TV of the late opening-bid mix: at 32 rounds, different τ-accepted ε-equilibria can move the deployment by this much without any exhausted solve.

### F1c. Seed-42 replication of the S7e in-search runs (`f1/seed42.json`)

**Setup.** `s7_followup.py f1seed42` reruns the S7e configurations with the mixed seed-42 network (`s7b/ld6-42-mixed.pt.gz`):
- LD6 d2 and d4, 32 rounds, τ = 1e-2, the same fixed rule and budgets;
- modes cold, check, policy init, compat-4 and compat-16;
- each run stepped one round at a time with the F1/F1b instrumentation;
- run with load average < 1.5.

Cold is network-independent and equals the archived S6 cold profile bitwise at both cuts. Work is total history visits ÷ cold.

| Cut, mode | Seed 0: work ÷ cold, deployed milli (S7e) | Seed 42: work ÷ cold | Seed 42: deployed milli | Seed 42: exhausted (max residual) | Seed 42: prefix gain seat 0 / seat 1 | Seed 42: all continuations re-solved |
| --- | --- | ---: | ---: | --- | --- | ---: |
| d2 cold | 1, 4.74 | 1 | 4.743 | 0 | 7.07 / 1.64 | 4.594 |
| d2 check | 0.94, 4.77 | 1.028 | 5.104 | 0 | 7.06 / 1.62 | 4.693 |
| d2 policy init | 0.71, 4.81 | 1.011 | 5.199 | 15 (0.016) | 7.34 / 1.61 | 4.816 |
| d2 compat-4 | **0.59**, **7.86** | **0.609** | 5.599 | 0 | 6.99 / 2.88 | 5.210 |
| d2 compat-16 | 0.64, 4.83 | 0.995 | **9.882** | 30 (0.025) | 6.76 / **9.31** | 8.441 |
| d4 cold | 1, 4.68 | 1 | 4.683 | 0 | 7.78 / 1.37 | – |
| d4 check | 1.03, 4.74 | 1.034 | 4.732 | 0 | 7.86 / 1.38 | – |
| d4 policy init | 1.08, 4.98 | 1.221 | 4.873 | 0 | 7.11 / 2.40 | – |
| d4 compat-4 | 0.78, 4.70 | 0.638 | 4.717 | 0 | 7.80 / 1.40 | – |
| d4 compat-16 | **0.36**, 4.93 | **0.507** | 5.037 | 0 | 8.10 / 1.74 | – |

**Root-average swaps at seed 42** (milli). Compat-k with the seat-0 root rows of policy init or cold; the reverse; and only rounds 25–32 of the root contribution taken from the other run:

| Cut, base | Other | Base with other's root | Other with base's root | Rounds 25–32 swapped |
| --- | --- | ---: | ---: | ---: |
| d2 compat-4 (5.599) | init · cold | 5.067 · 5.082 | 5.739 · 5.265 | 4.707 · 4.721 |
| d2 compat-16 (9.882) | init · cold | **5.182 · 5.206** | **9.961 · 9.485** | **4.569 · 4.620** |
| d4 compat-4 (4.717) | init · cold | 5.140 · 4.680 | 4.449 · 4.720 | 5.143 · 4.679 |
| d4 compat-16 (5.037) | init · cold | 5.319 · 4.858 | 4.590 · 4.862 | 5.322 · 4.858 |

**F1c findings.**
- **The work result replicates with a seed-dependent best k.**
  - At seed 42, compat-4 cuts the corrective work to 0.61× (d2) and 0.64× (d4) of cold.
  - Compat-16 cuts d4 to 0.51×, but at d2 it saves nothing (0.995×) and exhausts 30 solves.
  - Seed 0's best cases were 0.59× (d2 compat-4) and 0.36× (d4 compat-16). The S7e caveat (k must match π's accuracy) holds across seeds; the best k is not stable.
- **The deployment outlier recurs at seed 42, in a different mode.** At seed 0 the outlier was d2 compat-4 (7.86). At seed 42 compat-4 deploys 5.60, and the outlier is d2 compat-16 (9.88 milli).
- **Its mechanism is the same as seed 0's (F1b).**
  - Seat 1's prefix gain rises to 9.31 milli, at its responses after the opening bid.
  - Re-solving every continuation exactly removes only 1.4 milli (8.44).
  - Swapping in policy init's or cold's root rows drops it to 5.18–5.21. Conversely, compat-16's root rows put into the init or cold deployment raise them to 9.96 or 9.49.
  - Swapping only rounds 25–32 of the root contribution gives 4.57–4.62.
  - Unlike seed 0, this run also has 30 exhausted solves (residual ≤ 0.025) and a deployed obs-2 gap of 0.090, but the continuations hold only 3.7 of the 19.8 milli of NashConv.
- **d4 has no outlier at either seed** (4.68–5.04 milli). Root swaps there move the deployment by ≤ 0.5 milli.
- **Conclusion.** At 32 outer rounds, the deployed average is sensitive to the late opening-bid mix of seat 0, which the τ-accepted boundary selections steer. Warm-started (compat) runs produced the two largest d2 deployments at both seeds. That is a recurring risk of the compat-k warm start at d2, with no seed-independent safe k, though not a deterministic consequence of it.

### F2. Teacher-propagated vs network-propagated beliefs (`f2/f2.json`)

**Setup.**
- Held-out S7a contexts: reached, not coinciding with train, rng 17.
- **Selection.**
  - LD6: 16 at obs 2 (d2) and obs 4 (d4), plus 16 elsewhere per cut.
  - Leduc: 16 per cut.
- Seed-0 networks.
- **Candidate.** The network's policy head is read at every public state of the subtree. The ranges fed to it below the boundary are propagated from the context's ranges either (a) by the exact target continuation (teacher, as in the S7b training rows) or (b) by the network's own policy, as deployed.
  - With (b), the candidate equals `FrozenNetwork.reconstruct` bitwise (tested).
- **Range drift.** The total variation between the normalized ranges of (a) and (b), averaged over the public states below the boundary.
- **Value error.** The per-type mean absolute error, on types with mass, of the candidate's exact on-policy and best-response values against the target's.

| Network, contexts | n | Range drift | Gap q50, teacher / network | Gap mean | Accepted at τ | On-policy value error | BR value error | Share where the teacher's gap is lower |
| --- | ---: | ---: | --- | --- | --- | --- | --- | ---: |
| Leduc original | 64 | 0.116 | 0.180 / 0.181 | 0.585 / 0.705 | 0.141 / 0.141 | 0.514 / 0.543 | 0.485 / 0.527 | 0.42 |
| Leduc mixed | 64 | 0.090 | 0.254 / 0.212 | 0.423 / 0.354 | 0.000 / 0.000 | 0.381 / 0.385 | 0.352 / 0.329 | 0.30 |
| LD6 original, obs 2 | 16 | 0.289 | 0.393 / 0.394 | 0.391 / 0.391 | 0 / 0 | 0.139 / 0.139 | 0.230 / 0.230 | 0.69 |
| LD6 original, obs 4 | 16 | 0.380 | 0.188 / 0.181 | 0.190 / 0.187 | 0 / 0 | 0.019 / 0.008 | 0.049 / 0.035 | 0.44 |
| LD6 original, other states | 32 | 0.106 | 3.1e-6 / 3.1e-6 | 1.3e-4 / 1.3e-4 | 1 / 1 | 0.0000 / 0.0000 | 0.0001 / 0.0001 | 0.44 |
| LD6 mixed, obs 2 | 16 | 0.213 | 0.0876 / 0.0874 | 0.108 / 0.109 | 0 / 0 | 0.075 / 0.075 | 0.063 / 0.063 | 0.50 |
| LD6 mixed, obs 4 | 16 | 0.244 | 0.077 / 0.072 | 0.058 / 0.056 | 0 / 0 | 0.145 / 0.146 | 0.122 / 0.121 | 0.19 |
| LD6 mixed, other states | 32 | 0.082 | 0.0112 / 0.0113 | 0.0171 / 0.0176 | 0.469 / 0.469 | 0.031 / 0.031 | 0.013 / 0.013 | 0.50 |

**F2 findings.**
- **Belief drift is real but not the cause of the errors.**
  - The network's own propagation moves the ranges below the boundary by a mean TV of 0.08–0.38, largest at LD6 obs 2 and obs 4.
  - Feeding the teacher's ranges instead leaves acceptance identical in every group, and median gaps within 0.007 on LD6.
  - At LD6 obs 2 the two candidates are indistinguishable (mixed 0.0876 / 0.0874; original 0.393 / 0.394).
  - Teacher propagation is better in only 19–69% of contexts, and in Leduc mixed it is worse at the median (0.254 against 0.212).
- **The S7 candidate failures are policy-head error, not self-induced belief drift.** They hold given the right beliefs.
- **Value errors match as well:** within 0.001, except LD6 original obs 4 (on-policy 0.019 teacher against 0.008 network).
- **Caveat.** 16–64 contexts per group, seed 0 only (about 1 minute per 64 contexts).

### F3. Is the saddle gap a representation problem? (`f3/f3.json`)

**Fixture.** S7b's memorization set: the first 40 train contexts of Leduc d2. One free logit vector is used per (context, information-set row) of the continuation: no parameter sharing, 1,260 rows in total.

**The exact objective, `ContinuationGame`.** A torch evaluation of each context's continuation game at its ranges, with typed best responses by backward induction.
- It equals `Local.check` to 8.9e-16 on the targets and on random policies.
- `test_s7_followup` checks it against brute force over pure strategies on Kuhn d1 and against `Local.check` on Leduc, with a finite-difference check of its gradient.

**Arms** (Adam):
- **imitation:** S7b's policy loss, the mean KL(target ‖ π) over rows; lr 0.05, from uniform logits.
- **direct:** the exact conditional saddle gap, minimized by its subgradient; lr 0.1, 300 steps, from uniform and from the imitation point.

**Targets themselves.** Gap q50 2.8e-6, max 1.7e-5, 100% accepted.

**Target consistency for a shared representation.** No row of one context has the same network input as a row of another context (same public state, identical normalized ranges of both seats; 0 shared inputs).

| Free logits, 40 contexts | Steps | Mean KL to target | Gap q50 | Gap q90 | Gap max | Accepted at τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| imitation | 100 | 0.0136 | 0.068 | 0.096 | 0.103 | 0.000 |
| imitation | 150 | 0.0080 | 0.040 | 0.058 | 0.062 | 0.000 |
| imitation (S7b memorization level) | 200 | 0.0054 | 0.026 | 0.039 | 0.042 | 0.025 |
| imitation | +10 | 0.0021 | 0.011 | 0.015 | 0.022 | 0.450 |
| imitation | +30 | 0.00054 | 0.0028 | 0.0044 | 0.0063 | 1.000 |
| imitation | +100 | 0.00012 | 0.00071 | 0.0010 | 0.0013 | 1.000 |
| direct, from uniform | 100 | 0.344 | 0.019 | 0.042 | 0.079 | 0.125 |
| direct, from uniform | 300 | 0.326 | 0.0046 | 0.017 | 0.072 | 0.650 |
| direct, from imitation (KL 0.0054) | 10 | 0.013 | 0.0070 | 0.043 | 0.087 | 0.625 |
| direct, from imitation | 100 | 0.070 | 0.00036 | 0.0084 | 0.019 | 0.925 |
| direct, from imitation | 300 | 0.089 | 0.000093 | 0.0087 | 0.025 | 0.925 |
| S7b shared NNUE, memorized (archived) | 3,000 | 0.0071 | 0.196 | – | – | 0.075 |

**F3 findings.**
- **Shared network against free logits at matched KL** (attained points; separated and qualified in F3c).
  - At the memorization KL (≈ 0.005–0.008), free logits have median gaps of 0.026–0.040, against 0.196 for the shared network at KL 0.007.
  - At this accuracy level, the shared network's training result places its error where the gap is 5–7× larger. F3c shows the sign reverses at a coarser level, so this is not a fixed capacity penalty.
- **Objective (imitation vs saddle gap).** Even without sharing, KL 0.007 is not accurate enough for τ: 0–2.5% are accepted. On this fixture the gap is roughly 5 × KL. Acceptance needs KL ≲ 0.002 (45%), and KL ≈ 5e-4 for all 40.
- **Optimizing the gap directly reaches acceptance far from the targets.**
  - From uniform: 65% accepted at KL 0.33 in 300 steps.
  - From the imitation point: 92.5% accepted after 100 steps, with KL rising to 0.07.
  - Many acceptable continuations lie far from the selected ε-equilibrium. Imitating one selection is a strictly harder goal than being acceptable.
  - The subgradient path is not monotone (82.5–92.5% between steps 100 and 300), and it did not converge in this budget.
- **The targets are not inconsistent.** Each passes at ≤ 1.7e-5, and no two contexts collide on a network input.
- **Answer** (the three sources are separated in F3c).
  - Objective mismatch: at the KL a learner reaches (0.007), the imitation objective does not deliver acceptance, although its optimum would (about 10× more accuracy is needed on the measured path).
  - Shared-network solutions allocate error differently at matched KL. At the memorization level that costs another 5–7×, but it is not a fixed penalty.
  - The free-logit optimization failure is a step-size effect (F3d).
  - A gap-aware (best-response) objective reaches acceptance with free parameters. Whether a shared NNUE trained on it would is untested: that needs training.

### F3b. The free-logit contexts still rejected, classified (`f3/f3b.json`)

**Reproduction.** `s7_followup.py f3b` reproduces F3's imitation and direct paths exactly: KL 0.005421152147928901, then a final median gap of 9.32e-5 with 92.5% accepted. The torch gap and the native check agree to 1.2e-15 on the final iterates.

**Classes and how each is certified.**
- **Objective mismatch.** The optimized quantity differs from the acceptance test. Here the direct objective is the exact conditional saddle gap, equal to the native check to 1.2e-15. The logits are per context, so the mean objective is separable and no context is traded against another. **None** fall in this class.
- **Optimization failure (feasible point certified by exact check).** A point with gap ≤ τ exists within the parameterization.
  - The certificate is constructive: a fresh exact nested PDCFR+ solve at the context's ranges (≤ 8,192 iterations, tolerance 1e-10) is mapped to logits (log policy).
  - The masked softmax reproduces it (tested), and its gap is computed by the native exact check.
- **Certified infeasible.** This requires an exact lower bound on the minimum gap above τ, e.g. an exact convex or LP minimum, or a dual bound. A local optimizer's minimum is not one.
  - The exact lower bound used here is 0: the gap is ≥ 0 for every continuation policy (BR_0 + BR_1 ≥ u − u; tested).
  - By the minimax theorem the minimum of this convex function of the sequence-form continuation is exactly 0. So no context is certified infeasible.
- **No feasible point found (uncertified).** The verdict for a rejected context without a constructive certificate. **None** fall in this class.

**Certificates for all 40 contexts.** The minimum gap lies in [0, U] with U at median 8.0e-11 and maximum 1.7e-5. Every U is the native gap of a representable point, so every context is certified feasible.

**The three contexts rejected after 300 direct steps** (F3: 92.5% accepted). The path is the gap at each of the 301 iterates of F3's direct run. The last column restarts on that context alone (Adam, lr 0.01, 1,000 steps, from the final iterate):

| Context (S7a index, obs, rows) | Final gap | Best on path (step) | Iterates ≤ τ | Last 50 iterates, min–max | Certified feasible point | Continued alone: first step ≤ τ, final gap | Class |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| 8 (888, 59, 18) | 0.0118 | 0.0013 (283) | 176 | 0.0013–0.0160 | 8.5e-11 | 1, 2.4e-4 | optimization failure (feasible certified) |
| 28 (908, 59, 18) | 0.0251 | 0.0069 (180) | 15 | 0.0073–0.0310 | 9.4e-11 | 6, 2.2e-3 | optimization failure (feasible certified) |
| 32 (912, 20, 114) | 0.0217 | 0.0045 (90) | 58 | 0.0076–0.0217 | 5.1e-6 | 3, 1.0e-3 | optimization failure (feasible certified) |

**F3b findings.**
- **The remaining 7.5% are optimization failures of a non-monotone subgradient path,** not objective mismatch and not infeasibility.
  - Each rejected context visited acceptable points (best gaps 0.0013–0.0069) and left them at Adam lr 0.1.
  - Each is accepted within 1–6 steps when continued alone at lr 0.01.
  - The best iterate per context is accepted for all 40 (maximum 0.0069).
- **No context is certified infeasible, or can be:** a certified feasible point of gap ≤ 1.7e-5 exists for every context.

### F3c. Three error sources, kept separate (`f3/f3c.json`; revised for separation)

The three sources answer different questions. Each is measured with the other two held fixed where possible, and against its own exact reference. Where a measurement still mixes sources, it says so. They are not additive terms.

**1. Objective mismatch.**
- **Question.** Does optimizing imitation (KL to the selected target) instead of the exact gap change what is reached?
- **Held fixed:** no network (free logits), and no optimizer in (a) and (c).
- **Exact reference:** the certified gap optimum (F3b), 0 ≤ min ≤ U ≤ 1.7e-5.

Measurements:
- **(a) Optima, a pure objective property.** The imitation optimum (KL 0) is the target itself, with gap ≤ 1.7e-5 (median 2.8e-6), within 1.7e-5 of the gap optimum. **At the optimum there is no mismatch.**
- **(b) Level sets, sufficiency, observed along one optimizer path, so mixed with optimization.** Along one free-logit imitation path (Adam lr 0.05 from uniform):
  - KL 0.030 gives median gap 0.149 (0% accepted);
  - KL 0.0071 gives 0.034 (0%);
  - KL 0.0020 gives 0.0099 (50%);
  - in F3, KL 5.4e-4 gave 100%.

  This shows that this imitation path needs KL ≲ 5e-4 to be accepted. It is not a bound over all policies at that KL; such a worst case was not computed.
- **(c) Level sets, necessity, exact for the points exhibited.** Exactly checked accepted points exist far from the target: 40/40 at mean KL 0.011 (F3d, exact-check stopping) and up to KL 0.33 (F3, from uniform). Acceptance does not require imitation accuracy.

Verdict: the mismatch is in the level sets, not the optima. Low KL suffices only at about 5e-4 on the measured path, and acceptable points exist at much higher KL.

**2. Shared-representation limitations.**
- **Question.** At the same objective (imitation) and the same objective value (KL), does a shared network allocate its error differently from free logits?
- **Not measurable without training:** the representation's capacity (the best gap any shared network could reach). The comparison below is between attained points, the shared network's training result against free logits on one imitation path.
- **Inputs matched as far as the archive allows.** The frozen networks are compared at the inputs they were trained on (teacher-propagated ranges), which removes the belief-drift effect of F2. The archived memorized network was evaluated only with its own propagation, so its gap includes belief drift; by F2 that is small, but not zero.

| Shared network (no training here) | KL to targets | Gap q50, teacher-propagated (own propagation) | Accepted | Free logits at the same KL: step, KL, gap q50 | Accepted |
| --- | ---: | --- | ---: | --- | ---: |
| S7b memorized NNUE (archived, 3,000 full-batch steps on these 40) | 0.00713 | – (0.196) | 0.075 | 164, 0.00712, 0.035 | 0.000 |
| frozen S7b mixed, seed 0 (fixture in its train split) | 0.460 | 0.602 (0.552) | 0.000 | 5, 0.452, 1.672 | 0.000 |
| frozen original, seed 0 | 2.29 | 1.030 (1.024) | 0.025 | none: above the uniform policy's KL (0.654) | – |

Verdict:
- **At equal imitation loss, the shared solutions allocate their error differently from free logits, in both directions.**
  - At the memorization level the shared median gap is 5.6× the free logits', yet it accepts 3 of 40 against 0.
  - At the mixed network's coarse level it is 2.8× lower (teacher-propagated).
- **This is evidence about where the shared training result puts its error, not a capacity limit.** Equal average KL does not fix the error's location: the gap weights rows by reach and best-response sensitivity, and KL weights them uniformly.

**3. Optimization failure.**
- **Question.** Given the objective and free logits, does the optimizer reach what the objective allows?
- **Held fixed:** the objective (exact gap) and free logits.
- **Exact reference:** the certified optimum in [0, U], so the excess lies in [attained − U, attained].

Measurements:
- **Direct path, constant lr 0.1 (F3).** The final excess has median 9.3e-5, q90 0.0087 and maximum 0.025. Three contexts end above τ, each certified feasible and each visited acceptable points before leaving them (F3b).
- **Same objective, decaying lr or exact-check stopping (F3d):** 40/40 accepted, maximum gap 0.0014 or 0.00997.
- **Imitation as its own optimization problem:** attained KL 0.0054 (200 steps) and 0.0011 (600 steps), against an optimum of 0.

Verdict: for free logits, the optimization failure is a step-size artefact, closed by the method alone (F3d).

**F3c findings.**
- **Objective mismatch** lies in the level sets, not the optima: the targets are acceptable, but at the KL a learner reaches (0.007) the imitation path is not.
- **Shared-representation effects** are real but not of fixed sign at matched KL, and the capacity limit is untested.
- **Optimization failure** for free logits is fully resolved by method (F3d).
- **The targets are consistent:** every context is certified feasible (F3b), and no two contexts collide on a network input (F3).
- **What remains open** requires training: whether a shared network trained on the gap itself reaches acceptance.

### F3d. Optimization method alone: every context reaches acceptance (`f3/f3d.json`)

**Setup.** `s7_followup.py f3d` starts from the same point as F3 and F3b: free-logit imitation after 200 steps (KL 0.0054). It keeps the same objective, the mean exact conditional saddle gap with separable per-context logits, and the same Adam and 300 steps. Only the optimization method changes:
- **schedule:** constant lr 0.1 (F3), or cosine-decayed lr 0.1 → 0.001;
- **stopping:** none, or the exact acceptance check used as a per-context stopping rule. A context's logits are frozen at its first iterate with exact gap ≤ τ.

Neither changes the objective or the acceptance test. Final acceptance is by the native exact check.

| Method (same start, objective and steps) | Accepted | Gap q50 | Gap q90 | Gap max | Mean KL to targets | Last context frozen at step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| constant lr 0.1 (F3, reproduced exactly) | 37 / 40 | 9.3e-5 | 0.0087 | 0.025 | 0.089 | – |
| cosine lr 0.1 → 0.001 | **40 / 40** | 2.2e-4 | 5.1e-4 | 0.0014 | 0.077 | – |
| constant lr 0.1, exact-check stopping | **40 / 40** | 0.0093 | 0.0099 | 0.00997 | 0.011 | 56 |
| cosine lr, exact-check stopping | **40 / 40** | 0.0092 | 0.0098 | 0.00997 | 0.011 | 55 |

**F3d findings.**
- **The F3/F3b rejections are closed as an optimization-method result.** With a decaying step size, or with the acceptance check as the stopping rule, all 40 contexts are accepted from the same start under the same objective.
  - The cosine schedule ends at a maximum gap of 0.0014, 7× below τ.
  - Exact-check stopping accepts every context within 56 steps, at a mean KL of only 0.011 from the imitation start.
- **Tests.** The constant schedule reproduces F3's path bitwise, and frozen contexts keep their accepted iterate.
- **Stopping at the first accepted iterate finds acceptable points near the imitation solution** (KL 0.011, against 0.077–0.089 when run to the end). For free logits, a gap-aware correction from an imitation start is short.

### Deferred (CPU constraint) and estimated cost

- **F3 at scale.**
  - A smoothed-BR or LP variant.
  - Training a shared NNUE on a gap-aware objective. This is training, so it is excluded here: hours.
- **F2 on seed 42 and on more contexts.** About 1 minute per 64 contexts.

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
bash training/run_native_search.sh "$out" s3      # S3a arms, S3c (B) transfers, interaction.json (~45 min)
bash training/run_native_search.sh "$out" s3c     # S3c (A) provisional evaluation before commit (~4 min)
python training/report_selective_search.py "$out/s2s3"   # s3-report.md
(cd training && python -m unittest test_selective_search)
bash training/run_native_search.sh "$out" s4      # S4: adaptive budgets, LD6 d4, typed-error audit (~30 min)
python training/report_native_search_s4.py "$out/s4"
(cd training && python -m unittest test_adaptive_budget)
bash training/run_native_search.sh "$out" s5-0    # S5-0 instrumentation re-run of the S4 reference rows
bash training/run_native_search.sh "$out" s5a     # S5a replay parity, storage and time scaling (~2 min)
bash training/run_native_search.sh "$out" s5b     # S5b compact commitments, LP witnesses, deterrence controls (~5 min)
bash training/run_native_search.sh "$out" s5c     # S5c memory accounting, always-solve + commitment option (~2 min)
python training/report_native_search_s5.py "$out"        # s5/report.md
(cd training && python -m unittest test_s5)
python training/neural_parity.py --output "$out/s6/s6a/parity.json"   # S6a frozen-network parity (~3 min)
python training/neural_reconstruction.py --output "$out/s6/s6b"   # S6b modes x configurations (~15 min)
python training/neural_deployment.py --input "$out/s6/s6b" --output "$out/s6/s6c/deployment.json"   # S6c (~5 min)
python training/neural_scaling.py --input "$out/s6/s6b" --output "$out/s6/s6d/scaling.json"   # S6d (~3 min)
python training/report_native_search_s6.py "$out"        # s6/report.md
(cd training && python -m unittest test_s6)
for c in round d2 d4 d5; do python training/search_contexts.py --game leduc --cut $c --output "$out/s7/s7a/leduc-$c.npz"; done   # S7a (~4 min)
for c in d2 d4; do python training/search_contexts.py --game ld6 --cut $c --output "$out/s7/s7a/ld6-$c.npz"; done     # S7a LD6 (~3 h)
for s in 0 42; do for a in eq search mixed weighted mixed-br; do python training/search_training.py --game leduc --seed $s --arm $a --output "$out/s7/s7b/leduc-$s-$a.pt.gz"; done; done   # S7b (LD6 likewise)
for s in 0 42; do for a in original eq search mixed weighted mixed-br; do python training/search_evaluation.py --game leduc --seed $s --arm $a; done; done
python training/selection_diagnostic.py; python training/selection_diagnostic.py --memorize
for a in original eq mixed weighted mixed-br; do python training/s7_repeat.py --game leduc --seed 0 --arm $a --deploy; done   # S7c (LD6 likewise)
for g in leduc ld6; do for a in original mixed; do python training/window_correction.py --game $g --arm $a --per-case 24; done; done   # S7d
for g in leduc ld6; do python training/warm_starts.py --game $g --arm original; done; python training/warm_starts.py --game leduc --arm mixed   # S7e offline (LD6 ~15 min)
for g in leduc ld6; do for a in original mixed; do python training/s7_repeat.py --game $g --seed 0 --arm $a --modes init,compat4,compat16 --suffix=-warm; done; done   # S7e in search
python training/report_native_search_s7.py "$out"        # s7/report.md
python training/s7_followup.py f1   # S7 follow-up F1: static anatomy of the archived LD6 deployments (minutes)
python training/s7_followup.py f1trace   # F1b: traced seed-0 LD6 d2 re-runs, bitwise against the archive (about 1 minute)
python training/s7_followup.py f1seed42   # F1c: seed-42 replication of the S7e in-search runs (about 5 minutes)
python training/s7_followup.py f2   # F2: teacher- vs network-propagated beliefs (about 1 minute)
python training/s7_followup.py f3   # F3: free-logit imitation vs direct exact-gap optimization (about 7 minutes)
python training/s7_followup.py f3b   # F3b: rejected free-logit contexts with exact feasibility certificates (minutes)
python training/s7_followup.py f3c   # F3c: objective-mismatch, representation and optimization error (needs f3b; minutes)
python training/s7_followup.py f3d   # F3d: optimizer schedule and exact-check stopping on the same fixture (about 8 minutes)
(cd training && python -m unittest test_s7_followup)
(cd training && python -m unittest test_s7)
```

**Single runs.** For example: `python training/run_native_search.py --game leduc --horizon d4 --boundary nested --nested-iterations 256 --rounds 1024 --output /tmp/x.jsonl`. Deepening ladders use `--horizon d2,d4,full --reuse compatible --rounds 128`.

**References.** The reference policies, `results/native-search/reference/*.npz`, are regenerated automatically when missing.

[Results](../results/native-search/) · [Report tables](../results/native-search/report.md)
