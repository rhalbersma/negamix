<!-- SPDX-License-Identifier: BSL-1.0 -->
# Matched-cost comparison harness: design

**Status: design only, inactive.** Nothing in this document has been run. No calibration, timing or training was done to write it. The harness stays inactive for every (hypothesis, game) pair until the gates in section 8 pass. Today **no pair passes**: KP3 and KP13 are blocked at S0, and LP3, LP13, LD6 and Mia are blocked earlier, at their neural prerequisites.

**Branch.** `claude/matched-cost-design`, created from 0fa825f (the head of #108). Read-only sources:
- the native search and S0 documents: `docs/native-search.md` (S1–S7) and `docs/native-s0-verification.md`;
- C5: `research/c-series` d6465c6 (`docs/c5-followups.md` §2–§4), and its independent native reproduction on `claude/native-envelope` (`docs/c5-caps-native.md`);
- the best-first reference #79: `experiments/sog-compiled-reference` 556fb9a;
- related network checkpoints: #78 (`experiments/sog-native-nnue`) and #76 (`experiments/sog-trained-nnue`);
- the calibration controller #105 (`research/calibration-controller` e576350) and the agreed S0 contract (comment 7386363357);
- the engine revision ledger on `claude/engine-subnormal-fix` (engine 0.1.1).

**Stub schema.** `results/matched-cost/schema/point.schema.json`.

## 0. Decisions in brief

1. **One hypothesis per comparison, everything else held fixed.** Each comparison varies exactly one factor. A factor that cannot be held fixed with existing artifacts is crossed instead, so its interaction is measured rather than confounded:
   - **H1 (network size).** Same native depth-first engine, horizon, τ, rule and deployment. Only the checkpoint changes, and the checkpoints share one training recipe.
   - **H2 (allocation).** A 2 × 2 factorial on LP3: allocation (depth-first, best-first) × network (#66 equilibrium-trained, #76 SoG-trained). Both networks have the same NegamixNNUE W64 architecture. The training distribution is the confounder #78 exposed, so it is crossed rather than fixed.
   - **H3 (envelope).** Same engine, network, horizon and τ. Only the acceptance and certification procedure changes. The exhaustive exact check is the control.
2. **Charge the complete decision cost, itemized.** The components are inference, strategic optimization, allocation (expansion), certification (amortized construction, evaluation and invalidation), correction, stitching or handoff, and binding dispatch. The offline exact score, one-time setup and network training are recorded but never charged.
3. **Three cost axes, never collapsed into one.** Wall time, total work and peak allocated memory each get their own Pareto curve:
   - wall time: single core, pinned, native inference;
   - total work: history visits, network evaluations and rows updated, kept as separate counts;
   - peak memory: from a counted allocator, with network bytes shown separately.
4. **Full-depth native PDCFR+ is a reference arm in every game and every plot.** It is tractable for all six games: Mia by its native backward induction over the turn DAG, the others by direct solves. The archived evidence says it dominates at these sizes. The harness is designed to locate where that stops being true, if anywhere.
5. **Native C++ inference on the measured path is required for any performance claim.** No Python crossing per seat update. The current depth-first neural path crosses into Python once per seat update (S6 `Provider`). Building a native evaluator is the main engineering prerequisite (section 13, item P3). NumPy inference remains acceptable for correctness runs only, as agreed on #105.
6. **Pre-registered predictions, primary endpoints and refutation criteria are fixed in section 11, before any run.** Several predictions expect depth-first *not* to win.

## 1. The three hypotheses

| | Varied | Held fixed | Primary endpoint |
| --- | --- | --- | --- |
| **H1** | Network capacity: a small incremental NNUE against a larger (wider; deeper once one exists) network | Engine and pin, allocation (balanced depth-first), horizon, τ = 1e-2, fixed S4 rule, deployment, training recipe and phase, training seed, inference backend | Wall time to reach the primary accuracy target, paired by training seed |
| **H2** | Allocation: depth-first (balanced native depth-limited PDCFR+ with exact acceptance) against best-first (SoG–PDCFR+ growing tree, #79) | Game (LP3), checkpoint bytes, inference implementation (one native NNUE for both, item P4), optimizer family (PDCFR+), exact beliefs, exact scorer | Wall time to target, per network and per training seed; the allocation × network interaction |
| **H3** | Certification: envelope-enabled acceptance (C5 trunk margins plus nested sublinear-envelope caps, guarded) against ordinary depth-first acceptance (exhaustive exact check at every frontier state) | Engine, network (or exact nested boundary), horizon, τ, selection rule, deployment | Certification work (history visits) at matched certified exploitability, with zero unsafe acceptances |

**Wording.** H1 is phrased as "capacity", not "depth".
- **What exists.** The compatible checkpoint families differ in accumulator and hidden width: #104's 128/32, 128/64, 256/32, 256/64 and 512/128. All have the same NegamixNNUE layer count.
- **What is missing.** No network with more dense layers exists in a chart-compatible format. The "deeper network" arm is a prerequisite (P9, open question Q1).
- **CVPN.** The #70 CVPN in the best-first reference is not a deeper network. It is a non-incremental MLP of about 11.7k parameters at width 64 (computed from `sog_selfplay_leduc.CVPN`; verify against the checkpoint). Its inputs are normalized range factors rather than chart features. It enters only as a best-first anchor to #79, as H1-BF in section 9.

## 2. Prior evidence the harness must preserve

The harness does not re-litigate these results. It reproduces each as a **control row**, so that any new claim is measured against them on the same pipeline.

| # | Evidence | Source | Control row in the harness |
| --- | --- | --- | --- |
| N1 | **Full depth beat every balanced depth-limited configuration** at matched work, wall time and comparable memory in Leduc, KP13 and LD6 (S1–S4). Leduc full depth reaches 0.437 mBB in 0.034 s and 3.97e6 visits; the best depth-limited run reaches 1.87 mBB in 6.8 s and 1e9 visits. With the network, full depth still wins by 4–120× in histories (S6d). | native-search S1, S6d | REF arm in every game; the depth-limited tabular arm (stored mode) |
| N2 | **Depth-limited memory savings were constant-factor only** (S5). With exact deployment the oracle is Θ(rows below). The only asymptotic option (running commitment, always-solve) measured 0.92–6.0× below full depth and cost 4.8–37× the work. | native-search S2, S5c | memory Pareto with the persistent / transient / network split |
| N3 | **In S6 the network was larger than the strategy tables it replaced.** Its parameters are 28× (Leduc) and 4.2× (LD6) the full-depth strategic tables, and 130–420× in KP. No end-to-end memory saving was realized. | native-search S6d | `network_parameter_bytes` reported next to every memory point; the full-depth table size drawn as a horizontal line |
| N4 | **The envelope results come from one game size and two seeds.** All are on S(4), seeds 7 and 11. Certification costs 1,680 visits against 502 avoided per decision (9 against 511), so it amortizes after about 3.3 decisions. Acceptance is 81.75% for the envelope and 0% for per-type caps. Every guard was shown to be necessary. | c5-followups §3; c5-caps-native §2–3 | the H3 S(k) scaling arm (k and seeds widened) before any native-game H3 run |
| N5 | **Uncorrected network continuations are unsafe.** They are up to 5.8× the oracle's exploitability, and break deterrence at Leduc obs 53 and LD6 obs 2. Network values never replace exact acceptance. | S6c | depth-first arms never deploy an unchecked network value; best-first counts those it does |
| N6 | **Training on the search distribution improved imitation, not acceptance.** Warm starts were the one positive lever. | S7b, S7e | warm-start variants are separate, labelled arms, never mixed into H1 |
| N7 | **A frozen equilibrium-trained NNUE degrades under best-first search.** #66 gives 1.88 mBB direct and 20.5 mBB at 1,000 simulations. The SoG-trained W64 (#76) reaches 0.49 / 0.43 mBB at 1,000 simulations. | #78, #76 | the H2 2 × 2 factorial |
| N8 | **Full-depth tabular remains the stronger compute baseline on Leduc** against best-first too. #79's best matched-wall point is 0.225 mBB (CVPN, 5 s) and 0.346 mBB (native NNUE, 5 s), against 0.437 mBB full depth at 0.034 s. | #79 | REF arm on the H2 plots |

## 3. Components

| Component | What it is | Where (pin) | Status for the harness |
| --- | --- | --- | --- |
| Core engine | Native depth-limited recursive PDCFR+, exact beliefs, nested equilibrium boundary, S4 fixed rule, running commitments, `stitch_accumulated` | `cpp/` at 78c19ed (tree 25906e9), engine 0.1.0 | exists; parity evidence in S1–S7 |
| Extension engine | LP13 rules (`LeducRanks<13>`), Mia (`MiaTurn`), generated search binding `negamix_search_ext`, `NativeNNUE`, streaming checks | `cpp-ext/` (0.1.0 pin: tree ce261dc at e7cfc5f; current tree 392f7bd at 0fa825f, same version string; see Q4) | exists; verified; no certification |
| Engine 0.1.1 | Exact rescaling of a subnormal range maximum in `set_ranges` | `claude/engine-subnormal-fix` b9ed664 / 2772904 | **separate, not migrated, not certified.** The harness refuses 0.1.1 until migration is coordinated (G-PIN). On 0.1.0 it counts subnormal-maximum events as a confounder (R10). |
| Best-first engine | SoG–PDCFR+ growing public tree, PUCT (c = 1.25, 50:50 mixture), continual re-solving with the per-iterate CFV gadget, native frontier, `LeducNNUE` (W64, latent cache per public observation) | `experiments/sog-compiled-reference` 556fb9a (implementation 1f550ca), its own `cpp/` tree 9e8f477 (#73 base, no `search/`), GCC 14.2 `-O3 -ffp-contract=off -fno-fast-math` | exists, **Leduc only** (three ranks hard-coded); frozen; read from a separate detached checkout, never modified |
| S0 driver | PLAN/RESULT adapter, pins, export, chart identity, `IncrementalNNUE`, trial rows, itemized `move_ns` | `training/native_s0_driver.py` | reused for its pin, export and parity code paths |
| Decision re-search | One exact budgeted invocation per public decision at explicit ranges | `training/decision_search.py` | reused for `resolve` deployment |
| Work accounting | Depth versus local iterations, error sources, `pareto`, `work_at`, `exploit_at` (measured points only) | `training/work_accounting.py` | reused; extended to multi-axis records |
| Selective search | Exhaustive-oracle `SelectiveSearch`, `ReducedSearch` (deferral) | `training/selective_expansion.py`, `selective_variants.py` | reused as the H3 control and the heuristic comparator |
| Streaming checks | `hold` and `replay` exact acceptance, counted allocation | `cpp-ext/include/negamix_ext/search/streaming_*.hpp` | optional H3 and memory arm; not wired into search (S8 ledger item 4) |
| C5 caps | Trunk margins, Theorem 2.4 slacks, sublinear envelope, guarded nested decisions | `claude/native-envelope` `training/c5_caps_native.py` (S(k) only) | **exists only for the synthetic S(k).** Native-game integration is P8. |
| Exact scorers | `ns.exploit` (core), the extension's exploit, #79's independent materialized best response, Mia's DAG interval | each pin | agreement gate G-SCORE |
| Gate checker (new) | Reads controller certificates, pins and parity evidence; refuses activation | `training/matched_cost_gates.py` (P11) | to build |
| Runner (new) | Executes arms under budgets, itemizes cost, writes schema records | `training/matched_cost_run.py` (P5–P7) | to build |
| Allocation counter (new) | `LD_PRELOAD` shim with resettable peak and current counters, identical for both engines | `cpp-ext/tools/alloc_counter.c` (P2) | to build |

## 4. Common inputs per game, and where they are not compatible

### 4.1 Checkpoints and engines per game

All paths are relative to the branch that archives them. Every checkpoint is pinned by SHA-256 in the run plan, as the S0 driver does.

| Game | Depth-first engine | Best-first engine | Full-depth reference | Checkpoints usable today (format) | Role |
| --- | --- | --- | --- | --- | --- |
| KP3 | core 78c19ed, `kuhn`, horizon d1 | none | native PDCFR+ (12 rows) | #104 `kuhn-negamix-equal-128-32` and `-256-64`, phases A–E, seeds 0/42 (controller `nnue_loop` format); S6 `negamix-nnue/q3/R-E/kuhn-{0,42}` | H1 primary pair: 128/32 vs 256/64 (13,240 vs 44,888 parameters) |
| KP13 | core, `kuhn13`, d1 | none | native PDCFR+ (52 rows) | #104 `kuhn13-negamix-equal-128-32` / `-256-64` A–E, seeds 0/42; S6 `q3/E/kuhn13-{0,42}` | H1 primary pair (21,640 vs 61,608 parameters); H3 first native game |
| LP3 | core, `leduc`, round cut | #79 native frontier | native PDCFR+ (288 rows) | #66 `quantal-logspace/E-quantal-log-1024/leduc-{0,42}`; #76 `sog-trained-nnue/seed-{0,42}/nnue-{0,128,512}.pt.gz`; #70 `sog-strategic-optimizer/checkpoints/{0,42}/cvpn-*.pt.gz`; #104 `lp3-negamix-equal-128-32` (Phase A only) | H2 (only game with both allocators); H1-BF anchor |
| LP13 | extension (core + `cpp-ext`), `lp13`, round | none | native PDCFR+ (5,148 rows, 166,349 histories) | #104 `lp13-negamix-equal-{128-32,128-64,256-32,256-64,512-128}`, Phase A only, seeds 0/42 | H1 ladder: the richest capacity ladder, but uncertified |
| LD6 | core, `ld6`, d2 | none | native PDCFR+ (3,240 rows) | #71 `ld6-nnue/E-uniform`, `E-quantal`, seeds 0/42; #104 `ld6-negamix-equal-256-64` | H1 (one width only: no pair yet); H3 scaling |
| Mia | extension `MiaTurn`, turn-DAG search (`mia_search.py`, Python orchestration; depth 1 is the only proper depth limit) | none | native backward induction over the 61-turn DAG | controller `mia_nnue*` (not NegamixNNUE chart format) | none until G2 and A pass and a Mia exporter exists |

### 4.2 Incompatibilities

| Dimension | Depth-first (core / extension) | Best-first (#79) | Consequence for the harness |
| --- | --- | --- | --- |
| **Units** | Chart units. KP and LD6 milli-native; LP3 and LP13 mBB/hand (1 BB = 2 chips); Mia cash, where mBB/hand = 2,000 × cash and the stakes are 0.5 ordinary and 1 Mia. Value head in pot units × `scale` (KP 2, Leduc 6.5, LD6 1). | Native docs report Negamix mBB/hand. #79's Figure 3 tables report **milli-chips = 2 × mBB/hand**. The value head is also × `game.scale`, with Huber training in BB. | One unit per game, stated in every record (`units`). Every best-first number imported from #79 is converted, and the conversion is recorded. |
| **Belief representation** | Explicit exact ranges per boundary type. The network normalizes on compatible types (dense-joint for Leduc). Zero counterfactual mass M = 0 means the value is ignored; zero own range with M > 0 means the value is used (it prices a deviation). | Exact range factors, each masked and normalized, then outer product × chance compatibility. A zero opponent range takes the SoG leaf mask. The gadget mixes the follow component 50:50 with the previous opponent realization. | The same checkpoint can receive different joint-belief inputs at zero or tiny ranges. G-INF-X tests both engines' input construction on identical (state, range) probes, including exact zeros and 1e-12. Differences are listed, not silently harmonized. |
| **Chart and layout** | `nnue_loop` chart (`Experiment`, `Setup`). Observation labels are public-state indices; rows are in chart order. | `belief_bootstrap_game.Benchmark('leduc')` features. Its 96 public observations are checked against the procedural chart by `sog_nnue_boundary.public_inputs`. | G-CHART: field-by-field identity of the two Leduc charts (observations, parents, actors, legal actions, chance, feature bags, vocabulary, scale). The #66 checkpoint already loads in both, which is evidence but not the gate. |
| **Checkpoint format** | Controller `nnue_loop` save format (cfg, setup, playing state dict), exported by `s0_export.py` | `.pt.gz` holding `{'playing': state_dict, Adam, replay, RNG, ...}`; `NegamixNNUE(len(vocab), 3, 3)` | An exporter `sog_checkpoint_export.py` (P4) writes #76's playing weights into the S0 export format, with SHA-256 of the source bytes. |
| **Inference path** | `IncrementalNNUE` (NumPy, verified) or `NativeNNUE` (`cpp-ext`, ≤ 1e-12), called from Python once per seat-update batch | `LeducNNUE` in C++: latent cached per public observation, fixed 256/64, one bulk call per deployment | Two native implementations of one network. G-INF-X requires their values and policies to agree to ≤ 1e-12 on all 96 observations and all probes. P3 removes the Python crossing on the depth-first side. |
| **Training targets** | #66: equilibrium-conditioned quantal log-space Phase E targets. #104: the controller recipe, phases A–E, equal BPV. | #76: SoG self-play queries with a 128-round simultaneous-RM+ finite continuation teacher. #70 CVPN: the same kind of teacher, but a different actor and architecture. | Targets are **compatible within H1** (one #104 recipe across widths) and **incompatible across H2's networks**. H2 therefore crosses network × allocation instead of claiming a fixed network. |
| **Deployment** | The complete-strategy average (`stitch_accumulated`, S2a) from one root invocation; or the prefix plus per-frontier-decision re-search (`resolve`) | Continual re-solving at every public decision, breadth-first, per hero, per resolver seed. The deployed agent is the uniform mixture over a declared finite seed set (realization-weight mixture). | Section 5.4 fixes the definitions. Both are scored by exact half-NashConv of the full deployed strategy. |
| **Optimizer** | PDCFR+ (α 2.3, β 0, γ 5), alternating | SoG–PDCFR+ (predictive DCFR+, fifth-power weights) in #79. The published SoG uses simultaneous RM+ (archived). | H2 uses PDCFR+ in both. A simultaneous-RM+ best-first anchor is reported but excluded from the H2 primary endpoint. |
| **Work counters** | `histories`, `nested_histories`, `provisional_histories`, `continuation_histories`, `rows_updated`, `nested_rows_updated`, `boundary_requests`, `neural_candidates/accepted`; setup visits included in materialized history counts (S1) | `history_visits`, `boundary_queries`, `expansion_visits`, `resolves`, `action_updates`, `backup_passes`, `inference_queries` | Mapped to the common units in section 5.2 by an audited adapter. Setup visits are split out on both sides. |
| **Engine pin** | 78c19ed (core); extension 0.1.0 tree | 556fb9a, its own `cpp/` | Every record carries both pins. A run whose pins differ from the plan is refused. |

## 5. Cost model

### 5.1 Complete decision cost, itemized

A **decision** is one search invocation at one public decision state, as in the agreed #105 budget definition. Every charged nanosecond and work unit is assigned to exactly one component, and the record checks that the components sum to the total (identity test).

| Component | Depth-first | Best-first | Envelope (H3) |
| --- | --- | --- | --- |
| `inference` | network forwards: accumulator updates, dense layers, heads | same (`LeducNNUE`) | – |
| `optimization` | prefix PDCFR+ rounds; nested PDCFR+ solves | strategic rounds over the growing tree | – |
| `allocation` | horizon bookkeeping; `deepen_at` and selection in selective variants | PUCT simulations, expansion visits | – |
| `certification.construction_amortized` | – | – | cap and margin construction ÷ the decisions it served (5.3) |
| `certification.evaluation` | exact acceptance checks (`Local.check`, provisional histories) | – (no exact acceptance) | cap evaluations plus trunk incremental passes |
| `certification.invalidation` | – | – | staleness detection, recomputation of moved siblings, re-certification |
| `correction` | cold exact corrective solves after rejected candidates; LP gadget repair if used | – | exact checks the caps could not accept |
| `stitching` | `stitch_accumulated`; per-decision assembly in `resolve` mode | gadget handoff, readout, cap messages | – |
| `dispatch` | Python and binding crossings on the measured path (must be ≈ 0 for performance claims) | the single bulk call | – |
| `other` | remainder; flagged if > 2% of the total | remainder | remainder |

**Not charged, but recorded under `not_charged`:**
- `score_ns`: the offline exact exploitability score;
- `setup_ns` and setup history visits: chart construction, forest discovery and materialization, module import, JIT, model load;
- `process_warmup_ns`;
- `training`: Adam steps, teacher queries and visits, wall seconds.

Training is a separate axis. A secondary table amortizes it over D decisions for D ∈ {1e3, 1e6}, but never in the primary endpoints.

### 5.2 Common work unit

Work is a **vector**, never a weighted sum:

| Unit | Definition (both engines) | Depth-first source | Best-first source |
| --- | --- | --- | --- |
| `history_visits.total` | one visit = one (hidden history, public node) touched by any charged traversal: forward, backward, check or regeneration. Setup excluded. | `histories + nested_histories + provisional_histories + continuation_histories` (+ decision invocations), minus setup visits, which are split out | `history_visits` + `expansion_visits` (audited: no double count) |
| `history_visits.<component>` | the same, split by the components of 5.1 | engine `Work` fields | `work` dict fields |
| `network_evaluations` | one forward at one public state with one pair of range vectors (both seats' outputs) | `nnue_evaluations` (`states_evaluated`) | `inference_queries` |
| `accumulator_row_updates` | feature rows added or removed incrementally | `NativeNNUE` counters | `LeducNNUE` cache-miss accumulator deltas (P4 adds the counter) |
| `dense_macs` | network_evaluations × the architecture's dense MACs per forward | computed from the architecture | computed |
| `rows_updated` | information-set rows whose regret or average changed | `rows_updated + nested_rows_updated` | `action_updates` ÷ actions per row (audited) |
| `public_expansions`, `resolves`, `interventions` | as named | driver counters | `expansion`, `resolves`; interventions = 0 by construction |

**Audit.** The counter mapping is verified on small cases by brute force: count visits with an instrumented reference traversal on KP3, LP3 round and S(4). Disagreement beyond the documented setup convention fails G-WORK.

### 5.3 Certification amortization

For a certificate c (one region's caps, or one trunk's margins):
- C_build(c): construction visits;
- C_inval(c): invalidation and re-certification visits;
- n(c): decisions it served before it was invalidated or the run ended;
- C_cap(d) and C_full(d): visits of decision d with caps and with the ordinary exact check.

Per-decision charged certification work is

  C_cert(d) = C_cap(d) + Σ_{c used by d} (C_build(c) + C_inval(c)) / n(c).

The break-even count is N* = C_build / (C_full − C_cap). On S(4) this is 1,680 / 502 = 3.3. Every H3 record reports n(c) quantiles, the invalidation count and N*. Runs are never charged at an assumed n; the realized n is used, and censored runs, where certificates outlive the run, divide by the realized decisions.

### 5.4 Deployed strategy, exactly

| Arm | Deployed strategy | Score |
| --- | --- | --- |
| Full depth | the PDCFR+ realization average (fade ((t−1)/t)^5) | exact half-NashConv, `ns.exploit` |
| Depth-first, `root` | the exact complete-strategy average: prefix average plus the realization-weighted continuations the updates used (S2a, `stitch_accumulated`). One invocation serves every public decision. | same |
| Depth-first, `resolve` | the prefix rows from the root invocation, plus one exact budgeted invocation per frontier public decision at the ranges the prefix induces (`DecisionSearch.deploy`, network candidate first, exact acceptance) | same |
| Best-first | for each resolver seed s in the declared set S, the complete two-seat policy built by continual re-solving in breadth-first order. The agent is the uniform mixture over S of **sequence-realization weights**, not behavioural rows (as #79). | exact half-NashConv of the mixture (primary); the mean of individual seed scores (secondary, an upper bound by convexity) |
| Direct policy | the network's policy head with own propagated ranges, no search | exact |

The set S is fixed before any run: |S| = 8 (seeds 0, 42, 1–6); seeds 0 and 42 reproduce #79. Best-first memory is that of one resolver run, because the mixture is a scoring device. Its construction time is reported per seed and summed over S, labelled. The primary comparison uses **per-seed** construction cost against the mixture score. The summed cost is the honest price of deploying the mixture as built, and is shown as a secondary curve.

### 5.5 Wall time and memory

- **Wall time.**
  - Single core (`taskset`, one CPU), `OPENBLAS_NUM_THREADS = OMP_NUM_THREADS = 1`, Release builds with `-O3 -ffp-contract=off -fno-fast-math` for both engines.
  - Thread CPU time is recorded next to wall time.
  - Load average is recorded before and after each sample. A sample with a 1-minute load above the gate threshold (planned 1.5, as S6d) is repeated, never dropped silently.
  - The nice level is recorded; it is not used as a correction.
- **Peak allocated memory (primary).**
  - A resettable counting allocator, loaded by `LD_PRELOAD` and identical for both engines (P2). It records `malloc/free/realloc/new/delete` current and peak bytes.
  - The baseline is reset just before the decision; the record is the peak above that baseline.
  - This covers native and Python allocations on the measured path alike, which the existing `test_streaming_memory` replacement `operator new` cannot do inside a Python extension.
- **Engine-accounted bytes (secondary).**
  - Depth-first: `Search.memory()`.
  - Best-first: a `memory()` added in the harness's wrapper (P2) from the frontier and cache sizes. Both are split into persistent and transient.
- **Network bytes.** Parameter bytes (float64) and the inference workspace are always reported separately. Every memory plot is drawn twice, with and without the network (N3).
- **Peak RSS** is reported and never used for claims: it is dominated by the interpreter (S1).

## 6. Measurement schema

One JSON record per measured point (`results/matched-cost/schema/point.schema.json`, `negamix.matched-cost/point/1`).

| Key | Content |
| --- | --- |
| `schema`, `run_id` | schema version; SHA-256 of the canonical run plan (as `calibration_state.identifier`) |
| `hypothesis`, `game`, `units` | H1, H2, H3 or REF; the game; the exploitability unit, `per_milli` and conversions |
| `arm.allocation` | `full-depth`, `depth-first`, `depth-first-selective`, `best-first`, `direct-policy` |
| `arm.network` | id, path, sha256, architecture (family, accumulator, hidden, dense layers, joint input), parameters, parameter bytes, dense MACs per forward, `training` (recipe, phase, seed, teacher, Adam steps, teacher visits, seconds), `certificate` (the controller stage ID, or null for an exploratory arm) |
| `arm.envelope` | `none`, `exhaustive-oracle`, `fixed-rule`, `deferral`, `per-type-caps`, `sublinear-envelope` |
| `arm.deployment_mode`, `arm.hyperparameters`, `arm.configuration_id`, `arm.tuning_split` | deployment as in 5.4; the full configuration; its index in the pre-registered grid; tuning or evaluation split |
| `provenance` | `core_pin`, `extension_pin`, `best_first_pin`, `engine_version`, `search_backend`, `inference_backend` (`native_cpp`, `python_dispatch_per_call`), `harness`; each with commit, tree hash, binary SHA-256 and build inputs |
| `gates` | gate id → {status, evidence}. A record is written only if every gate its hypothesis requires passed. |
| `seeds` | `training_seed`, `resolver_seeds`, `pair_key` |
| `budget` | `kind` (`wall-ceiling-ns`, `history-visits`, `rounds`, `simulations`, `trajectory-row`), `value`, `schedule_source`, `per_decision_budget_ns` |
| `deployed` | `definition`, `exploitability`, `exploitability_individual`, `exploitability_mean_individual`, `error_sources` (S8b: outer, deployment, local, leaf), `unchecked_network_values_deployed` |
| `cost.wall_ns` | `total`, `per_decision_max`, `inference`, `optimization`, `allocation`, `certification{construction_amortized, evaluation, invalidation}`, `correction`, `stitching`, `dispatch`, `other` |
| `cost.cpu_ns` | thread CPU time |
| `cost.work` | `history_visits{total, components}`, `network_evaluations`, `accumulator_row_updates`, `dense_macs`, `rows_updated`, `row_actions_updated`, `public_expansions`, `resolves`, `interventions` |
| `cost.memory` | `peak_allocated_bytes`, `engine_accounted`, `persistent_bytes`, `certificate_bytes`, `network_parameter_bytes`, `inference_workspace_bytes`, `peak_rss_bytes` |
| `certification` | `certificates_built`, `construction_visits`, `decisions_served`, `invalidations`, `recertification_visits`, `break_even_decisions`, `accepted`, `rejected_unsafe`, `rejected_conservative`, `oracle_verified`, `unsafe_acceptances` |
| `not_charged` | `score_ns`, `setup_ns`, `setup_history_visits`, `process_warmup_ns`, `training` |
| `host` | `cpu_affinity`, `nice`, `load_before`, `load_after`, `threads`, `repeat`, `interleave_position` |

**Validation**, before the atomic write, mirroring the S0 driver:
- the components sum to `total` within 1%;
- every counter is finite and nonnegative;
- the pins equal the plan's;
- the record's gates pass.

On failure, exit code 5 and no record. A refusal (gate not passed) exits with code 3 and a machine-readable reason, as the S0 contract does.

## 7. Per-game readiness and gating prerequisites

The controller status is from #105's archived dashboards: the primary `report/matrix.md`, plus `ld6-phase-c/matrix.md` (5bfc195), the latest LD6 lane.

| Game | G0 / G1 | A–E | S0 | Native rules and search | Inference parity | H1 | H2 | H3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KP3 | certified | **certified** (A–E) | **blocked**: native S8 evaluation not run | core 78c19ed | NumPy and C++ ≤ 1e-12 (S0 §13) | ready after S0 + P3; pair 128/32 vs 256/64 exists | no best-first engine | tabular H3a after P8; game too small to be informative (only d1 and d2 exist) |
| KP13 | certified | **certified** | **blocked**: S0 not run | core | ≤ 1e-12 | ready after S0 + P3 | no best-first engine | H3a after P8 (first native game); H3b after S0 |
| LP3 | certified | A certified, **B failed gate** | blocked (requires E) | core (`leduc`); best-first #79 | depth-first ≤ 1e-12; best-first `LeducNNUE` ≈ 6e-15 values, 4.1e-9 deployed policy; cross-engine parity not yet tested | inactive (neural prerequisite) | **inactive** (S0, G-CHART, G-INF-X, P3, P4) | H3a after P8; H3b inactive |
| LP13 | certified | **A failed gate** | blocked | extension (separate pin), `negamix_search_ext` | random-weight smoke ≤ 1e-8 only | inactive; the capacity ladder exists but is Phase A only | no best-first engine | H3a after P8 |
| LD6 | certified | A, B certified; **C failed gate** (ld6-phase-c) | blocked | core (`ld6`) | NumPy path verified; C++ not tested on LD6 checkpoints | inactive; only one #104 width | no best-first engine | H3a after P8 (largest frontier subtrees: max_b/B ≈ 0.7) |
| Mia | certified (DAG interval) | **A failed gate** (G2 direct above 1 mBB) | blocked | extension `MiaTurn`; turn-DAG search in Python; no S0 route | no NegamixNNUE export (separate `mia_nnue` stack) | inactive | no best-first engine | inactive (a turn-DAG cap design would be new research) |

**Neural prerequisites** (Codex, #105): LP3, LP13, LD6 and Mia all have unfulfilled neural prerequisites for S0. KP3/KP13 integration is independent of LD6 Phase C. The harness therefore schedules **KP3 and KP13 first** for H1 and H3, and **LP3** for H2 once its chain completes.

## 8. Gates

A gate checker (P11) evaluates every gate from archived evidence and writes its verdict into each record. A failed gate makes the runner refuse with exit code 3, mapped to Blocked. The harness has no override: smoke tests use a separate `--smoke` mode whose records are marked `certifiable: false` and excluded from every report.

| Gate | Condition | Evidence |
| --- | --- | --- |
| **G-PIN** | The core engine paths are byte-identical to 78c19ed, with binary SHA-256, configured-from and up-to-date build evidence (as `engine_pin`). Extension games pin the extension tree (not the version string). The best-first engine runs from a detached checkout of 556fb9a with tree 9e8f477. Engine 0.1.1 is refused. | S0 `engine_pin`, `extension_pin`, plus a new `best_first_pin` |
| **G-S0(g)** | #105 reports S0 **Certified** for game g (which requires A–E on both seeds) | controller certificate files |
| **G-NET(n)** | Checkpoint n is frozen with its SHA-256, and has a controller A–E certificate on both seeds, **or** is declared exploratory, in which case its records are excluded from primary endpoints | controller stage IDs; #104 manifests |
| **G-INF(n)** | Native C++ inference of n matches the verified NumPy path and the PyTorch full recompute to ≤ 1e-12 at every public state and range probe (including exact zeros and 1e-12) | `test_native_inference`-style export parity |
| **G-INF-X** (H2) | For each H2 checkpoint, depth-first `NativeNNUE` and best-first `LeducNNUE` agree to ≤ 1e-12 in values and policies on all 96 observations and probes, with identical belief inputs or a documented, tested difference | P4 cross-parity test |
| **G-CHART** (H2) | `Benchmark('leduc')` and the `nnue_loop` Leduc chart are field-identical | P4 chart test |
| **G-SCORE** | All exact scorers used agree to ≤ 1e-12 on three fixed profiles per game | the S0 units check, extended to #79's scorer |
| **G-WORK** | The counter mapping (5.2) is verified against brute-force visit counts on KP3, LP3 round and S(4) | P1 audit tests |
| **G-NATIVE** (any performance claim) | `provenance.inference_backend.native_cpp = true` and `python_dispatch_per_call = false` on the measured path; `cost.wall_ns.dispatch` < 1% of the total | P3 |
| **G-ORACLE** (H3) | The envelope implementation reproduces F2/F3 on S(4) and has passed the stress suite (ST1–ST5) on the target game's own fixtures: **zero unsafe acceptances and zero soundness violations**, every acceptance post-checked by the exhaustive oracle. Any selective variant also passes the S8d differential against `SelectiveSearch`. | c5-caps-native suite, ported (P8) |
| **G-TIME** | The host-condition protocol of 5.5 holds for every timed sample | `host` block |

**Activation per hypothesis and game:**

| Hypothesis | Required gates |
| --- | --- |
| H1 on g | G-PIN, **G-S0(g)**, G-NET (both networks, or the second declared exploratory), G-INF (both), G-SCORE, G-WORK, G-NATIVE, G-TIME |
| H1-BF (LP3 best-first, CVPN vs #76) | G-PIN, G-S0(LP3), G-INF (NNUE side), G-SCORE, G-WORK, G-NATIVE, G-TIME. CVPN is exploratory, not a NegamixNNUE checkpoint. |
| H2 (LP3) | G-PIN, **G-S0(LP3)**, G-INF and **G-INF-X** for #66 and #76, **G-CHART**, G-SCORE, G-WORK, G-NATIVE, G-TIME |
| H3a, tabular (exact nested boundary, no network) on g | G-PIN, **G-ORACLE(g)**, G-SCORE, G-WORK, G-TIME. Not neural, so G-S0 does not apply. Performance claims are about certification work only. |
| H3b, neural, on g | everything in H3a, plus G-S0(g), G-NET, G-INF, G-NATIVE |
| REF (full depth) | G-PIN, G-SCORE, G-TIME. It runs alongside every active pair. |

## 9. Experiment matrix

Budgets are fixed by a **separate timing calibration** that is never scored. As in #79, the largest fixed schedule whose per-seed median fits each ceiling is chosen. The planned wall ceilings are {0.1, 0.25, 0.5, 1, 2.5, 5, 10} s per complete deployed strategy. Work budgets are {1e5, 1e6, …, 1e10} history visits, as measured-point ladders. Timing uses five interleaved repeats per point (ABBA order across arms); the median is reported with its range.

### H1: network capacity, same depth-first search

| Factor | Levels |
| --- | --- |
| Game | KP3, KP13 (first); LP3, LP13, LD6 when gated |
| Network | small: #104 128/32; baseline: 256/64; large: 512/128 (exists only for LP13); deeper: P9 (if built). All from one recipe (`negamix-equal`), phase E (A for an exploratory LP13 run), the same lane. |
| Training seed | 0, 42 |
| Search | S0 defaults: KP d1 (256 / 16 nested iterations), LP3 and LP13 round, LD6 d2 (32 / 4); τ = 1e-2; fixed S4 rule; `forget`; materialized |
| Deployment | `root` (primary); `resolve` (secondary) |
| Anchors | REF full depth; depth-limited stored mode (no network); direct policy of each network; the S6 checkpoints (`q3` lineage) as a cross-lineage check |
| Size | per game: 3 networks (KP: 2) × 2 seeds × 2 modes × ~12 trajectory rows × 5 repeats, plus anchors |

### H1-BF: network in best-first (LP3, anchor to #79)

The SoG-trained NNUE W64 #76 against CVPN #70 in the **same native frontier**. #79's matched-wall table mixed engines (materialized Numba CVPN against native-frontier NNUE). Exploratory; reported apart from H1.

### H2: allocation × network (LP3)

| Factor | Levels |
| --- | --- |
| Allocation | depth-first `root`; depth-first `resolve`; best-first SoG–PDCFR+ (#79 defaults: c = 1.25, 50:50 mixture, per-iterate CFV handoff) |
| Network | #66 `E-quantal-log-1024` (equilibrium-trained); #76 `nnue-512` (SoG-trained). Same NegamixNNUE W64 architecture, one native inference implementation (G-INF-X). |
| Training seed | 0, 42 (both exist for both checkpoints) |
| Resolver seeds (best-first) | S = {0, 42, 1, …, 6} |
| Budgets | wall ceilings as above; work ladders; simulations {0, 33, 100, 300, 1,000, 3,000}; outer rounds to 4,096 |
| Anchors | REF full depth; direct policy; CVPN best-first; simultaneous-RM+ best-first; tabular best-first (#79's tabular control) |
| Size | 3 allocations × 2 networks × 2 seeds × 7 ceilings × (8 resolver seeds for best-first) × 5 repeats. Roughly 1–2 CPU-hours at ≤ 10 s per point, plus exact scoring. |

### H3: envelope versus ordinary acceptance

| Stage | Game | Arms (same engine and boundary) | Seeds and sizes |
| --- | --- | --- | --- |
| H3-0, scaling of N4 | S(k), synthetic, exact oracle | per-type caps; sublinear envelope; exhaustive recomputation | k ∈ {4, 5, 6, 8}; instance seeds 7, 11 and 8 more; change distributions: random, upstream-range (ST1), multi-region (ST3), repeated reuse (ST5) |
| H3a | KP13, then LP3, LD6 | ordinary: exhaustive `SelectiveSearch`; S4 fixed rule; S8d deferral (`ReducedSearch`, heuristic, oracle re-search); envelope (trunk margins + nested sublinear envelope, guarded) | exact nested boundary; deterministic; contexts: (i) outer rounds; (ii) `resolve` deployment; (iii) selective search between certificates |
| H3b | as H3a, after S0 | the same four arms with the network candidate first | training seeds 0, 42 |

### REF

Full-depth PDCFR+ for 2^0 … 2^14 rounds in every game. Materialized and procedural are both reported, because they trade memory against time (S1: LD6 full depth is 34 MiB materialized and 1.8 MiB procedural). Mia uses the native backward induction at 64 … 4,096 rounds per turn, with the DAG interval as its score.

## 10. Statistics and fairness

- **Pairing.** Records are paired on `pair_key = game | training seed | budget index | target`. Every comparison is within-pair. Depth-first is deterministic given a checkpoint, so its only replication is the training seed. Best-first adds resolver seeds, compared by paired bootstrap over S (as #79's paired caps).
- **Matched accuracy targets** (`work_at`, measured points only, no interpolation; a target not reached is **censored** and reported as such):

  | Game | Targets | Primary |
  | --- | --- | --- |
  | KP3, KP13 | 10, 1, 0.1, 0.01 milli | 1 milli (#105 gate) |
  | LP3, LP13 | 30, 10, 3, 1, 0.3 mBB/hand | 1 mBB/hand |
  | LD6 | 10, 5, 3, 1 milli | 1 milli |
  | Mia | 30, 10, 3, 1 mBB/hand | 1 mBB/hand |

  The matched-budget view (`exploit_at`) is reported alongside.
- **Decision rule.** An arm "dominates" at a target when its cost is lower **in both training seeds**, and for best-first when the paired 95% bootstrap interval over S excludes zero. Primary endpoints:
  - H1: wall time to the primary target;
  - H2: wall time to the primary target, per network;
  - H3: certification history visits at matched certified exploitability.

  Everything else is secondary and labelled.
- **Warm-up policy.**
  - Strategic warm-up is zero: cold start, the #105 reference. A declared warm-up variant is charged, as in the S0 driver.
  - Process warm-up is one untimed run of identical shape (caches, page faults, JIT) before each timed block, recorded in `process_warmup_ns`.
  - Network training is never warm-up; it is the separate axis.
- **Hyperparameter fairness.**
  - Each method gets a **pre-registered grid of equal cardinality** (planned 12 configurations each):
    - depth-first: horizon, nested iterations, check interval, rounds per row, `root` / `resolve`;
    - best-first: PUCT c, mixture weight, simulations, handoff (per-iterate / profile);
    - envelope: ε split policy λ, refresh of w0.
  - **Tuning split:** configurations are chosen on training seed 0. Primary endpoints are evaluated on seed 42, then the roles are swapped and both are reported.
  - The **published or default configuration** of each method is always reported unaltered (S0 `DEFAULTS`; #79 defaults).
  - The **whole configuration cloud** is plotted. The Pareto frontier over all configurations is labelled "optimistic, best-of-grid" for every method alike.
  - Tuning CPU time is recorded per method and matched within 20%.
- **Multiple comparisons.** Only the three primary endpoints carry claims. Each game–hypothesis cell reports its verdict separately. No pooled claim across games.

## 11. Pre-registered predictions

Each prediction states where and why, what supports it and what refutes it. It also names the diagnostic that locates the mechanism. The predictions come from the archived evidence in section 2. Some of them **expect the depth-first side to lose**.

### H1: small incremental NNUE versus a larger network (same depth-first search)

| # | Prediction | Supports | Refutes | Mechanism diagnostic |
| --- | --- | --- | --- | --- |
| P1.1 | Per evaluation, on the native path, 128/32 costs less than 256/64 by roughly the dense-MAC ratio (KP3 13,240 vs 44,888 parameters) | inference-only time ratio ≥ 1.5 | ratio ≤ 1.1: dispatch- or accumulator-bound | `inference` ns per `network_evaluations`; `dense_macs`; `accumulator_row_updates` |
| P1.2 | KP3/KP13 (low rejection in S6; KP13 0.03): the small network dominates end to end at every target, because exact acceptance rarely converts its extra error into corrections | lower wall time to 1 milli in both seeds | 256/64 reaches 1 milli at ≤ the small network's wall time in either seed | `interventions` and `correction` share per network |
| P1.3 | LP3/LP13 (S6 Leduc rejection 0.57–0.92 across cuts, 0.92 at the round cut) and LD6 (0.23–0.43, but its largest subtree is never accepted): the end-to-end difference between networks is ≤ 1.2× either way, because cost is dominated by exact corrections (nested solves), not inference. Both lose to REF at every target ≤ 10 units. | `correction` share ≥ 60% for both networks, and |log cost ratio| ≤ log 1.2 | the larger network cuts interventions by ≥ 30% and total wall time by ≥ 1.5×: capacity, not inference cost, is the bottleneck, and "small suffices" is refuted for that game | the S8b error sources; intervention rate against network value error at the queried ranges |
| P1.4 | Memory: the small network lowers peak memory, but in every game the network alone stays ≥ the full-depth strategic table (N3). Depth-limited plus network does not beat full depth in peak memory. | the network-included memory Pareto is dominated by REF | some network arm's peak allocated memory < REF's at a matched target | `network_parameter_bytes` against the full-depth table bytes |

### H2: depth-first versus best-first, same network (LP3)

| # | Prediction | Supports | Refutes | Mechanism diagnostic |
| --- | --- | --- | --- | --- |
| P2.1 | **Interaction dominates the main effect.** With #66, depth-first is ≤ best-first in exploitability at matched wall for ceilings ≥ 1 s, because depth-first never deploys unchecked network values and #66 degrades under best-first (N7). With #76, best-first < depth-first at ≥ 1 s. | both directions hold in both training seeds | the same allocation wins with both networks at ≥ 4 of 7 ceilings: a main effect, which then answers H2 for LP3 | `unchecked_network_values_deployed` (best-first), `interventions` (depth-first); the head-substitution logic of #78 |
| P2.2 | At the **1 mBB target**, best-first with #76 reaches it (it did at ≥ 1,000 simulations) and depth-first `root` with either network is **censored** within 1e10 visits (round cut: 5.86 mBB at 4.6e8 visits in S6d) | as stated | depth-first reaches 1 mBB with either network | the S8b error split: outer against deployment error; boundary-cut structure |
| P2.3 | At **loose targets (≥ 30 mBB)** depth-first `root` can win in wall time, because one root invocation serves all 96 public decisions while best-first resolves at each | depth-first lower wall-to-30 mBB with #66 in both seeds | best-first lower at 30 mBB with both networks | `resolves` and per-decision `allocation` share |
| P2.4 | REF dominates both allocations at every target ≤ 10 mBB (N8) | REF lower on all three axes | either allocation reaches a target ≤ 10 mBB at lower wall time **and** lower work than REF: the first point where search allocation beats tabular solving on LP3 | – |

**Reading of H2.**
- **"Depth-first allocation has an advantage on LP3"** is supported only if its frontier dominates best-first at ≥ 2 of the 5 targets **with both networks**.
- **Refuted** if best-first dominates at all targets with both networks.
- **Anything else** is reported as conditional on the network's training distribution, which is the expected outcome (P2.1).

### H3: envelope-enabled versus ordinary depth-first

| # | Prediction | Supports | Refutes | Mechanism diagnostic |
| --- | --- | --- | --- | --- |
| P3.1 | S(k) scaling (H3-0): the envelope stays sound (0 unsafe acceptances, all k and seeds), acceptance ≥ 50% for random R1 changes, per-type caps ≤ 10%, and the break-even N* stays ≤ 5 as k grows | all four hold in ≥ 80% of instance seeds per k | any unsafe acceptance under the guards (a soundness bug, which stops H3), or median N* > 10 at k = 8 | `rejected_conservative` against ratio distance from w0; N* against k |
| P3.2 | **Outer CFR rounds (context i): no saving.** Nested PDCFR+ changes the defender's strategy inside every region every round, which violates the cap validity condition. Caps are therefore invalidated before they serve N* decisions. | median n(c) < N* and envelope certification work ≥ 0.9 × ordinary | envelope certification work ≤ 0.5 × ordinary at a matched certified target | `invalidations`, n(c) quantiles |
| P3.3 | **Resolve-mode deployment and selective search (contexts ii and iii): savings appear** where continuations are committed between decisions and only the trunk moves (Proposition 2.5: only one seat's caps need revisiting) | ≥ 2× less certification work at a matched certified target, 0 unsafe acceptances, in both KP13 and LP3 | ≤ 1.1× saving, or any unsafe acceptance | n(c) against N*; moved-sibling recomputations (ST1 cost: 29 against 389 visits) |
| P3.4 | The envelope's memory is negligible (40 B per region on S(4)) against the saved traversal; peak memory does not change measurably | `certificate_bytes` < 1% of the peak | `certificate_bytes` ≥ 10% of the peak | – |
| P3.5 | Against S8d deferral (a heuristic plus oracle re-search), the envelope accepts fewer states early but needs no oracle re-search. Total certified work is within 1.5× either way. | as stated | the envelope beats deferral by > 3×, or loses by > 3× | `deferred` against `oracle re-search` visits |

### Scaling: where an advantage would first emerge

Across KP3 → KP13 and LP3 → LP13, REF is predicted to dominate depth-limited arms in wall time and work at every target, as in N1. The harness reports, for each game, the **largest target at which some non-REF arm beats REF on any axis**. The first game where this happens is the precise "where". Its itemized cost and S8b error split are the "why". If no game shows it, that is the result.

## 12. Risks and confounders

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | The network's training distribution matches one allocator (#76 is SoG-trained; #66 equilibrium-trained) | H2 is a 2 × 2 factorial; the interaction is a primary readout |
| R2 | Two different native NNUE implementations (latent cache per observation against incremental parent deltas) | G-INF-X; per-evaluation microbenchmark of both on identical queries; inference itemized; preferably one shared implementation (P4) |
| R3 | Python dispatch dominates depth-first neural wall time (S6: provider share 71–97% in KP and Leduc) while best-first runs one bulk C++ call | G-NATIVE blocks performance claims until P3; `dispatch` is itemized in every record |
| R4 | Hidden setup costs counted on one side only (materialized history counts include setup, S1) | setup split out on both sides; G-WORK audit |
| R5 | Unit errors (milli-chips against mBB; Mia cash) | `units` in every record; G-SCORE; conversions recorded |
| R6 | Best-first randomness against depth-first determinism; seed-mixture deployment | a declared finite S, exact mixture score, per-seed and summed construction cost both reported |
| R7 | Schedule selection leaking outcomes | schedules fixed by a separate, unscored timing calibration (as #79) |
| R8 | Host contention (other agents on the machine) | pinned single core; load gate; interleaved repeats; samples repeated, not dropped |
| R9 | Rare and zero-range typed errors invisible to scalar accuracy (S6c: tiny-range errors up to 3.75 BB in Leduc) | exact acceptance in depth-first; best-first records unchecked deployments; forced-entry deterrence diagnostics (Leduc obs 50/53, LD6 obs 2) on every final deployed profile |
| R10 | Engine 0.1.0 subnormal-maximum defect (NaN, treated as unreached) | count events where a range maximum is subnormal; a nonzero count is flagged; no migration to 0.1.1 without coordination |
| R11 | Envelope validity conditions broken silently in CFR contexts | guards refuse stale caps (by value or version stamp); G-ORACLE post-checks every acceptance in all pilot runs |
| R12 | Small-game bias: everything fits in cache, and full depth is cheap | the scaling axis (KP3→KP13, LP3→LP13, S(k)); per-game verdicts only |
| R13 | Checkpoint lane mismatch: the certified lane against capacity-ladder lanes | G-NET records the controller stage ID; uncertified arms marked exploratory |
| R14 | Memory measurement differences between engines | one `LD_PRELOAD` counter for both; engine-accounted bytes secondary; RSS never used |
| R15 | Garden of forking paths in hyperparameters | equal pre-registered grids; tuning/evaluation split by seed; defaults always reported; whole cloud plotted |
| R16 | Extension version string unchanged (0.1.0) while its tree moved (ce261dc → 392f7bd) | pin by tree hash (G-PIN); see Q4 |

## 13. Implementation plan

Effort is in focused engineer-days and excludes compute. Ordering follows the gates: what unblocks KP3/KP13 first.

| # | Item | Depends on | Effort |
| --- | --- | --- | --- |
| P0 | Schema finalization; record writer with validation, atomic write and exit codes 3/5 | – | 0.5 d |
| P1 | Counter adapters (depth-first `Work` and driver rows; #79 `work` dicts) into section 5.2's units; brute-force audit tests (G-WORK) | P0 | 1.5 d |
| P2 | `LD_PRELOAD` allocation counter with reset/peak entry points; best-first `memory()` wrapper; tests against `test_streaming_memory` numbers | – | 1.5 d |
| P3 | **Native evaluator:** `NativeNNUE` as a C++ `RangeEvaluator` in the extension's generated search binding, so no Python runs per seat update; bitwise or ≤ 1e-12 parity with the `Provider` path on KP3/KP13/LP3; new extension version (core pin unchanged) | – | 3–4 d |
| P4 | #76 checkpoint exporter into the S0 export format; G-CHART and G-INF-X tests (`NativeNNUE` against `LeducNNUE`); `LeducNNUE` accumulator counters, added in a harness-side copy, never on the frozen branch | P3 | 2 d |
| P5 | Depth-first runner: budgets (wall ceilings, work ladders), `root` / `resolve`, itemized timers, S8b error split | P0–P3 | 2 d |
| P6 | Best-first runner: drives #79 from a detached read-only checkout at 556fb9a; seed-mixture scoring; schema records | P0–P2, P4 | 2 d |
| P7 | REF runner (all games, both topologies; Mia backward induction) | P0 | 0.5 d |
| P8 | **Envelope for native boundary states.** Caps in counterfactual units per boundary type; trunk margins over the prefix best response; nested envelope; guards; exhaustive oracle post-check; F2/F3 and ST1–ST5 ported per game; the S(k) scaling harness (H3-0) | P1 | 6–9 d (research-grade) |
| P9 | Deeper-network variant: architecture option and controller training with the identical recipe (owned by the controller; certification through #105) | Q1 | 2 d code; training compute separate |
| P10 | Report: three Pareto plots per game (wall, work, memory, with and without the network), matched-target tables with censoring, paired statistics, itemized stacked bars, prediction verdict table | P5–P7 | 2 d |
| P11 | Gate checker: reads controller certificates and matrices, pins, parity outputs; refuses activation | P0 | 1 d |

The total is about **24–28 engineer-days**. The KP3/KP13 H1 path (P0–P3, P5, P7, P10, P11) is about 12 days. It can be built now and stays inactive until KP S0 is certified.

## 14. Open questions

1. **Q1, the deeper network.** Should "deeper" mean extra dense layers in NegamixNNUE, trained by the controller with the identical recipe (P9)? Or is the existing width ladder (128/32 → 256/64 → 512/128) the intended H1 contrast? Today no deeper chart-compatible checkpoint exists.
2. **Q2, H2's networks.** #66 and #76 are not controller-certified (#76's direct policy is 233–347 mBB). Is it acceptable that H2 requires G-S0(LP3) for the engine, and treats both H2 networks as frozen, pinned and parity-checked but exploratory under G-NET?
3. **Q3, best-first beyond LP3.** H2 exists only on LP3. Is a best-first port to KP13 or LP13 in scope? It would break #79's freeze, so it would have to be a new reference with its own parity.
4. **Q4, extension versioning.** The extension's tree moved after e7cfc5f (NativeNNUE, streaming, binding), but its version string is still 0.1.0. Should P3's evaluator bump the extension version, with plans pinning the tree?
5. **Q5, the per-decision budget.** The #105 `decision_budget` PLAN key is still a proposal. Should the harness adopt the same versioned key for its per-decision ceiling, so that records and S0 RESULTs share one budget definition?
6. **Q6, best-first cost.** For a seed-mixture deployment, should the primary cost be per seed (proposed) or summed over S?

Boost Software License 1.0.
