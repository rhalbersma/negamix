# Native S0 verification

This branch, `claude/native-s0-verification`, is based on `claude/native-search-s7` at 78c19ed, the S7 head the calibration controller pins as `S8_REF`. It adds the native S0 adapter for the calibration controller of PR #105 (`research/calibration-controller`, read at deda698 and 69cadce; `search_stage` is identical in both). It also adds verification harnesses for native S0. The engine itself is not changed.

Codex's code is only read: imported from a separate sparse, detached checkout, or shown with `git show`. Nothing on `research/*` is modified.

## 1. The `--s0-driver` adapter (`training/native_s0_driver.py`, `training/s0_export.py`)

### Contract, as `search_stage` checks it

`python training/native_s0_driver.py PLAN RESULT`

**PLAN** must have exactly these keys: `game`, `parent`, `target`, `s8_revision`, `workspace`, `seats` (2), `seeds` ([0, 42]), `window`, and `checkpoints` (`{seed: {path, sha256}}`, with paths relative to `workspace`). One optional key is accepted, **`decision_budget`**: `{"version": 1, "move_budget_ns": <finite > 0>, ...}`, the versioned per-public-decision budget. It is a **proposal**: the controller has no such key yet (checked read-only at `research/calibration-controller` e8f3c32). See section 17.

**RESULT** carries:

| Key | Value |
| --- | --- |
| `request_id` | `identifier(PLAN)`: SHA-256 of `json.dumps(PLAN, sort_keys=True, separators=(',', ':'), allow_nan=False)`. Copied byte for byte from `calibration_state.canonical` and tested against the controller's own function. The controller hashes the plan before writing it and the driver hashes it after reading it back. The two agree because the seed keys `0` and `42` sort the same as integers and as strings, and JSON round-trips Python floats exactly. |
| `engine_revision` | `78c19ed08e9e5faee0ca6f3327a6c627feba3941` |
| `backend` | `native-c++` |
| `range_mode` | `explicit` |
| `optimizer` | `pdcfr+` |
| `parity` | `policy_max_abs`, `value_max_abs`, `incremental_accumulator_max_abs`: the worst over both seeds. Per-seed details are also included. |
| `move_budget_ns` | finite: the PLAN's `decision_budget.move_budget_ns`, echoed (`budget.source = plan`, certifiable), or else the driver configuration's value, marked as a smoke-test override (`budget.smoke_override = true`, `certifiable = false`) |
| `trials` | `{seed: [row]}`. Each row has `fit` (1, 2, … consecutive, as `window_result` requires), `exact_deployed`, `move_ns`, `public_expansions`, `private_histories`, `regret_updates`, `nnue_evaluations`, `peak_bytes`, `persistent_bytes` and `interventions`, plus `rounds` and `load`. |

The result also records:
- the configuration and τ;
- `protocol`: the row semantics, starting state, carry-over, rounds per invocation, warm-up (charged) and the paired gate;
- `budget`: the plan field echoed, the measured maximum `move_ns`, and the itemized decision cost;
- `provenance`: the search backend and the inference backend, independently;
- the engine-pin evidence, checkpoint provenance, the controller revision used for the export, and peak RSS;
- `units` (stakes);
- a `semantics` block that defines every counter.

**Exit codes** (agreed on #105):

| Code | Meaning | RESULT |
| --- | --- | --- |
| 0 | report written, after validating against the request (`validate`: request binding, seeds, consecutive rows covering the window, finite nonnegative work) | written atomically |
| 2 | usage error | none |
| 3 | documented refusal; the controller maps it to **Blocked**. The reason is machine-readable: one JSON line on stderr (`{"s0_driver": "refused", "exit": 3, "reason", "type", "request_id"}`) and the same record in `RESULT.refusal.json` | none |
| 4 | unexpected internal error (any other exception), with a JSON line on stderr | none |
| 5 | the produced report does not validate against the request (malformed), with a JSON line on stderr | none |

A timeout is the controller's own (`subprocess.run(timeout=...)`) and leaves no RESULT. A stale `RESULT.refusal.json` is removed at the start of every run. RESULT is never written unless it validates, so nothing malformed or stale is cached under the plan's identifier.

**Refusals.** These cases exit with code 3 and write no RESULT:
- a plan with a different key set;
- a revision other than the pinned engine;
- an unsupported game (`lp13` and `mia`, which have no native rules in the engine);
- a checkpoint outside the workspace or with a wrong SHA-256;
- an engine-pin failure;
- a chart mismatch;
- an exploitability-unit mismatch.

No RESULT is written, so the controller never caches a stale report under the plan's identifier. **Agreed (#105):** the controller maps exit code 3 to `Blocked`, preserving the reason. The former `on_refusal = blocked` option, which wrote a RESULT with `backend: none`, is removed: such a report would not validate against the request.

### Steps

1. **Engine pin.**
   - The adapter lives in commits newer than 78c19ed but never changes the engine.
   - The driver checks that 78c19ed is an ancestor of HEAD, and that every engine path is identical to 78c19ed in the working tree, with no untracked files. The engine paths are `cpp/`, `native_search.py`, `neural_boundary.py`, `negamix_nnue.py`, `nnue_loop.py`, `closed_loop_cfr.py` and `generic_leduc_games.py`.
   - **Binary** (`build_evidence`):
     - the module's SHA-256 is recorded, and must equal a configured pin (`contract.binary_sha256`) when one is given;
     - its CMake build tree must be configured from this checkout's `cpp/` (`CMAKE_HOME_DIRECTORY`);
     - the build graph must be up to date for the module's target (ninja dry run: "no work to do");
     - the toolchain and build inputs (compiler id and version, build type, flags, generator, Python executable, Python and NumPy versions) are recorded.
   - The modification-time check ("built after the sources") is kept only as a sanity check. Timestamps alone have limited provenance value.
   - It records HEAD, the `78c19ed:cpp` tree hash, `source_equal`, and the binary evidence. The adapter's own commit and file SHA-256s are under `provenance.search_backend.adapter`.
2. **Export with the checkpoint's own code** (`s0_export.py`, run under `python -I` with only the controller's `training/` on the import path).
   - Reads the checkpoint (`nnue_loop` save format: cfg, setup, playing state dict).
   - Builds the chart with `NNUELoop(Experiment(**cfg), Setup(**setup))`, and rebuilds `NegamixNNUE` from the state-dict shapes (accumulator, width, joint input), so non-default widths load.
   - Computes the reference outputs at every public state for five deterministic range probes: uniform; Dirichlet(1) with seeds 0–2; and a probe with exact zeros and 1e-12 entries. The outputs are the full-recompute accumulators (`EmbeddingBag` plus bias, before CReLU), the value head and the policy head.
   - Computes the exploitability of two test profiles in the chart's units.
3. **Chart identity.**
   - The engine's chart for the mapped game (`lp3` → `leduc`, the others unchanged) must equal the checkpoint's chart exactly. The compared fields are public states, rows, ranks, seats, public parents, depths, legal actions, chance compatibility, counts, sparse features, vocabulary and scale.
   - `ns.exploit` must equal the chart's `exploit` on both test profiles to within 1e-12, so `exact_deployed` is in the units of the controller's `target` (`units_per_milli` × milli).
   - **Verified:** the charts Codex's code builds for `lp3`, `ld6` and `kuhn13` equal the engine's charts. Parity on those exports is at most 6e-15.
4. **Inference: `IncrementalNNUE`.**
   - A float64 NumPy NegamixNNUE.
   - Its feature-transformer accumulators are maintained incrementally along public parent edges: child = parent + added − removed feature rows, per perspective, with multiset differences.
   - The search uses it as the forward pass of the S6 evaluator (`FrozenNetwork.values` and `reconstruct`).
   - Parity is measured against the controller's PyTorch full recompute at every public state and probe. Values are compared in rule units (×scale) on compatible types only; policies on all entries.
5. **Trials.**
   - Per seed, the S6 neural-check search runs: fixed S4 rule, τ = 1e-2, materialized topology, nested PDCFR+. Every network candidate is accepted only by the exact conditional saddle-gap check; otherwise a cold exact correction runs. Running commitments are on.
   - Rows: `window + rows_before_window` rows (`rows_before_window` defaults to `window`). These are reported trajectory rows, not warm-up. Each row is one search invocation at the root public decision (`rounds_per_row` outer rounds, then deployment of the full profile), followed by an exact score of the full deployed strategy.
   - Strategic warm-up (`warmup_rounds`) defaults to **0**, which is the cold-start reference. Any declared warm-up is run before row 1 and **charged**: `protocol.warmup_charged`, and the `cumulative_*` keys start with it.
   - Rows carry per-invocation and cumulative (`cumulative_*`) work. The full trajectory is reported. The gate stays the controller's paired window over the last 32 consecutive rows of both seeds.
   - `exact_deployed` is the exact exploitability of the stitched deployed full-game profile (`stitch_accumulated`).

| Native game | Horizon | Nested iterations / check | Rounds per row | Default move budget |
| --- | --- | --- | ---: | ---: |
| kuhn, kuhn13 | d1 | 256 / 16 | 8 | 2 s, 20 s |
| leduc (lp3) | round | 256 / 16 | 32 | 60 s |
| ld6 | d2 | 32 / 4 | 1 | 600 s |

These are overridable with `NEGAMIX_S0_CONFIG=<json>`, and the configuration used is recorded in RESULT. The budgets are placeholders for coordination (open question below), not claims.

### Counters (exact definitions)

| Counter | Definition (increment over the row) |
| --- | --- |
| `move_ns` | decision cost: wall time of the row's longest invocation, i.e. the outer rounds (search, exact safety checks, corrections, network calls) plus the deployment stitch, or one decision re-search in resolve mode |
| `search_ns`, `stitch_ns` | the root invocation's search and stitching parts, itemized |
| `score_ns` | the offline exact exploitability score of the row, itemized and **not** charged to the decision |
| `public_expansions` | boundary public states evaluated (one continuation expanded per request) |
| `private_histories` | histories visited by the prefix, nested, provisional (candidate check) and continuation passes |
| `regret_updates` | information-set rows updated by prefix and nested PDCFR+ |
| `nnue_evaluations` | public states evaluated by the network |
| `peak_bytes` | engine-accounted bytes (`Search.memory`: topology, strategic, working, evaluator, continuation averages, blueprint, game representation) + network parameters + the largest inference workspace. Process peak RSS is reported separately (`peak_rss_bytes`). |
| `persistent_bytes` | prefix strategic tables + continuation averages + blueprint + replay log |
| `interventions` | network candidates rejected by the exact check, each replaced by an exact correction |

### What "incremental accumulator parity" means here

- The controller's networks are NegamixNNUE. `negamix_nnue.py` is identical at 78c19ed and at 69cadce.
- The accumulator is `EmbeddingBag(sum)` over sparse public features, two perspectives, plus a bias.
- An incremental implementation updates a child public state's accumulator from its parent's by the feature rows that differ. `incremental_accumulator_max_abs` is the largest difference against the full recompute.
- The engine at 78c19ed has no incremental path: S6 recomputes features in PyTorch for each forward. The adapter adds exactly one, in `IncrementalNNUE`, and uses it for every network evaluation the search makes, so the reported parity covers the inference the search actually uses.
- It is float64 NumPy, not C++. The native part is the search (C++). The network evaluation crosses into Python, as in S6. This is stated so nobody mistakes `backend = native-c++` for native inference. **Open question:** does #105 require C++ inference for S0, or native search with verified inference?

### Revision pinning (decided: keep 78c19ed)

- `S8_REF` names the engine. The adapter is necessarily newer.
- **Proposal: pin the engine subtree, not the adapter commit.**
  - The driver refuses unless the engine paths are byte-identical to `S8_REF` and the extension was built from them. It records the `S8_REF:cpp` tree hash.
  - The controller keeps `S8_REF = 78c19ed…` and may additionally record the adapter commit (RESULT `engine_pin.head`).
  - A future engine change requires bumping `S8_REF` together with the driver's `ENGINE_REF`. The driver then refuses plans that pin the old revision.
- **Alternative:** build and run the engine from a separate 78c19ed checkout, with the adapter outside it. This is equivalent, but needs a second build tree and offers no extra guarantee over the byte-identity check.

### Balanced depth-limited depth-first native search: what S0 requires and which engine satisfies it

- **What `search_stage` checks:**
  - a native C++ search backend with explicit (exact, range-based) beliefs;
  - RM+ or PDCFR+;
  - inference parity ≤ 1e-8;
  - a finite move budget;
  - on both seeds, a contiguous trajectory of exact deployed exploitability whose last `WINDOW` (32) rows are all below the target and within the budget, with finite nonnegative work and memory counters.
- **What it does not check:** any particular expansion order. Expansion only appears as a counter.
- **The engine at 78c19ed:**
  - It is a depth-limited recursive search on a fixed horizon. Continuations below the horizon are produced by exact nested solves or by network candidates accepted by the exact check; the "growth" is the set of boundary continuations expanded per round.
  - It satisfies every checked property for kuhn, kuhn13, lp3 (leduc) and ld6.
  - It has no rules for lp13 or mia.
  - It is the reference agreed on #105: **balanced depth-limited depth-first native search** (deterministic depth-first negamax plus CFR, no best-first expansion; selective reductions and re-search later). Allocation changes stay outside this integration.

### Smoke evidence

The smoke checks run only on tiny deterministic inputs; no calibration was run.
- **Contract test (`test_native_s0`).** Kuhn uses our q3 checkpoint for both seeds, with window 2 (four rows): parity ≤ 7e-16, and the deterministic trajectory is identical across seeds.
- **Controller's own gate.** Codex's `search_stage`, imported read-only, run on the same Kuhn smoke at a deliberately loose 50-milli target, returns `Certified` (64 rows; worst of the last 32: 3.7 milli). This only shows that the report is accepted. It is not a calibration result.
- **Refusal tests:** lp13, mia, wrong revision, extra plan key, SHA-256 mismatch, chart mismatch.

## 2. Native S0 verification of the six S0 games (`training/s0_verification.py`, `results/native-s0/verification.json`)

```bash
python training/s0_verification.py --controller <read-only controller checkout> --output results/native-s0/verification.json
```

The run is deterministic and takes 48 s, most of it building the LD6 chart. For every game the controller's chart is built by the controller's own code (`s0_export.py --chart`, isolated interpreter) and compared with the chart and exact functions of the engine at 78c19ed:

| Game | Native rules (78c19ed) | Controller chart: public states / rows / types / scale | Chart identical | Units (exploit max diff) | Brute-force CFV max diff | LP oracle |
| --- | --- | --- | --- | ---: | ---: | --- |
| KP3 (`kuhn`) | `games::Kuhn(3)` | 4 / 12 / 3 / 2 | yes | 0 | 0 | V = −1/18; the BR bracket holds on 3 profiles |
| KP13 (`kuhn13`) | `games::Kuhn(13)` | 4 / 52 / 13 / 2 | yes | 0 | 3e-17 | V = −0.064103; bracket holds; reference exploit 3.3e-15 |
| LP3 (`lp3`) | `games::Leduc` | 96 / 288 / 3 / 6.5 | yes (their generic 3-rank Leduc = our Leduc) | 0 | 6e-17 | V = −0.042803; bracket holds; reference exploit 2.6e-8 |
| LP13 (`lp13`) | **none** | 396 / 5,148 / 13 / 6.5 | – | – | – | – |
| LD6 (`ld6`) | `games::LD6` | 95 / 3,240 / 216 / 1 | yes | 0 | 3e-17 | not run (LP too expensive for a cheap check) |
| Mia (`mia`) | **none** | no chart (`NNUELoop` has no Mia game) | – | – | – | – |

**What each check means.**
- **Chart identical:** exact equality of public states, rows, ranks, seats, public parents, depths, legal actions, chance compatibility, counts, sparse features, vocabulary and scale. Native observation labels are chart public-state indices (S6a).
- **Units:** the engine's `exploit` equals the controller chart's `exploit` on uniform and two Dirichlet profiles.
- **Brute-force CFV:** the engine's counterfactual values equal a history-enumeration brute force on a Dirichlet profile, for both seats.
- **LP oracle:** the sequence-form LP value V (`pinned_root_oracle`, HiGHS) satisfies −br₁(p) ≤ V ≤ br₀(p) for every tested profile, including the stored reference equilibrium.

**Adapters still needed.**
- **LP13.**
  - What is needed: native C++ `GameRules` for Leduc with 13 ranks, matching the controller's chart (`generic_leduc_games.leduc(13)`):
    - two copies of each rank, 169 deals and 13 board cards;
    - observation = chart public-state index (`LabeledRules`);
    - channel = rank;
    - chart payoff units.
  - Why: the engine's `games::Leduc` hard-codes three ranks.
  - Codex's LP13 exists only in Python (`generic_leduc_games`, `four_quadrant_cfr.LP13Procedural`); it is not reimplemented here.
  - Verification then runs unchanged: map `lp13` in `GAMES`, and the LP bracket uses Codex's `results/leduc-ranks/lp13` reference.
  - Adding the rules changes the engine, so `S8_REF` would have to move (see section 1).
- **Mia.**
  - Mia is a signalling game with its own native turn solver (`cpp/include/negamix/mia.hpp`, `training/mia_*.py` on Codex's branch), not an extensive-form chart.
  - Option 1: a `GameRules` encoding. It must cover 21 throw types, claims, rerolls and challenges. The game is a DAG, so information-set closure across converging paths must be re-verified.
  - Option 2: S0 for Mia uses the Mia solver.
  - The controller currently stops Mia before A (G2 above the gate), so this does not block S0 today.

## 3. Independent exact-oracle tests: deepened horizons, frontier replacement, optimizer-state reuse (`training/test_s0_oracles.py`)

The tests use Kuhn 3/13 and Leduc, are deterministic and take 2 s. The oracles never use the search code:
- **Brute force:** `brute_counterfactual_values` enumerates the full game's histories.
- **LP:** the sequence-form value from `pinned_root_oracle` (HiGHS) and the stored LP-verified references.

| Test | Property | Oracle | Tolerance |
| --- | --- | --- | --- |
| Frontier replacement under growth | Start at d1 and deepen the first cut public state (`deepen_at`) repeatedly until the full game. This gives an unbalanced horizon at every step: 3 steps for Kuhn and Kuhn13, 95 for Leduc. With the frontier valued by a fixed Dirichlet continuation profile, the prefix rows' counterfactual values and the root value equal the full game's. | brute force | 1e-12 |
| Equilibrium frontier | With the frontier valued by the LP-verified equilibrium, the grown prefix's root value is the LP game value V (both seat backups report seat-0 units). | LP | 2·exploit(reference) + 1e-9 |
| Resume | 3 rounds, export (`state`), import (`set_state` with evaluator and work state), then 3 more rounds are bitwise identical to 6 uninterrupted rounds: current, regret, average, innovation, the per-row clock, rounds, and the stitched profile. | bitwise self-consistency | 0 |
| Transfer under growth | After deepening one boundary state, `transfer(old, mode)` carries exactly: nothing (cold); the compatible rows, i.e. rows whose subtree has no cut (Kuhn13 d2: 13; Leduc: none); or all surviving rows (all). Carried rows keep regret, average, innovation and clock bitwise, and newly exposed rows start at zero. | bitwise | 0 |
| Grown search with reuse | Kuhn13 deepened once with compatible reuse: the deployed profile's best-response bracket −br₁ ≤ V ≤ br₀ holds, and exploitability falls from 64 to 128 further rounds (to 0.010). | LP | 1e-12 (bracket) |

The bracket is the exact part of the last test; the decrease is a sanity check.

## 4. Minimal regression fixtures (`training/test_s0_fixtures.py`, `results/native-s0/fixtures.json`)

The fixtures are deterministic and take 0.3 s. Golden numbers can be regenerated only after an intended semantic change: `python training/test_s0_fixtures.py --regenerate`. The continuation is held fixed (uniform) and every exact check goes through `Local.check`.

- **Changing beliefs.**
  - Golden typed best-response and on-policy conditional values and gaps at three range pairs per boundary state (Kuhn13 d1, Leduc d2, Leduc round), to 1e-12.
  - Exact invariances: rescaling either range leaves values and gap unchanged.
  - Changing seat 0's own range leaves seat 0's values unchanged: they condition on the type and depend only on the opponent's range.
- **Zero reach.**
  - A type with zero own range but positive counterfactual mass keeps exactly the value it has with a positive range.
  - With the opponent's range at zero, every mass and value is 0 and the gap is undefined (NaN), never 0.
- **Asymmetric expansion.** Deepening one boundary state (`deepen_at`) removes exactly that state from the frontier and keeps the others.
- **Information-set closure.**
  - Covered horizons: balanced (Kuhn13 d1/d2, Leduc d1/d2, LD6 d2), Leduc round, five deepened horizons, and ten random explicit cut sets.
  - For each, the prefix rows and the rows of every boundary state's continuation forest partition the game's rows: each row appears exactly once. No information set is split across the frontier.
  - The engine also refuses any horizon that would split one (`Forest::discover`).

## 5. Depth-first selective expansion and re-search interfaces (`training/selective_expansion.py`, `training/test_s0_selective.py`)

These are interfaces only, on the pinned engine. No performance is measured or claimed. `SelectiveSearch(game, horizon, tau, select, reuse)` repeats three steps:

1. **Search.** Run `rounds` outer PDCFR+ rounds of the native depth-limited search (fixed S4 rule, exact nested correction).
2. **Certify.** For the deployed profile p (`stitch_accumulated`) and every frontier public state, take the entry ranges under p's prefix (`boundary_values`) and compute the exact conditional saddle gap of p's continuation at those ranges (`Local.check`). Each state is then:
   - `certified` (gap ≤ τ);
   - `unreached` (zero joint mass: the gap is undefined and the state cannot affect the deployed value);
   - `uncertified`.
3. **Expand and re-search.** If any state is uncertified, the selection rule picks exactly one. Its frontier is deepened by one public level (`deepen_at`: only that state), and the prefix is re-searched with its PDCFR+ state carried over (`transfer(old, reuse)`, `compatible` by default).

**No uncertified pruning.**
- Nothing is skipped, dropped or accepted without its exact check.
- A run ends in one of two ways:
  - every frontier state is certified or unreached;
  - it reaches `max_expansions`, and then lists the uncertified states.
- An empty frontier (the full game) is certified vacuously.

**Selection rules.**
- `dfs`: the first uncertified state in the depth-first preorder of public paths.
- `largest-gap`: the largest exact gap, with ties broken in DFS order.

Both are deterministic search-control heuristics. The only certificate is the exact check.

**Exactness tests (0.4 s).**
- The DFS order is a preorder: every public ancestor precedes its subtree, independently of the input order.
- Every frontier state is checked at every step, and only an uncertified state is expanded: the first in DFS order, or the largest gap.
- The final certificates agree with an independent recomputation (fresh `Local`, ranges from `boundary_values`).
- With τ = 0 nothing certifies, and expansion reaches the full game (Kuhn13: three expansions, empty frontier). Two runs give identical expansions and bitwise-identical profiles.
- Starting at the full horizon gives bitwise the plain full-game search.

**Caveat.** Certification calls `boundary_values`, which runs the nested boundary solves at p's ranges. Its cost is not attributed to the search; this is an interface, not a measured method.

## 6. Read-only audit of the controller's native exact Phase B teacher (for Codex)

**Scope.**
- Audited: `training/calibration_native_teacher.py` and its use in `calibration_native_probe.py` (a268202, unchanged at 69cadce), together with its test.
- Method: static review, plus cheap differential runs (`training/audit_native_teacher.py`, `results/native-s0/teacher-audit.json`) from a separate sparse checkout. That checkout's own `negamix_cpp` is built there, and Codex's files are not modified.
- Out of scope: B and BH (guarded PDCFR+) are Codex's own work and are reviewed only for interface semantics.

**Differential results** (kuhn, lp3 → leduc, ld6; 7 PDCFR+ rounds from `four_quadrant_cfr.initial`):

| Check | kuhn | lp3 | ld6 |
| --- | --- | --- | --- |
| Teacher (their native `Game.advance`) = their Python `MaterializedBackend.advance`, bitwise | yes | yes | yes |
| Teacher = this engine's `negamix_cpp` at 78c19ed, same input, bitwise | yes | yes | yes |
| Split at round 3 with a JSON snapshot and `restore`, then 3 → 7 = uninterrupted, bitwise | yes | yes | yes |
| Structure the adapter checks (groups, counts, seats): native = Python | yes | yes | yes |
| Native parent sequences (not checked by the adapter) = this engine's | yes | yes | yes |
| Python backend exploit = engine exploit on a Dirichlet profile | 0 | 0 | 0 |
| Clock guard: `advance(state, 1, 2)` on a teacher at round 7 raises | yes | yes | yes |

Their own `test_calibration_native_teacher` passes against their build (10 s).

**Semantics, against this engine.**
- **Units, reach scaling, type indexing:** not applicable. The teacher replaces only the full-game tabular strategic update. It sees no ranges or types, and exploitability stays with the Python backend. The units agree with the engine (above).
- **Optimizer clock and state:**
  - PDCFR+ (α 2.3, β 0, γ 5) runs on absolute round indices, `start` to `end`. The Kind-3 kernel is unchanged by their `optimizer.hpp` edit (`Kind >= 3` only adds Kind 4), and the differential confirms bitwise equality.
  - `regret_clock` and `average_clock` keep their 0 defaults, as in the Python reference.
- **Checkpoint and resume:**
  - The strategic arrays come from the run checkpoint (`run.state`). The teacher snapshot holds only the schedule, the rounds and, for guarded schedules, the `PredictionBudget` (whose clocks must equal the rounds).
  - The pilot writes the teacher snapshot only together with a checkpoint (`index == limit`), so their resume points coincide.
  - Restore checks the schedule, the rounds and the synchronized clocks.

**Findings** (none changes current results):
1. **Incomplete identity check (robustness).**
   - `__init__` compares only `groups`, `counts` and `seats`. Parent sequences, chance and payoffs are not compared.
   - All of them agree today (parents verified against this engine, payoffs through equal exploitability and bitwise advances).
   - A future chart change touching only parents or payoffs would pass silently.
   - Suggestion: also compare the native parent sequences with the Python tree's, and add one differential at construction (Python against native exploit, or one advance step on a fixed profile).
2. **Latent signature mismatch.**
   - `NativePhaseBTeacher.advance(state, start, end)` lacks the fourth `observe` argument that `ClosedLoop.update` passes (`closed_loop_cfr.py:133`).
   - `NNUELoop.update` calls it with three arguments, so the current pilot is unaffected.
   - Attaching to a `ClosedLoop`, or to an observed run, would raise `TypeError`. It fails loudly, not silently.
3. **Asserted, not measured.** `passes_per_round = 3` for guarded schedules is work accounting only.
4. **Fork lineage in the pilot (question).**
   - `run.restore(parent, fork=True)` also restores Phase A's `fits_done`, `schedule_rounds` and Adam counters before the state and rounds are reset to cold.
   - Phase B's learning-rate schedule and counters therefore continue Phase A's.
   - Intended?
5. **No issue found** in clock handling, resume, the lp3 → leduc mapping, or the PDCFR+ kernel.

## 8. Engine extension: native Mia rules (`cpp-ext/include/negamix_ext/games/mia_turn.hpp`, same new pin as LP13)

**What "Mia" is here.**
- Two-seat, one-hand cash-game Mia exactly as the controller reduces it (`training/mia.py` on #105): a DAG of public turn states (previous claim c, throws n), 61 states from (−1, 3), linked by scalar continuation values.
- Within a turn:
  - the roller (seat 0) rolls privately (21 ranks, probability multiplicity / 36), then claims a higher rank or rerolls, at most n throws;
  - the receiver (seat 1), seeing the throw index and the claim, challenges or accepts; the top claim (Mia) must be challenged;
  - a challenge pays ±0.5, or ±1 for Mia, according to the current roll;
  - an acceptance makes the receiver the next roller of turn (claim, throws used), so the roller gets minus that turn's value.
- Units: cash (the controller converts 1 cash = 2 BB, `units_per_milli` 0.0005).

**Native rules: `MiaTurn(previous, throws, continuation)`.**
- Each turn is an extensive-form game for the pinned core (`GameRules`, perfect recall), with the continuation values as accept payoffs.
- The whole game is the DAG of turns. As one tree it would have astronomically many histories, and the controller does not model it as one either.
- **Perfect-recall chart difference (documented, by design).**
  - The controller's reduced roller conditions on the current roll only (21 rows per throw). In a tree, the roller's information set at throw j holds all of this turn's rolls: 21^(j+1) rows, 9,723 at the opening turn.
  - A reduced strategy with forgotten rolls is imperfect-recall, which the engine's perfect-recall check refuses.
  - Earlier rolls are payoff-irrelevant, so values and best responses coincide. A reduced strategy maps to the tree by ignoring earlier rolls (`mia_parity.tree_policy`).
  - Receiver rows (throw, claim) and all public states coincide with the controller's turn structure.
- **Exact backward induction** (`mia_parity.native_equilibrium`):
  - Each turn is solved by native PDCFR+ against the continuation of the solved values, in the DAG's backward order.
  - The resulting profile is bracketed by the global best-response interval over the DAG, as in the controller's `best_response_interval`.
  - The bracket is a certificate at any iteration count; the iteration count only sets its width.

**Parity** (`training/test_mia_turn.py`, 17 s; `training/mia_parity.py`, `results/native-s0/mia-parity.json`):

| Check | Reference | Result |
| --- | --- | --- |
| Layout: rows, public states, channels, action counts (reroll until the last throw, forced challenge of Mia) | closed-form counts | exact for (19, 1), (15, 2), (10, 3) and (−1, 3) (9,786 rows) |
| Chance and payoffs | multiplicities / 36; a Mia-only turn has value P(Mia) − P(not Mia) | exact (1e-15) |
| Counterfactual values | procedural = materialized = history brute force | ≤ 1e-13 |
| Best responses | independent Bellman evaluation of the reduced turn (our own code), random strategies and continuations | ≤ 1e-13 |
| Controller tables | `PROBABILITIES` and the challenge table | identical |
| Per-state best-response interval and profile values, all 61 states | controller `best_sender`, `best_receiver`, `profile_values`, for its LP equilibrium and a 30%-uniform perturbation | ≤ 4e-14 |
| START interval, equilibrium profile | controller: [0.2224503725673593, 0.22245037256735944] | native: [0.2224503725673592, 0.2224503725673598] |
| Native backward induction, engine only, game-value bracket | controller LP value 0.2224503725673593 | contained at 64 rounds [0.21739, 0.23133], 256 [0.22198, 0.22327] and 1,024 [0.2224243, 0.2224892] |

**Not available for Mia.**
- **Search binding.** There is no native search binding for MiaTurn or for the turn DAG; see S8 ledger item 7.
- **S0 driver.** The driver still refuses mia.
- **Networks.** NNUE checkpoints for Mia use the controller's own Mia stack (`mia_nnue*`), not the NegamixNNUE chart format, so the S0 export path does not apply. An S0 adapter for Mia needs its own export and parity, listed in the ledger.
- No Mia search, S0 or certification result is claimed.

## 9. Search binding for the extension games (`cpp-ext/cmake/patch_search_binding.py`, module `negamix_search_ext`)

**How it is built.**
- The pinned search binding (`cpp/python/search_module.cpp`) dispatches over a fixed list of games.
- The extension's binding is generated at build time from that pinned file, with five declarative edits:
  - the extension rules header;
  - LP13 in the game variant;
  - LP13 in `game_named`;
  - the Leduc `round` horizon for LP13;
  - the module name.
- Each edit must match exactly once, or generation fails. The pinned file is never modified, and all search code (Search, Local, `window_correct`, exact checks, deployment) is the pinned code, compiled for one more game.

**Tests** (`training/test_search_ext.py`, 1.3 s; also in the cpp-ext CI job):
- **Patch safety:** for a pinned game (Leduc), the generated binding reproduces the pinned binding bitwise: nested search state, stitched deployment, exact local solve and gap.
- **LP13 frontier identity:** with the frontier valued by a fixed profile, prefix counterfactual and root values at the round horizon and at a grown unbalanced horizon equal history brute force (`negamix_ext_cpp`), within 1e-12.
- **LP13 exact acceptance:** a fixed-rule corrective solve at a round-2 boundary state reaches its tolerance, and its gap equals an independent re-check.
- **LP13 deployment:** best responses and exploitability of a nested search's stitched profile agree between the two extension modules.

**Mia** is a DAG of parameterized turns, not a single named game, so it is searched through the turn graph (section 11), not through `game_named`.

## 10. Per-public-decision re-search with explicit ranges (`training/decision_search.py`)

**A search invocation at a public decision state o** is an exact, budgeted corrective search of o's continuation at explicit entry ranges (x0, x1), the S1 boundary contract:
- If a network is given, its candidate is tried first. It is accepted only if its exact conditional saddle gap is ≤ τ; a rejection counts as an intervention.
- Otherwise the fixed-rule nested PDCFR+ solve runs: checks every `check` iterations, at most `iterations`, ending satisfied or exhausted (S5-0 semantics).
- Each invocation is timed and its work counted on its own.

**Deployment.** `DecisionSearch.deploy(prefix_profile)` keeps the prefix rows and runs one invocation per frontier public decision at the ranges the prefix induces there. Those ranges come from the engine's fixed-profile boundary evaluation (no solves).

**What is not claimed.**
- Re-solving at induced ranges without a gadget is not safe in the subgame-solving sense, and no safety is claimed.
- Each continuation carries its exact gap, and the deployed profile's exploitability is computed exactly.

**Tests** (`training/test_decision_search.py`, 2.7 s):
- **Ranges.** The ranges an invocation receives equal an independent product of the profile's public action probabilities (Kuhn13, Leduc, LP13 through the extension binding) and the engine's boundary ranges, to 1e-14. LD6's private channels refine along a path, so LD6 is checked against the engine only.
- **Deployed continuations.** Every deployed continuation's recorded gap equals an independent exact re-check, and its status follows from that gap and τ alone. Prefix rows are untouched.
- **Network candidates.** A candidate is used only if its exact gap is ≤ τ (Kuhn, q3 network).

## 11. S0 driver: extension engine, contract settings, budget and provenance

**Extension games (LP13).**
- The driver runs LP13 through `negamix_search_ext`.
- The plan must pin an **extension revision**: a commit whose `cpp/` tree is 78c19ed's and whose `cpp-ext/` tree is the checkout's (`extension_pin`).
- A plan pinning only the core (`S8_REF` = 78c19ed) is refused as *integration-dependent* (question 7: #105 has no per-game engine pin yet).
- LP13's chart comes from the checkpoint export (`ExportChart`), because this repository's training code has no LP13 chart. The native engine's information sets, action counts and seats must equal it (`native_identity`, applied to every game).
- **Smoke run only, not a calibration.** A random-weight LP13 checkpoint written with the controller's code runs end to end: parity ≤ 1e-8, two rows per seed, `engine.search_module = negamix_search_ext`, core tree recorded.

**Contract settings** (`CONTRACT`; overridable under `"contract"` in `NEGAMIX_S0_CONFIG` for smoke tests; RESULT `contract` records the values used and their source). The #105 questions are answered; section 17 maps each answer to its implementation.

| Setting | Default | Meaning |
| --- | --- | --- |
| `rows_before_window` | one window | reported trajectory rows before the gate window (charged like every row) |
| `warmup_rounds` | 0 | strategic warm-up before row 1; 0 is the cold-start reference, and any warm-up is charged |
| `decision_mode` | `root` | `resolve` adds one invocation per frontier public decision |
| `inference_backend` | `numpy` | `cpp` for native performance runs |
| `extension_pin` | `plan` | extension games need a plan pin of the extension revision |
| `binary_sha256` | none | optional pins of the built modules' SHA-256 |

**Budget per public decision versus cumulative work** (every row):
- `move_ns` is the longest single invocation of the row: the root invocation, or, in resolve mode, any decision invocation. The per-decision budget applies to it.
- `root_ns`, `row_ns` (all invocations), `invocations` and `decision_status` (satisfied, exhausted, unreached) are recorded alongside.
- `cumulative_ns` and `cumulative_*` (expansions, histories, regret updates, network evaluations, interventions) accumulate over the rows.

**Provenance.**
- RESULT `engine` records:
  - the core pin: HEAD, `78c19ed:cpp` tree, source equality, and the binary evidence (SHA-256, build tree, up-to-date build graph, toolchain);
  - for extension games, the extension revision, its `cpp/` and `cpp-ext/` trees, version, and the same binary evidence;
  - the search module actually used.
- RESULT `provenance.search_backend` and `provenance.inference_backend` are recorded **independently**. Each has its kind, numeric precision, range mode, adapter (implementation and SHA-256; for search also the adapter commit and its files) and binary provenance.
- RESULT `inference` keeps the earlier summary (`IncrementalNNUE`, NumPy float64; `native_cpp: false`).

## 12. Mia: turn-graph search and the network adapter interface (`training/mia_search.py`, `training/mia_export.py`)

**Search.**
- An invocation at turn state `key` solves the turns within `depth` turn levels in the DAG's backward order, with native PDCFR+ (`MiaTurn`) against continuations from the turns solved so far.
- Frontier turns are valued by an evaluator (scalar value to their roller). `depth=None` is the full reachable graph.
- In Mia every reachable turn is a direct successor (claims only rise and throws only fall), so depth 1 is the only proper depth limit, and depth ≥ 2 is already the full graph.
- A network candidate profile is used for a turn only if its exact local exploitability at the invocation's continuations is ≤ τ.
- `deploy()` invokes every turn state (each turn entry is a public decision) and certifies the deployed profile by the global best-response interval over the DAG.

**Network adapter interface.**
- `mia_export.py` runs under the controller's code (isolated) and exports a frozen Mia NNUE (`mia_nnue` checkpoint, or an untrained network for smoke tests). For the `learned` and `own` deployment contexts it exports:
  - the decoded reduced profile;
  - the value head at every first roller row;
  - the controller's own best-response interval and profile values.
- `MiaNetwork.profile()` and `.value(key)` (value head, expected over the roll, cash units) are what the search consumes.

**Tests** (`training/test_mia_search.py`, 31 s):
- **Full depth:** a full-depth invocation reproduces the full backward pass's policy bitwise, and the full deployment is `native_equilibrium`.
- **Frontier replacement:** depth-1 invocations whose frontier is valued by the full pass's own values reproduce the full pass's policy bitwise.
- **Certified bracket:** a depth-1 deployment (61 invocations) brackets the controller's game value.
- **Adapter parity:** for an exported network, the native interval assembly reproduces the controller's interval and profile values to 1e-12 in both contexts.
- **Candidate acceptance:** candidates are accepted exactly according to τ.

**Not done.**
- There is no S0 driver route for Mia. #105 stops Mia before A, and an S0 plan for Mia would carry a Mia checkpoint, not a NegamixNNUE chart checkpoint.
- The interface is ready for that route when the contract defines it.

## 13. Native C++ NNUE inference (`cpp-ext/include/negamix_ext/inference/nnue.hpp`, `negamix_ext_cpp.NativeNNUE`)

**What it is.**
- A float64 C++ implementation of the NegamixNNUE forward pass with explicit ranges. It is the S0 adapter's NumPy path in native code:
  - feature-transformer accumulators maintained incrementally along public parent edges;
  - CReLU layers;
  - normalized ranges;
  - joint or factored beliefs;
  - masked softmax.
- The belief head is not held: with explicit ranges it is never read.
- The driver selects it with `contract.inference_backend = 'cpp'`. The default stays `numpy`, per the owner's decision. RESULT `inference` then records the backend, the module and its sha256. Its parity block also carries `cpp_vs_numpy`.

**What it is valid for.**
- Native performance comparisons of the inference step only.
- Certification is unchanged: the same exact gates, and the NumPy path remains the verified reference.
- No timing is claimed here.

**Tests** (`training/test_native_inference.py`, 19 s):
- **Numerical parity.** For Kuhn, Kuhn13 and Leduc checkpoints, native accumulators, values and policies agree with the NumPy incremental path and with the PyTorch full recompute, at every public state and range probe, to 1e-12.
- **Bookkeeping.** Feature-update counts and parameter bytes (without the belief head) match.
- **Driver run.** A Kuhn driver run with the C++ backend records it in RESULT.

## 14. Streaming exact acceptance and measured memory (S8c; `cpp-ext/include/negamix_ext/search/streaming_*.hpp`)

**Two streaming designs.** Both compute exactly the pinned check's quantities (typed best-response conditional values, counterfactual masses, conditional saddle gap) over a boundary state's continuation. Both request the continuation policy only for the public state being expanded: a stored policy, a callback, or a range-conditioned network.
- **`hold`** (`StreamingCheck`): a depth-first traversal of the public tree that holds every hidden history of each public state on the current path. Information-set aggregation forces this: a best response needs all histories of an information set at once.
- **`replay`** (`StreamingReplay`): stores **no** hidden histories.
  - Per public state on the path it keeps only:
    - that state's generated policy rows;
    - per action, the children's values aggregated by private channel (belief-sized: channels only refine along a path, and every ancestor information set is a union of descendant channels);
    - a channel map to the parent.
  - Histories are **recomputed**: replayed from the boundary's root histories along the public path, with own reaches from the policy rows held on the path.
  - The generator also receives the public state and both seats' own reaches per channel, which is what a network needs (`replay-ranged`).

**Measured allocated peak memory** (`cpp-ext/tests/test_streaming_memory.cpp`, `results/native-s0/streaming-memory.json`).
- Every heap allocation of the process is counted (replacement `operator new`), from a zero baseline per check, construction included. The same boundary state, ranges and policy are used for all three checks, whose gaps agree to 1e-12.
- The three checks are:
  - **Materialized** = the pinned procedural `ContinuationSolver` with one candidate evaluation.
  - **Hold** = `StreamingCheck`.
  - **Replay** = `StreamingReplay`.

| Boundary state | Continuation rows | Materialized | Hold | Replay | Histories per public state (hold) | Histories regenerated (replay) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leduc d2, obs 8 | 18 | 8.3 KB | 6.1 KB | **2.4 KB** | 8 | 120 |
| LP13 d2, obs 8 | 78 | 115 KB | 124 KB | **8.7 KB** | 168 | 2,520 |
| LD6 d2, obs 2 | 2,292 | 1.16 MB | **23.8 MB** | **307 KB** | 46,656 | 288,108 |
| LD6 d4, obs 4 | 1,608 | 812 KB | **23.8 MB** | **249 KB** | 46,656 | 246,888 |

**Findings.**
- **Depth-first order alone does not give path-sized memory.** The history-holding design uses 20–29× *more* memory than the pinned materialized check on LD6, because a public state there holds up to 216 × 216 = 46,656 histories and the best response must aggregate them. This negative result is kept.
- **Belief-sized summaries plus recomputation do.** `replay` uses 3.3–3.8× less than the materialized check on LD6, and 3.5–13× less on Leduc and LP13. It pays in time: every public state's histories are regenerated from the boundary roots, 288,108 history visits for LD6 obs 2.
- **Network memory is separate.** These peaks are the checks' own containers. With a network generator, its parameters (`NativeNNUE.parameter_bytes`, the allocated weight vectors) and one forward's workspace add to it. No end-to-end process peak is claimed.

**Exactness tests** (`training/test_streaming_check.py`, 3 s):
- **Pinned parity.** For Kuhn13, Leduc d2/d4, LD6 d2/d4 and LP13 d2, random policies (some pure) and ranges with exact zeros, both designs equal the pinned check (gap, typed values, masses) to 1e-12. A callback generator requests each continuation row exactly once.
- **Network on demand.** With the continuation generated by the S6 network on demand (Kuhn, Leduc E-quantal: policy head at each public state at the reaches the replay computes), the streaming gap equals the pinned check of the network's materialized S6 reconstruction to 1e-12. The continuation is generated, never stored.

## 15. Selective reductions and re-search, differentially tested against the oracle (S8d; `training/selective_variants.py`)

`ReducedSearch` (a subclass of the oracle `SelectiveSearch`) changes only how search effort is spent between certificates, never what is certified. Its deterministic controls:

| Control | Option | Rule |
| --- | --- | --- |
| deferred checks | `defer='movement'` | at intermediate steps, skip re-checking a state certified at its last check while the total variation of its normalized entry ranges since then is ≤ δ (policy movement) |
| deferred checks | `defer='mass'` | the same skip while its joint counterfactual mass Σ c x0 x1 ≤ δ (candidate own reach) |
| unbalanced depth | `priority='gap'` | expand the uncertified state with the largest residual exact gap |
| unbalanced depth | `priority='mass-gap'` | expand by mass × gap (reach-weighted residual) |
| unbalanced depth | `priority='revelation'` | expand the state with the fewest private types first (least revealed) |
| iteration schedule | `rounds` | rounds per step, as a list |

**Re-search.**
- When the reduced certificate has nothing left to expand, the exhaustive oracle certifies the deployed profile.
- If the oracle finds uncertified states (for example, ones that deferral hid), the search continues from them until the oracle certifies or the expansion budget ends.
- `certified` and `uncertified` in the result come from the oracle only.
- The controls are **search-control heuristics, not error certificates**: the only certificate is the exact check.

**Differential tests** (`training/test_selective_variants.py`, 1.3 s):
- **No reduction is the oracle.** With no reduction and the oracle's priority, the variant reproduces the oracle bitwise: expansions, certificate, deployed profile.
- **Every control agrees with the oracle.** For every control above, on Kuhn13 and Leduc, the final certificate equals an independent exhaustive recomputation (fresh `Local`, every frontier state). `certified` is claimed only when that recomputation certifies every state, and no `deferred` status survives into the final result.
- **Reductions occur.** Deferred checks > 0; on Leduc d2 with mass × gap priority, 23 deferred checks against 30 exact ones.
- **Re-search catches what deferral hid.** Leduc d2, τ = 0.2, with every certified state deferred forever: the oracle overrules the reduced certificate (one state had become uncertified), the search re-expands, and it ends certified by an independent recomputation.

No performance claim is made: whether these controls save work at equal certified quality is the S8b accounting question (section 16).

## 16. Depth versus local iterations: work accounting and error sources (S8b; `training/work_accounting.py`)

This is instrumentation, not a campaign. `account(game, horizon, iterations, rounds)` runs one native depth-limited search: exact nested boundary, the fixed S4 rule at τ, or fixed iterations with τ = 0. Depth (the horizon) and local optimization (`iterations`) are independent resources.

**Work** (history visits), summed into `total`:

| Component | Counter |
| --- | --- |
| `prefix` | outer PDCFR+ |
| `local` | nested solves |
| `acceptance` | exact checks of candidates |
| `deployment` | continuation |
| `boundary` | boundary evaluations |

**Error sources:**
- **deployed:** exact exploitability of the stitched profile.
- **outer:** the prefix average completed by near-exact re-solves at every frontier state (`DecisionSearch`, τ = 1e-6), measuring the outer trajectory's error.
- **deployment** = deployed − outer. It can be negative.
- **local:** the nested solves' residual gaps (max, mean, last) from the evaluation log.
- **leaf:** 0 with an exact boundary. An approximate evaluator's leaf error is measured by the exact check of its candidates (S6, S7).

**Matched comparisons:** `pareto`, `work_at(target)` (matched exploitability) and `exploit_at(budget)` (matched work). They use measured points only; there is no interpolation.

**Recorded example** (Leduc, 8 rounds, τ = 0; `results/native-s0/work-accounting.json`). This only illustrates the decomposition and is not a depth-versus-iterations result:

| Horizon | Local iterations | Prefix work | Local work | Deployed | Outer | Deployment | Local max / last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| d2 | 16 | 1,936 | 1.02 M | 0.0898 | 0.1033 | −0.0135 | 0.204 / 0.094 |
| d2 | 64 | 1,936 | 3.77 M | 0.0826 | 0.0477 | +0.0349 | 0.032 / 1e-4 |
| d4 | 16 | 11,008 | 0.77 M | 0.4296 | 0.4288 | +0.0008 | 0.226 / 0.041 |
| d4 | 64 | 11,008 | 2.96 M | 0.4087 | 0.3790 | +0.0297 | 0.023 / 0.000 |

**Tests** (`training/test_work_accounting.py`, 1.5 s):
- the decomposition identities; at full depth, no local work and no deployment term;
- more iterations means more local work at fixed depth, and more depth means more prefix work at fixed iterations;
- the Pareto set dominates every point;
- the matched-work and matched-exploitability functions are checked on known data.

## 17. Contract alignment with #105 (Codex's answers, comment 7386363357)

| # | Agreed answer | Implementation (`training/native_s0_driver.py`) | Tests |
| --- | --- | --- | --- |
| 1 | Exit code 3 maps to Blocked, preserving the reason. Unexpected exits, timeouts and malformed or stale reports stay distinguishable. Only a completed report that validates against the request is cached. | Codes 0/2/3/4/5; the refusal reason as a JSON line on stderr and in `RESULT.refusal.json`; `validate` before the atomic write; the stale refusal record is removed; the `blocked` RESULT option is removed | `test_exit_codes_distinguish_refusals_errors_and_invalid_reports`, `test_refusals_write_no_result` |
| 2 | A row is one search invocation followed by an exact score of the full deployed strategy. Declare the starting state, carry-over, rounds per invocation and warm-up; the cold-start reference has zero warm-up; charge any warm-up; report the full trajectory; keep the paired 32-row gate. | RESULT `protocol`; `warmup_rounds` (default 0) charged into `cumulative_*` and `protocol.warmup_charged`; `rows_before_window` (reported rows, not warm-up) | `test_kuhn_smoke_result_satisfies_the_contract`, `test_plan_budget_is_echoed_and_declared_warmup_is_charged` |
| 3 | The per-public-decision budget is declared in a versioned PLAN and echoed with measured work and time. The override is for smoke tests; certification needs a real budget. Decision cost includes search, exact checks, correction and stitching; the offline exploitability is itemized. | **Proposed** PLAN key `decision_budget = {version: 1, move_budget_ns, ...}`, echoed under `budget.plan_field`; without it the driver-configuration value is marked `smoke_override` and `certifiable: false`; `move_ns` = decision cost, with `search_ns`, `stitch_ns` and `score_ns` (offline, not charged) itemized; `budget.measured_max_move_ns` | `test_plan_decision_budget_is_versioned`, `test_plan_budget_is_echoed_and_declared_warmup_is_charged` |
| 4 | Record the search and inference backends independently, with numeric precision, range mode, adapter and binary provenance. | `provenance.search_backend`, `provenance.inference_backend` | `test_kuhn_smoke_result_satisfies_the_contract` |
| 5 | The reference is balanced depth-limited depth-first native search. | Wording in this document and the driver | – |
| 6 | LP13's reference is #103; verify the semantic row/action mapping and the matching chart and utility scale at the adapter interface. Mia: verify the turn-DAG mapping and exact cash utilities against `training/mia.py` and the #93 G1 and #97 G2 fixtures. Stakes: ordinary 0.5 and Mia 1 cash unit; 1 BB = 0.5 cash units. | `training/test_s0_references.py` on verbatim copies of the fixtures (`results/native-s0/references/`, with provenance); `STAKES` in RESULT `units` | the LP13 and Mia reference tests below |
| 7 | Keep core pin 78c19ed. Record adapter SHA, core tree hash, extension tree hash and revision, binary SHA and build inputs/toolchain. Require source equality and the binary hash; the timestamp alone has limited value. | `build_evidence` (SHA-256 with optional pin, configured-from check, ninja up-to-date check, toolchain); `adapter_provenance`; the timestamp check kept only as a sanity check | `test_binary_pin_and_build_evidence` |

**Reference verification** (`training/test_s0_references.py`, needs `cpp-ext/build`, about 10 s):

| Game | Reference | Check | Result |
| --- | --- | --- | --- |
| LP13 | #103 (`research/lp13-reference` f94731b) | the driver's `native_identity` on #103's own row layout (public state, channel), action counts and seats | passes; perturbed layouts are refused |
| LP13 | #103 LP equilibrium | native exact best responses (BB, 1 BB = 2 chips) against #103's `game_br` | equal to 1e-12 (difference about 2e-16); inside the LP bracket |
| LP13 | #103 PDCFR+ after 4,096 rounds | native exploitability of the deployed and current profiles against #103's trace | equal to 1e-12 relative |
| Mia | #93 G1 (`training/mia.py` LP equilibrium) | the reduced strategies mapped onto the native perfect-recall turns over the 61-key DAG; START security interval and value in cash units | equal to [0.22245037256735925, 0.22245037256735942] and 0.2224503725673593 within 1e-12 |
| Mia | #97 G2 (BH bottom-up after 8,192 rounds) | the same mapping; START interval and half-width against #97's independently evaluated interval | equal within 1e-12 |

**Ambiguities and choices** (reported to the coordinator):
- **The budget PLAN key is not defined by the controller yet.** `search_stage` (e8f3c32) builds PLAN with nine fixed keys and reads only `move_budget_ns` from RESULT. `decision_budget` is this branch's proposal. A plan without it still runs, with the budget marked as a smoke-test override that cannot certify.
- **"The existing override is sufficient for smoke tests"** is read as: the driver-configuration budget remains, marked in RESULT.
- **"Binary hash required".** No reference hash is distributed with the engine, so the hash is required as recorded evidence. Equality is enforced only when a pin is configured (`binary_sha256`); the binary-to-source link is checked through the build tree's origin and an up-to-date ninja graph.
- **Warm-up.** Warm-up is read as strategic rounds before the reported trajectory. Reported rows before the gate window (`rows_before_window`) are part of the full trajectory, not warm-up.
- **Histories.** #103 reports 166,336 LP13 histories; the extension counts 166,349. This is consistent with the extension's two-step private deal (13 intermediate chance nodes), but the counting convention was not traced in #103's code. Every compared quantity (rows, actions, best responses, exploitability) agrees.

## Transport parity is not convergence

- **Transport parity** is what is tested: optimizer state carried bitwise under tree expansion (`transfer`), and exported and resumed bitwise (`state` / `set_state`). See section 3 and the Phase B teacher audit.
- **It does not imply convergence.** Carrying regrets, averages and clocks to a grown tree makes the continued run reproducible and equal to an uninterrupted one. It gives no guarantee that PDCFR+ still converges, or how fast, after the tree changed under it:
  - newly exposed rows start fresh while carried rows keep a clock and discount history the new problem never had;
  - the averaged strategy mixes iterates of different games.
- **Exact checks remain the safeguard.** The only correctness statements are exact checks of the deployed result: best-response brackets, exploitability, exact local gaps. The tests say so: section 3's "grown search" test asserts an LP bracket, which holds for any profile, and treats the observed decrease as a sanity check, not a convergence result.

## Exhaustive frontier checking is the correctness oracle

- `selective_expansion.SelectiveSearch` checks every frontier state exactly at every step (section 5). It is kept as the correctness oracle for future selective search and is not to be replaced.
- **Any future selective variant must be differentially tested against it.** Reductions, skipped or deferred checks, unbalanced schedules and re-search heuristics all count. On the same game, horizon and seed, a variant must:
  - deploy only profiles whose frontier states the oracle certifies (certified or unreached at the same τ);
  - report the oracle's verdict for every state it leaves uncertified.
- Performance comparisons come second to this differential.

## Binding decisions (owner, posted on #105)

- **Balanced depth-limited depth-first native search** is the reference (agreed with Codex on #105). Negamix targets deterministic depth-first negamax plus CFR, later with selective reductions and re-search; there is no best-first expansion. S0 is satisfied by the depth-limited recursive engine.
- **Search budget per public decision.**
  - A budget applies to one search invocation at a public decision. `move_ns` is the wall time of one such invocation.
  - Every trial row also carries cumulative work (`cumulative_ns` and `cumulative_*` for expansions, histories, regret updates, network evaluations and interventions).
  - The controller declares the value in a versioned PLAN field; RESULT echoes it with measured work and time. The PLAN key `decision_budget` is a proposal (section 17); the driver-configuration value is a smoke-test override, marked in RESULT.
- **Inference.**
  - Verified NumPy inference (`IncrementalNNUE`, parity against the controller's PyTorch recompute) is acceptable for correctness certification.
  - Native C++ inference is required for meaningful native performance comparisons.
  - RESULT records the path: `inference = {path: numpy-float64-incremental, native_cpp: false, ...}`.
- **Extra keys are safe.**
  - `search_stage` reads only `request_id`, `engine_revision`, `backend`, `range_mode`, `optimizer`, `parity.{policy,value,incremental_accumulator}_max_abs`, `move_budget_ns` and `trials`.
  - In each row it reads `fit`, `exact_deployed` and the eight work keys. `window_result` would also check `adam_steps` if a row had one; the driver never emits it (tested).
- **Engine pin.** 78c19ed is kept for reproducibility for KP3, KP13, LP3 and LD6. New engine code (LP13, Mia) lives outside the pinned paths, with its own revision (section 7).

**What the driver does now, per row.**
- One search invocation runs at the root public decision: `rounds_per_row` outer rounds, then deployment of the full profile.
- The deployed profile serves every public decision (`public_decisions_served`) without re-search (`decisions_searched = 1`).
- Re-searching at each later public decision with its explicit ranges is an S8 capability (below). Until it exists, the per-decision budget is checked on the root invocation only.

## S8 dependency ledger (definitive; aligned with the agreed #105 contract)

S0 correctness certification needs none of the S8 performance items for KP3, KP13, LP3 and LD6: the balanced reference with exact acceptance and verified NumPy inference meets every `search_stage` gate. Each entry is classified as follows:
- **implemented:** the code exists;
- **verified:** independent parity or exactness tests pass;
- **integration-dependent:** waiting on something outside this branch, named;
- **certified:** passed #105's gates.

**Nothing is certified**; certification comes only from #105's gates, run by Codex.

| # | Item | Implemented | Verified | Integration-dependent on | Certified | Where |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Per-public-decision re-search with explicit ranges | yes | yes (ranges against an independent path product, gaps re-checked, network acceptance) | none for S0 (`decision_mode` default `root`; `resolve` available) | no | §10, §11 |
| 2 | Native C++ NNUE inference | yes | yes (≤ 1e-12 against NumPy and PyTorch) | a separate deliverable: native performance comparisons need native inference on the measured path | no | §13 |
| 3 | Depth versus iterations accounting | yes (instrumentation) | yes (identities, matched comparisons) | the agreed real per-decision budgets (Codex) | no | §16 |
| 4 | Streaming exact acceptance, measured memory | yes (`hold`, `replay`) | yes (pinned parity 1e-12; network on demand; counted peaks) | not yet wired into search or driver | no | §14 |
| 5 | Selective reductions and re-search | yes | yes (differential against the exhaustive oracle) | none; no performance claim | no | §15 |
| 6 | LP13 native rules | yes (`cpp-ext`, #107 extension pin) | yes (chart, chance, payoffs, information sets, counterfactual values, best responses; **#103 reference**: row/action mapping and BB utility scale, section 17) | LP13's certified neural predecessor and integrated deployment evidence | no | §7, §17 |
| 7 | Mia native rules | yes (`MiaTurn`, turn DAG) | yes (against the controller, 4e-14; independent Bellman; **#93 G1 and #97 G2 intervals in cash units to 1e-12**, section 17) | Mia's turn/DAG search binding in S0 and its neural exporter | no | §8, §17 |
| 8 | Search binding for extension games | yes (LP13 `negamix_search_ext`; Mia via the turn graph) | yes (bitwise patch safety, LP13 brute force) | the #107 extension pin in plans | no | §9, §12 |
| 9 | S0 driver for LP13 | yes (extension pin, export chart) | smoke only (random checkpoint) | LP13's certified neural predecessor | no | §11 |
| 10 | Mia network adapter and turn-graph search | yes | yes (controller interval parity 1e-12, bitwise frontier replacement) | the Mia S0 binding and exporter | no | §12 |
| 11 | Budget per decision versus cumulative work | yes (PLAN `decision_budget` proposal; itemized cost) | yes (row identities, echo, override marking) | the controller adopting a PLAN budget key, and agreed real budgets | no | §17 |
| 12 | Refusals and exit codes | yes (3 refusal, 4 error, 5 invalid report; machine-readable reason) | yes | none (agreed) | no | §17 |
| 13 | Provenance (search and inference backends; engine trees; binary SHA; build inputs) | yes | yes | none (agreed) | no | §11, §17 |

**Remaining S0 items** (Codex's list, theirs to execute; no calibration is run here):
- strict paired deployment runs with **frozen, certified KP3 and KP13 checkpoints**;
- **agreed real per-decision budgets** (declared in the versioned PLAN);
- **complete charged work counters**.

Native incremental inference and matched CPU throughput are a separate deliverable. LP3, LP13, LD6 and Mia also have unfulfilled neural prerequisites for S0. The loose Kuhn smoke is adapter evidence only. KP3/KP13 integration is independent of LD6 Phase C.

## 7. Engine extension: native LP13 rules (`cpp-ext/`, new pin)

**Layout and pin.**
- New rules live in `cpp-ext/`, a separate CMake project, never in the pinned `cpp/`. They are compiled against the pinned core headers (`../cpp/include` at 78c19ed, used unchanged), together with their own headers (`cpp-ext/include/negamix_ext/`) and their own Python module, `negamix_ext_cpp`.
- KP3, KP13, LP3 and LD6 keep engine 78c19ed; the S0 driver's pin check covers `cpp/` and the evaluator modules, which this commit does not touch.
- LP13 and Mia have a **new engine revision** (extension version 0.1.0): the core tree `78c19ed:cpp` (`25906e9…`) plus the extension tree `e7cfc5f:cpp-ext` (`ce261dc…`, LP13 since 211b988, Mia since e7cfc5f). An S0 plan for LP13 or Mia must pin that pair, not 78c19ed alone. A later extension change gets a new version and pin; the core pin stays.
- Build: `cmake -S cpp-ext -B cpp-ext/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp-ext/build`.

**Rules (`negamix::ext::games::LeducRanks<N>`, LP13 = N = 13).** The pinned Leduc rules are generalized to 2N cards:
- deal probability 2(2 − [x = y]) / (2N(2N − 1));
- board probability (2 − [x = r] − [y = r]) / (2N − 2);
- the same betting (ante 1, raises 2 and 4, two raises per round) and showdown (a pair beats any non-pair, otherwise the higher rank wins);
- payoff units of 2 chips.

The private deal is two private chance steps (x, then y given x) instead of one N²-way edge. The histories, their order and their absolute chance are unchanged, and a history path then fits the pinned 64-bit path identity (radix 16). A 169-way root would need radix 256, which exhausts 64 bits at LP13's depth. This was written independently from the pinned `games::Leduc`; no controller code was copied.

**Tests** (`cpp-ext/tests/test_ext_games.cpp` via CTest; `training/test_ext_games.py`, 7 s):

| Check | Result |
| --- | --- |
| `LeducRanks<3>` = pinned `games::Leduc` | groups, parents, counts, seats, occurrences and public paths identical; seat values and exploitability within 1e-15 |
| LP13 dimensions | 5,148 rows, 396 public states, 13 channels, width 3, 166,349 histories |
| LP13 procedural = materialized | seat values, root values and best responses within 1e-12; 4 PDCFR+ rounds within 1e-12 |
| LP13 = history brute force | counterfactual values within 1e-12 |
| LP13 = controller chart (`generic_leduc_games.leduc(13)`, read-only) | row public states, ranks, counts, seats and public parents identical; exploitability of three deterministic profiles identical (difference 0), so payoffs, chance and units match |

**Not yet available for LP13.**
- The pinned search binding (`search_module.cpp`) dispatches over a fixed list of games. A native search for LP13 needs either a search binding in the extension or registry-based dispatch in a new engine revision, and the S0 driver then needs to accept the LP13 pin. This is added to the S8 dependency list.
- No LP13 search, S0 or certification result is claimed.

## Interface agreements and open questions for #105

**Agreed (implemented as read):**
- the PLAN/RESULT keys;
- `identifier`;
- artifact verification (inside the workspace, SHA-256);
- `fit`-indexed rows;
- the parity limit of 1e-8;
- the units: `exact_deployed` in chart units, checked against the chart's own `exploit`.

**Status of the questions posted on #105** (comment 7382694581). The owner's decisions are binding; answers still awaited from Codex are marked.

1. **Refusals.** *Agreed:* exit code 3 maps to Blocked, preserving the reason; other failures are distinguishable (codes 4 and 5, timeouts); only a validated report is written. Implemented (section 17).
2. **Trajectory semantics.** *Agreed:* a row is one search invocation followed by an exact score of the full deployed strategy. The starting state, carry-over, rounds per invocation and warm-up are declared; the cold-start reference has zero warm-up and any warm-up is charged; the full trajectory is reported; the paired 32-row gate stays. Implemented (section 17).
3. **Move budget.** *Agreed:* the controller declares it in a versioned PLAN; RESULT echoes it with measured work and time; the override is for smoke tests; decision cost includes search, exact checks, correction and stitching; the offline score is itemized. Implemented with the **proposed** PLAN key `decision_budget` (section 17).
4. **Native inference.** *Decided:* verified NumPy inference is acceptable for correctness certification; native C++ inference is required for performance comparisons. The inference path is recorded in RESULT (`inference`).
5. **Reference search.** *Agreed:* balanced depth-limited depth-first native search (no best-first expansion), deterministic depth-first negamax plus CFR, with selective reductions and re-search later.
6. **lp13 and mia.** *Decided to implement natively.* Their rules go in a separate engine module with its own pin (section 7).
7. **Revision pin.** *Agreed:* keep 78c19ed for KP3, KP13, LP3 and LD6; the #107 extension pin is distinct. Source equality and the binary hash are required; adapter SHA, core and extension trees, binary SHA and build inputs are recorded (section 17).
8. **Teacher adapter (for Codex; findings of section 6).**
   1. `NativePhaseBTeacher.__init__` checks only `groups`, `counts` and `seats`. It should also compare parent sequences, and run one value differential at construction (Python against native exploit, or one advance step on a fixed profile). Today these agree: parents match this engine's, payoffs agree through equal exploitability and bitwise advances.
   2. `advance(state, start, end)` lacks the fourth `observe` argument that `ClosedLoop.update` passes (`closed_loop_cfr.py:133`). `NNUELoop.update` is unaffected; a `ClosedLoop` or observed run would raise `TypeError`.
   3. `passes_per_round = 3` for guarded schedules is asserted, not measured.
   4. The pilot's `restore(parent, fork=True)` carries Phase A's `fits_done`, `schedule_rounds` and Adam counters into Phase B, then resets only the state and rounds to cold. Is that intended?
   5. Clock handling, resume, the lp3 → leduc mapping and the PDCFR+ kernel show no issue: bitwise against the Python reference and this engine.

Boost Software License 1.0.
