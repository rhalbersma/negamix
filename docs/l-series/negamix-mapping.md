<!-- SPDX-License-Identifier: BSL-1.0 -->
# Mapping ReBeL and SoG onto Negamix (L-series)

This document inventories what Negamix already has, summarizes the prior ReBeL- and SoG-style work, and classifies each component a ReBeL or SoG learning pipeline needs.

It is read against `rebel-audit.md` (cited as "audit §n"). Tags: **[source]** = read at the cited ref; **[inferred]** = reasoning.

**Ref shorthands:**

| Shorthand | Ref | Note |
|---|---|---|
| **cc** | `research/calibration-controller@7fd50a1` | the base of this branch |
| **ne** | `claude/native-envelope` | native search engine; core pin 78c19ed + `cpp-ext` e7cfc5f |
| **s7** | `claude/native-search-s7` | |
| **#58** | `claude/local-search-rl` | |
| **#37** | `claude/eager-albattani-ajj4kr` | |
| **ld4** | `research/ld4-calibration@5aa33cc` | Codex, #128 |
| **#79** | `experiments/sog-compiled-reference` | Codex |
| **s9a** | `claude/s9a-exact-fixtures` | |

## 1. What Negamix already has

### Game interface [source]
- cc `cpp/include/negamix/rules.hpp:47-62` defines the `GameRules` concept:
  - a trivially copyable `State`;
  - `actor`, `payoff`, `channel` and `units`;
  - `expand(state, out, public_only)`, which yields `Edge{probability, state, symbol}`;
  - `BeliefModel {matrix, joint, factored}` (73-77).
- `implicit_game.hpp`, `ImplicitGame<R>`: a public tree, an infoset table indexed `[obs*channels+ch]`, and perfect-recall checks.
- Games registered in `registry.hpp:293-305`: MP, RPS, RPS*, KP3, KP13, LP3 and LD6.
  - LP13 is only in ne `cpp-ext/include/negamix_ext/games/leduc_ranks.hpp`.
  - **LD4 has no C++ rules.**

### Full-game CFR [source]
- cc `optimizer.hpp:59-131` implements CFR+, DCFR, DCFR+, PDCFR+ and h-PDCFR+.
- Seats update alternately (`procedural.hpp:187-198`).
- The average numerator fades by ((t−1)/t)^γ and accumulates realization weights of the **played** policy (`optimizer.hpp:98,115`).
- `safeguarded_optimizer.hpp:169-233` adds the prediction-budget safeguard.
- Exact best response and exploitability: `procedural.hpp:208-232` and `materialized.hpp:231-262`.
- Python mirrors: `training/cfr_optimizer.py` and `generic_neural_tree.py` (`best_responses`).
- Upstream's linear CFR **cannot be reproduced bitwise** by `Dcfr{1,1,1}`. Upstream floors regrets at 1e-80, includes the uniform σ⁰ in the average, and also averages in a final strategy that was never played (audit §4). Upstream parity therefore needs its own `lcfr-upstream` schedule.

### Exact beliefs and targets [source]
- cc `beliefs.hpp`, `PublicBeliefs<R>`:
  - `inputs` (144);
  - `posterior` (168): the joint falls back to the prior at zero mass;
  - `posterior_factors` (183): zeros with `possible = 0` at zero mass;
  - `targets_procedural` (263): `value`, `cfv[N,2,C,W+1]` and `conditional = cfv/opponent_mass`, divided by `scale` (354).
- These tables are **full-game and on-policy for a single policy**. No API takes a public state together with arbitrary ranges.
- Python equivalents:
  - `belief_bootstrap_game.py:73` `Benchmark` (KP and LP, joint beliefs);
  - ld4 `training/ld6_benchmark.py:54` `LD6Benchmark('ld4')` (factored beliefs).

### LD4 (Codex-owned, #128) [source]
- Code: ld4 `training/ld6.py:110,131` (`ld4()` = `LiarDiceRules(4, fixed_deal=True)`), `ld6_public.py` (`exploit` at 71), `ld4_reference.py` (sequence-form LP).
- Reference data: `results/calibration/ld4/reference.json`.
- Sizes: 8,177 histories, 256 public decision states, 512 infosets per seat.
- Values: game value +0.0625; terminal payoffs ±1, as upstream.
- Python only. No second LD4 implementation is planned.
- The upstream cross-check of these values is in `ld4-upstream-baseline.md`.

### Depth-limited native search (ne) [source]
- `search/horizon.hpp`: cut sets.
- `search/forest.hpp:81`: `Forest::prefix`.
- `search/backup.hpp:84,94`: `root_values` and `typed_best_response`.
- `search/solver.hpp`:
  - alternating PDCFR+, with the boundary evaluated inside every seat update at that half-step's **played** profile (the CFR-D pattern);
  - `stitch` (190), `stitch_accumulated` (209), `export_state` (232) and `Reuse` (37).
- `search/evaluators.hpp` holds the leaf contract:
  - `BoundaryRequest` (50) and the `RangeEvaluator` concept (260);
  - typed conditional values v_i[t] = B_i[t]/M_i[t], invariant to range scaling and masked where M = 0;
  - evaluators `ContinuationSolver` (378), `External` (1444) and `NeuralProvider`;
  - 39 `Work` counters.
- `search/window.hpp:41,80`: `WindowSolver::solve` solves the subtree under one boundary state, with entry ranges, an inner horizon and a provider called once per seat update.
  - **This is the closest native analogue of a ReBeL subgame.**
  - It differs from ReBeL in four ways:
    - it is PDCFR+ only and starts fresh;
    - it does not sample a stopping iteration;
    - it exports no root-value target;
    - its root must be a boundary state of a prefix forest.
- Python module: `negamix_search` (`cpp/python/search_module.cpp:863`).

### NNUE [source]
- cc `training/negamix_nnue.py:57` has belief, value and policy heads.
- `negamix_interface.py:88` `infer(ranges=…)` accepts arbitrary range factors.
- **All A–E targets are policy-evaluation values at the beliefs the training trajectory itself induces** (`nnue_loop.py:31-36`). They are not subgame-equilibrium values at arbitrary PBS.
- Native float64 inference lives in ne `cpp-ext/include/negamix_ext/inference/nnue.hpp`.
- The search-conditioned dataset, checkpoint and evaluator format is in s7 `docs/search-conditioned-nnue.md`. That is the closest existing prototype of a provenance record.

### Exact oracles and calibration [source]
- **Sequence-form LP oracles:** s9a `training/s9_sequence.py` and `s9_lp.py` (MP, RPS, RPS*, KP3, KP13), plus ld4 `ld4_reference.py`.
- **Calibration** (cc `training/calibration_state.py`):
  - canonical-JSON sha256 `identifier` (30);
  - `window_result` (70);
  - `check_catalog_record` (95), with dependency hashes.
- **Phases A–E:** `nnue_loop.py:8-25`.

**Caveat on A–E.** A–E calibration certifies representation and closed-loop learning **at on-trajectory beliefs only**. It establishes neither value generalization to arbitrary PBS nor convergence of recursive learning.

## 2. Prior ReBeL- and SoG-style work (all read-only)

| Work | What it established | How far it got |
|---|---|---|
| **#58** (open; Python, Leduc chart): `local_search.py`, `search_rl.py` | The only genuinely recursive, bootstrapped ReBeL-style learner in the repo:<br>• depth-limited PDCFR+ with CFR-D or CFR-AVG leaves;<br>• t ∝ t^γ sampling, ε 0.25, circular replay;<br>• a range-conditioned value network and a range-free blueprint.<br>All three ReBeL properties were shown: search beats the blueprint, training on search improves both, better networks give better search. | The best searched agent is 1.8e-2 BB/hand, about 20× worse than #57 at matched visits. With exact leaves, the truncated game converges only at about T^-0.26, because zero-range hands take selection-dependent deviation values. |
| **#37** `pbs_value.py` | DeepStack-style oracle labels: exact CFR+ subgame solves at random ranges. | Leduc only. A ready L1 labeller for Leduc. |
| **#67** (Codex) depth-limited recursive reference | The boundary contract M_i(k) / B_i(k).<br>The zero-range discontinuity: 90 of 90 sparse tests split, by up to 3 BB. | Full depth (0.437 mBB at 1,024 rounds) beats the round-cut LP (26.8 mBB at 256). |
| **#69** (Codex, closed) SoG Leduc reference | Audit table of ReBeL vs SoG vs Negamix; GT-CFR with a continual-resolving gadget. | Per-iterate CFV caps beat averaged caps on 48 of 50 seeds; 11.91 milli-chips at 1,000 simulations. |
| **Codex SoG line** (#70–#85): #76 W64 NNUE; #79 frozen native `LeducSoG` | Leduc 0.494 / 0.428 mBB at 512 episodes and 1,000 simulations. | **The query targets are oracle labels**: a 128-round full-depth RM+ teacher, one reservoir query per resolve. Recursive SoG queries have never been tested. |
| **Native S1–S8** (Claude) | • Full depth dominates balanced depth-limited search in Leduc, KP13 and LD6.<br>• Accumulated deployment converges where re-solved deployment stalls.<br>• Zero range is a selection.<br>• S6: a frozen NNUE in search is unsafe without correction.<br>• S7: a search-context dataset with held-out belief distributions; imitation improves, acceptance does not.<br>• S7e: warm starts are the only positive lever. | Tabular; exact beliefs. |
| **#53** search-enhanced neural learning | Search used as a teacher at full depth. | More exact rounds per fit wins; fresh-search distillation gives nothing. |

## 3. Classification

Classes:
- **a** — available and compatible;
- **b** — available, needs an adapter;
- **c** — available but semantically different;
- **d** — missing.

The machine-readable version is in `negamix-classification.json`.

| Component | Class | Exact refs | Gap or difference |
|---|---|---|---|
| LD4 environment | a | ld4 `ld6.py:110,131`; `ld6_benchmark.py:54-165`; `ld6_public.py:28,71` | Python only. A native wrapper is a **decision point** to coordinate with Codex. |
| Exact PBS environment | b | cc `beliefs.hpp:144-183`; `belief_bootstrap_game.py:73`; ld4 `ld6_benchmark.py:142` | No PBS type and no single-edge step. |
| Sampled trajectories | b | #58 `search_rl.py:105`; Codex `sog_selfplay_leduc.py` | Leduc only; no generic sampler with separate RNG streams. |
| Bayesian update | b | cc `beliefs.hpp:144-205` | Propagated through the whole game. At zero mass the joint falls back to the prior and the factored form goes to 0. Upstream instead adds 1e-80 before normalizing (audit §2). |
| Public-state tree | a | cc `implicit_game.hpp`; ne `horizon.hpp`, `forest.hpp` | – |
| Depth-limited subgame builder | b | ne `forest.hpp:81`, `window.hpp:41`; #58 `Subgame` | Needs a root at an arbitrary PBS and a horizon counted in plies. |
| CFR variants | b | cc `optimizer.hpp:59-131` | No upstream-exact LCFR (audit §4), no FP, no vanilla CFR. |
| Random-iteration stop | d | #58 only (`local_search.py:261`, t ∝ t^γ) | No snapshots of the played profile and no samplers. Upstream uses uniform t in self-play and linear-even t in eval (audit §6). |
| Leaf-value queries | a | ne `evaluators.hpp:50,260,1444` | Typed conditional values at the played profile, which is CFR-D. CFR-AVG is not native. |
| Batched neural evaluation | b | s7 `FrozenNetwork.values`; ne `cpp-ext` nnue; cc `negamix_interface.py:88` | Synchronous; no cross-actor batching. |
| Value net (PBS → CFVs) | c | cc `negamix_nnue.py`; #58 `Values`; Codex CVPN | NNUE targets are on-trajectory policy evaluation, not subgame values at arbitrary PBS. #58 and the CVPN are tied to Leduc. |
| Policy net | b | NNUE policy head; #58 `Blueprint` | Upstream has no policy path at all (audit §8). |
| Replay | b | #58 `search_rl.py:63`; Codex reservoir; s7 npz | No version tags and no reuse accounting. |
| Trainer | b | cc `nnue_loop.py`; s7 `search_training.Trainer`; #58 | – |
| Actor/trainer synchronization | d | – | Everything is synchronous. Upstream syncs every epoch, without versions, and can swap weights mid-solve (audit §11). |
| Checkpoint registry | b | cc `calibration_state.py:30,95`; `negamix_interface.py:51` | Examples carry no version ids. |
| Recursive strategy assembly | b | ne `solver.hpp:190-231`; #58 `safe_agent`; Codex deploy | No reach-weighted mixture of K sampled to-leaf strategies (audit §12). |
| Full-game exact exploitability | a | cc `procedural.hpp:208-232`; s9a; ld4 `ld6_public.py:71`, `ld4_reference.py` | – |
| SoG growing tree | b | #79 `sog_leduc.hpp` | Leduc-specific. Generalizing it is a **decision point** to coordinate with Codex. |
| SoG query buffer | b | Codex `sog_nnue_training.py` | Leduc only. |
| SoG recursive queries | d | – | Only oracle-teacher queries exist. |
| CVPN | b | Codex `sog_value_inference.py`; #76 | Leduc encoders. |

## 4. Upstream assumptions that do not carry over [source: audit, Hidden assumptions]

- **Independent private hands, with no card removal.** Leduc has a shared deck and violates this. LP3 and LP13 need the joint `BeliefModel`.
- **The public state is (last bid, player) only.** Leduc has a board card dealt mid-game, so it has chance after the deal.
- **Strict alternation with depth 2:** upstream training data contains only player-0 roots. A Negamix port should add player-1 roots, at odd horizons, as an explicit ablation.
- **Value-only learning:** upstream never trains a policy, so L4 has no upstream fixture.
