<!-- SPDX-License-Identifier: BSL-1.0 -->
# L-series roadmap: L0–L8, and the next implementation gate

Related documents: `rebel-audit.md` (upstream facts, cited as "audit §n"), `negamix-mapping.md` (what exists), `pipeline-skeleton.md` (interfaces and invariants I1–I11) and `ld4-upstream-baseline.md` (upstream LD4 numbers).

## Conventions

**Game order.** Smallest first:
1. KP3
2. KP13
3. LD4 (Codex's #128 adapter; the bridge to upstream parity)
4. LP3
5. LP13
6. LD6

**Threshold tags.**
- **[F]** The threshold is fixed now.
- **[P]** The threshold is set after the named pilot, as the pilot's median across seeds times a margin stated with the pilot.

**Work counters, recorded at every milestone:**
- history visits, half-steps, leaf queries and network forwards;
- oracle solves and their iterations;
- Adam steps;
- examples inserted and consumed, and the reuse ratio;
- wall time (charged and offline, separately) and peak RSS.

**Failure diagnostics, recorded at every milestone:**
- exact exploitability, per seat and per type;
- value error split by origin, recursion depth, public depth, belief-distribution tag and zero-range types (M > 0, x = 0);
- target variance for the same PBS across sampled t, network versions and seeds;
- train-vs-query belief shift (TV per public state).

**Standing statement.** A–E calibration establishes neither value generalization to arbitrary PBS nor convergence of recursive learning. L1 and L2 test those two properties directly.

## L0: exact PBS environment and sampled trajectories

- **Depends on:** none.
- **Games:** KP3 and LD4 (the gate), then LP3, KP13, LP13 and LD6.
- **Parity fixtures:**
  - I1 and I2 for the uniform policy, Dirichlet(1) policies (seeds 0 and 42) and the PDCFR+ reference policy;
  - public-state frequencies over 2²⁰ rollouts against exact public reach;
  - LD4 public-state count = 256, with the deal table matching `reference.json`.
- **Accept when:**
  - I1 and I2 pass [F];
  - χ² p > 1e-3 on both seeds [F].
- **Failure diagnostics:** the first divergent public path; factored-versus-joint discrepancies.

## L1: oracle-supervised PBS value learning

- **Depends on:** L0 and the gate's Oracle.
- **Games:** KP3, then LD4, then LP3 (reusing #37 `pbs_value` and the s7 recipe), then LP13.
- **Data.** Oracle values at PBSs drawn from:
  - training: D_on, self-play under several policies;
  - held out:
    - D_dirichlet;
    - D_deepstack;
    - D_rare_tiny (1e-6);
    - D_rare_zero;
    - D_forced;
    - D_policy_shift (beliefs induced by held-out policies).

  Splits are by trajectory, never by row.
- **Model:** the upstream MLP (2×256, LayerNorm, GELU, Huber). LD4 uses the upstream query layout; KP3 and LP3 use one-hot observations.
- **Fixtures:**
  - oracle residual gap ≤ 1e-9 on LD4 and KP3 [F];
  - mass-weighted PBS MAE on D_on falls ≥ 10× from initialization [F].
- **Accept when:**
  - off-distribution MAE ≤ k · on-distribution MAE, for every held-out tag [P];
  - the **decision-relevant loss** is ≤ ε_L1 [P]. This loss is the exploitability of a depth-2 searched agent with network leaves, minus the same agent with oracle leaves.
  - Pilot for both: 3 seeds × 2^16 examples on KP3 and LD4. k and ε_L1 are each the pilot median × 2.
- **Failure diagnostics:** error against belief entropy and against minimum type mass. Zero-range types are reported separately and excluded from the gate.

## L2: memoized or tabular recursive bootstrapping

- **Depends on:** L1 fixtures and the gate kernel.
- **Games:** KP3, then LD4.
- **Setup:** an exact memo table keyed by (obs, ranges digest) replaces the network. Labels are root value targets of depth-2 solves whose leaves read the table.
- **Fixtures:**
  - at recursion depth 0 (oracle leaves) the result equals full depth [F, ≤ gate tolerance];
  - **amplification:** inject leaf noise ε ∈ {1e-4, 1e-3, 1e-2} at recursion depth d and report the root error per bootstrapped level;
  - **fixed point:** iterate the labels to convergence and compare them with the oracle on D_on and D_dirichlet.
- **Accept when:**
  - fixed-point error on D_on ≤ 10× the solver residual [F];
  - amplification has been measured and reported [F]. No bound is set until the mathematical audit supplies one.
- **Failure diagnostics:** per-level error growth; PBS revisit counts.

## L3: minimal value-only ReBeL

- **Depends on:** L0–L2.
- **Games:** KP3, then **LD4 against upstream 1x4f**, then LP3. Leduc breaks upstream's independent-hands assumption, so LP3 uses the joint `BeliefModel`.

**Primary parity arm: CFR-D**, as in the README commands and the `cfr` checkpoints.
- Solver:
  - schedule `lcfr-upstream`;
  - depth 2 plies;
  - T = 1024 half-steps.
- Iteration sampling:
  - self-play t ~ U{0..1024}, i.e. sampler mode `upstream_inclusive`; `played_only` is the research control;
  - eval t ∝ t/2+1 over even t. This train/eval mismatch is an upstream fact, recorded in audit §6.
- Self-play: ε 0.25, one explorer per walk, `sample_leaf`.
- Targets:
  - two examples per root, one per traverser;
  - value target = linear mean over played iterates (`iterates=upstream`).
- Network: 19→256→256→4 with LayerNorm and GELU.
- Training:
  - Huber loss; Adam 3e-4, with the learning rate halved at epochs 399 and 799; clip 5;
  - batch 512; 25,600 examples per epoch; train/gen ratio 4;
  - 2M FIFO replay, sampled uniformly.

**Secondary arm:** FP, the shipped yaml default.

**Ablations** (one change each):
- `same_weights=True`;
- `iterates=played_only`;
- player-1 roots (odd horizon);
- PDCFR+ or DCFR+ with I5 and I6 enforced;
- CFR-AVG leaves.

**Fixtures:**
- with an oracle leaf net, the solver's root values equal the oracle's [F, ≤1e-9];
- `lcfr-upstream` full-tree exploitability at T = 1024 equals upstream `full_tree` (5.153e-4 measured; upstream casts win probabilities to float at `subgame_solving.cc:785`, so parity tolerance is ~1e-8, not 1e-9; see `ld4-upstream-baseline.md`) to ≤1e-8 [F].

**Accept when:** the final eval exploitability lies within the upstream band.
- Eval: the 1,024-repeat mixture at epochs 980, 1000 and 1020.
- Upstream reference: 0.01115 (measured mean of epochs 980/1000/1020; paper 0.017) for the CFR arm, 0.041 (paper only; FP checkpoints not yet evaluated) for the FP arm.
- Band [P]: the spread over 3 upstream seeds and 3 Negamix seeds, × 1.5.
- Upstream cost reference for budget matching: ≈71 generation thread-hours to epoch 1000 (extrapolated) and 24.9 samples/s per generation thread (measured).

**Failure diagnostics:**
- target noise, split by sampled t, version staleness and the replay version mix;
- held-out PBS error on the L1 sets;
- the trainer metric (average assembly) against the sampled mixture.

## L4: ReBeL policy warm starts

There is no upstream fixture: upstream has no policy path.

- **Depends on:** L3.
- **Games:** LD4, LP3.
- **Arms:**
  - cold;
  - policy-only;
  - paper App. J (best-response regrets × 15, average seeded);
  - S7e PDCFR+-compatible regrets.
- **Policy targets:** the subgame average versus the sampled played iterate.
- **Fixtures:**
  - with a perfect policy, half-steps to gap τ are no more than cold [F];
  - warm-versus-cold value-target bias against the oracle.
- **Accept when:** half-steps to τ fall ≥ 2× at equal or better L3 exploitability [P]. Pilot: 2 seeds, 256 epochs.

## L5: SoG query buffer with balanced search

- **Depends on:** L3. The query buffer reuses ReplayBuffer.
- **Games:** KP13, LP3.
- **Arms:**
  - oracle queries (Codex-equivalent; cf. #76);
  - **recursive queries**, solved with the current network as leaves.
- **Fixtures:**
  - with an oracle network, the recursive arm equals the oracle arm [F];
  - LP3 query and target semantics match #76 on a frozen replay sample [F].
- **Accept when:** the recursive arm reaches the oracle arm's exploitability within a factor r at matched work [P]. Pilot: 2 seeds, 128 episodes.

## L6: SoG growing tree with recursive queries

- **Depends on:** L5, plus a **decision point**: generalizing Codex's `LeducSoG` (#79) needs coordination with Codex.
- **Games:** LP3, then LD4 and LP13.
- **Fixtures:** expansion decisions, caps and policies are bitwise equal to #79 on LP3 at 0, 5 and 33 simulations [F].
- **Accept when:** LD4 exploitability is no worse than L3's at matched work [P; pilot as in L5].

## L7: controlled MLP → NNUE substitution

- **Depends on:** the frozen L3 and L5 datasets.
- **Games:** LD4, LP3.
- **Setup:** swap only the network. Targets, replay, optimizer and budgets stay fixed.
- **Fixtures:** native and Torch inference agree bitwise, or to 1e-15 (ne `cpp-ext` nnue) [F].
- **Accept when:**
  - held-out MAE on every L1 tag is within ±10% of the MLP's [F];
  - L3 exploitability is no worse than the L3 band allows [P].

## L8: Negamix-specific extensions

- **Depends on:** L7.
- **Games:** LP13, LD6.
- **Extensions:**
  - safeguarded PDCFR+ and h-PDCFR+ inside subgames, with I5 and I6 enforced and the LP3 λ = 1 period-2 transient (#125) as the stability control;
  - learned beliefs (the D and E contexts);
  - selective search (native S3/S4; #124's interfaces, read-only);
  - S2a accumulated deployment versus sampled deployment.
- **Accept:** per extension, by ablation against L7 [P per extension].

## Decision points (coordination, not plan items)

1. A native LD4 `GameRules` wrapper. LD4 is Codex's.
2. Generalizing `LeducSoG` for L6.

## Questions for the mathematical audit

**Status.** No completed mathematical audit has been located. The owner posted an initial triage on #130 (comment 7406600255); it is **not** a reviewed proof. It has been applied here:
- I5 and F6 now have two sampler modes;
- I8 is split into I8a and I8b;
- the two kinds of zero are separated in `pipeline-skeleton.md` §1.

The triage also notes:
- the convexity of NashConv justifies the mixture as an upper bound only for complete, fixed profiles;
- any recursion bound needs a stated norm, a nonexpansive operator and coverage of the counterfactual PBS;
- the guarantees of predictive or discounted variants are not inherited automatically.

Use the labels `[source]`, `[derived]`, `[hypothesis]` and `[tested]`. The questions below still need an independent, rigorous audit.

1. **Zero range.** PBS values depend on the selection made for types with zero range but positive opponent mass.
   - Is a value function defined only up to that selection enough for ReBeL's and SoG's guarantees?
   - Which target should be masked?
2. **Sampling versus averaging weights.**
   - Must the stopping-iteration distribution equal the value-averaging weights (linear, t^γ)?
   - What does upstream's uniform-t self-play against linear-even-t eval imply?
   - What does odd t imply, where the two players have unequal update counts?
3. **Accumulated versus sampled deployment.** Is there a convergence or safety statement for S2a's realization-weighted accumulated deployment, compared with ReBeL's sampled deployment?
4. **Recursion amplification.** Is there a per-level error bound for L2? Does it require belief coverage off the trajectory?
5. **Value semantics.**
   - Do upstream's values (per hand, against the opponent's normalized belief, one traverser at a time) match the paper's infostate value?
   - How should player-1 roots be represented?
6. **Predictive optimizers.** Do the CFR-D guarantees hold with predictive or discounted optimizers when the played iterate is the predicted one?

## Recommended next implementation gate: G-L0/3a, an exact-leaf ReBeL subgame kernel on LD4

The gate is pure Python with no network.

**Why this gate.**
- It unblocks L0–L3 together.
- It uses only available code: Codex's LD4 adapter (read-only import) and the cc Python stack.
- It touches nothing that is off-limits.
- It yields the first upstream parity number.

**Code.** Flat modules in `training/`:

| Module | Contents | Size |
|---|---|---|
| `lseries_rng.py` | the five RNG streams | ~60 lines |
| `lseries_pbs.py` | `PBS` and `BeliefUpdater`, over `LD6Benchmark('ld4')` (factored) and `Benchmark('kuhn')` (joint) | ~150 lines |
| `lseries_subgame.py` | `SubgameBuilder` rooted at any PBS with a horizon in plies; leaf public states and entry types | ~200 lines |
| `lseries_solver.py` | alternating CFR-D kernel; `lcfr-upstream` plus `cfr_optimizer.SCHEDULES`; `played(t)` snapshots; `value_target` options; samplers `uniform_closed`, `linear_even` and `same_as_value` | ~300 lines |
| `lseries_oracle.py` | exact leaf evaluator: full-depth subgame solve to gap ≤1e-9, memoized by PBS digest | ~120 lines |
| `lseries_assemble.py` | sampled to-leaf recursive strategy, reach-weighted mixture, and exact exploitability via `ld6_public.exploit` | ~150 lines |
| `test_lseries_gate.py` | fixtures F1–F10 | ~500 lines |

**Fixtures that must pass.**
- **F1 (I2) [F].** Bayes parity on all 256 LD4 public states and on all KP3 states, for 3 policies, to ≤1e-15.
- **F2 (I1) [F].** Stream isolation, and χ² p > 1e-3 over 2²⁰ LD4 rollouts.
- **F3 (I4) [F].** On a full-depth subgame at the root, `Dcfr{1,1,1}` and PDCFR+ equal `cfr_optimizer` bitwise for 64 rounds.
- **F4 [F].** The full-depth root value at uniform beliefs is +0.0625, within the exact residual gap of the returned average.
- **F5 [P].** Run depth-2 CFR-D with oracle leaves at the root and at 32 sampled PBSs.
  - Report truncated-game exploitability and root-value error against full depth at T ∈ {64, 256, 1024}.
  - Report the T-exponent and compare it with #58's T^-0.26 in Leduc.
  - This run is the pilot. The regression threshold is the T = 1024 value × 2.
- **F6 (I5) [F].** Over 10⁴ draws, `played(t)` digests equal the evaluator-input digests. `played_only` never draws the post-final profile. `upstream_inclusive` draws it with probability 1/(T+1), and the test demonstrates this difference. Odd t is tested separately.
- **F7 (I6, I7) [F].** The last-iterate perturbation bound, the synthetic period-2 fixture, and the exact-enumeration identities with `same_weights=True`.
- **F8a/F8b (I8a, I8b) [F].** On-policy root values match an independent evaluation of the average; best-response root values match `typed_best_response`.
- **F8 (I9) [F].** With oracle leaves on KP3, the Assembler equals explicit enumeration of the iteration mixture.
- **F9 [reported].** LD4 exact exploitability of the oracle-leaf ReBeL agent, with 1,024 repeats and linear-even t.
- **F10 [F].** `lcfr-upstream` full-tree exploitability at T = 1024 equals (5.153e-4 measured; upstream casts win probabilities to float at `subgame_solving.cc:785`, so parity tolerance is ~1e-8, not 1e-9; see `ld4-upstream-baseline.md`) to ≤1e-8.

**Size and compute.**
- About 1,000 lines of code and about 500 lines of tests.
- Minutes on one core: LD4 has 8,177 histories, and oracle solves are memoized.
- The whole suite should finish in under 10 minutes under `nice -n 19` with single-threaded BLAS.

**Out of scope for the gate:** networks, replay, actors, Leduc, any native C++ change, and any second LD4 implementation.

**Prerequisite:** Codex's LD4 modules must be importable. Either #128 merges into `research/calibration-controller`, or the gate branch stacks on `research/ld4-calibration`. That choice needs coordination with Codex.
