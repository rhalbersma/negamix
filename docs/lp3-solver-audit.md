# LP3 frozen-network PDCFR+ solver audit

Data and tables: [`results/lp3-solver-audit/`](../results/lp3-solver-audit/README.md). Harness:
`training/lp3_solver_audit.py`. Tests: `training/test_lp3_solver_audit.py`. Builds on PR #156
(`docs/pvb-rl-reboot.md`).

## Question

Does spending more PDCFR+ iterations k make the deployed LP3 policy stronger, or does it only solve an inaccurate
neural approximation more precisely?

## Answer

**Under #156's deployment scheme, more iterations do not make the deployed policy stronger, and the network is not
the main reason.** The scheme re-solves every public step independently, keeping only the root-depth rows. Three
results show this:

* With the frozen NNUE, global exploitability of the deployed average policy (mean of the 4 final experiment-E
  checkpoints) is 0.602 at k=8, 0.739 at k=32 and 0.606 at k=1024. All of these are worse than the unsearched
  P-head (0.421).
* The same scheme with exact equilibrium continuation values at the frontier (ORACLE (a)) stays at 0.51 to 0.72
  from k=8 to k=1024.
* The same scheme with no network and no truncation (depth=None exact re-solving at every public step) stays at
  0.52 to 0.56 from k=32 to k=1024.

Even perfect values and very large k cannot fix this composition. That is **case D for the #156 scheme**.

**Under the ReBeL composition, iterations do help, but only when the frontier values are right.** In this
composition the search runs once per betting round, its profile is played on every public state of the round, and
the next round's root beliefs come from the same played profile. ORACLE (a) global exploitability then falls
monotonically: 0.228 at k=8, 0.069 at k=32, 0.032 at k=128 and 0.020 at k=1024. With the NNUE it improves from
k=8 to k=32 (0.338 to 0.248, already better than the P-head's 0.421) and then plateaus at 0.27 to 0.28 up to
k=1024. Local convergence in the fixed reference game also plateaus, at about 0.04 to 0.05. Under correct
composition this is **case B**: beyond about k=32, the iterations solve the NNUE's moving local game more precisely
without improving the deployed policy. The next lever is value and belief consistency (calibration of off-path and
zero-range types), not k.

## Setup (held fixed; only k varies)

* **Networks.** Experiment E saved only its final models, so no early checkpoint exists. The earliest available
  network is the generation-0 seeded random initialisation (`init_s0`, `init_s42`), reproduced exactly; its
  zero-ply exploitability of 1.2024 / 1.2012 matches the logs. The final networks are `g128_{ri,root}_s{0,42}`. The
  networks were frozen and not retrained.
* **Search.** The unchanged `pvb_rl_search.Search` with depth `'round'`, cold start (warm=False, as in E), and the
  C++ retained PDCFR+ kernel with negative-regret retention (built for this audit; the numba control is bitwise
  identical). k is one of 8, 32, 128, 256, 512 or 1024. LP3 has 96 public states. With the `'round'` horizon, 6
  searches are depth-limited (round 1, with NNUE leaves at round-2 public states) and 90 are full-depth (round 2,
  exact terminals, no network).
* **Three output policies per search.**
  * *current*: the post-update iterate, which is #156's `target='last'`.
  * *average*: the kernel's average with weights ∝ t^5, i.e. the realization-weighted PDCFR+ average and the
    policy deployed in E. It was verified against the recorded snapshots in
    `test_average_is_t5_realization_weighted_snapshots`.
  * *sampled*: one iterate pi^T with Pr(T=t) = t^5 / Σ t^5, the same weight as `Search.run(play='sampled')`.
* **Global evaluation.** The exact best-response observer (`four_quadrant_cfr.exploit`, NashConv/2, tree payoff
  units) is applied to the complete deployed policy. At k=8 the per-step average reproduces #156's logged
  `expl_search_average` exactly.
* **The only code change to #156.** `Search.run` now also stores its per-iteration snapshots and weights as
  read-only attributes. Behaviour is unchanged: E0 parity, all 10 `test_pvb_rl` tests, and the C++ retained versus
  numba bitwise test (which now runs because the module is built) all pass.

### What the deployment code does exactly (composition of the smp arm)

* **Per-step scheme** (`Deployer.deploy`, the #156 `search_policy` semantics). Public states are visited in level
  order, and every not-yet-assigned public step is searched. The search's root beliefs come from the deployed rows
  of all earlier steps, via `bench.inputs(p)`. Only the rows at the search root's public depth are kept; deeper
  rows are discarded and re-solved later. For *sampled*, T is drawn once per search, and pi^T's root-depth rows are
  deployed. Later searches' beliefs therefore come from that sampled profile, not from the average or the P-head,
  but only for one step. The sampled iterate is **not** played for the rest of the local subgame. Every public step
  re-solves, which deviates from ReBeL's rule.
* **Per-round scheme** (`Deployer.deploy_rounds`; arm label `per-round`; a new arm added alongside the per-step
  arm, which is kept). One search is run at each subgame root: the initial state, then every first public state of
  round 2. The chosen profile, which for *sampled* is the single pi^T with T drawn once, is played on every interior
  public state of that subgame. The next subgame's root beliefs are propagated from that same played profile. This
  is ReBeL's composition rule, checked by `test_per_round_sampled_plays_one_iterate_per_subgame`.
* **The P-head's only roles in global deployment.** The P-head never sets beliefs in either global scheme. It is
  used only (i) as the oracle-(b) continuation policy, and (ii) to choose the FIXED PBS set for the *local* audit
  and the V-head audit: the 6 depth-limited roots, with ranges taken from the P-head zero-ply deployment so that
  they do not change with k. The phrase "root PBS from the P-head deployment" in the tables refers only to that
  local audit and value-error set.
* **Round-2 full-depth searches, per-step scheme.** Yes, they are re-solved independently: each round-2 public step
  is solved from its own root PBS, with no gadget and no consistency constraint with the previous step's solution.
  They use no network, so they test the composition 𝒞 directly.
* **Round-2 full-depth searches, per-round scheme.** There is one independent solve per round-2 subgame root, from
  that root's PBS, and its profile is kept for the whole round.

## Results

Means are over the 4 final checkpoints. The (a) arms and the exact re-solve arm are network-independent.
Per-checkpoint numbers are in `results/lp3-solver-audit/tables.md`.

### 1. Global exploitability, average policy

| k | NNUE per-step | NNUE per-round | (b) per-step | (b) per-round | (a) per-step | (a) per-round | exact re-solve per-step |
|---|---|---|---|---|---|---|---|
| 8 | 0.602 | 0.338 | 0.742 | 0.613 | 0.569 | 0.228 | 0.715 |
| 32 | 0.739 | 0.248 | 0.807 | 0.578 | 0.717 | 0.069 | 0.550 |
| 128 | 0.615 | 0.283 | 0.731 | 0.563 | 0.596 | 0.032 | 0.515 |
| 1024 | 0.606 | 0.283 | 0.717 | 0.564 | 0.595 | 0.020 | 0.527 |

* **Current and sampled policies.** These are worse than the average everywhere:
  * NNUE per-step: current 0.95 to 1.29, sampled 1.00 to 1.25.
  * NNUE per-round: current 0.44 to 0.64, sampled 0.46 to 0.73.
  * (a) per-round, k=1024: current 0.154, sampled 0.080.
  The average is the policy to deploy. The sampled policy improves with k only under oracle (a) per-round (0.446 at
  k=8 to 0.080 at k=1024).
* **Per-checkpoint, NNUE per-round, k=8 to k=1024 (zero-ply P-head in parentheses).**
  * ri_s0: 0.374 to 0.313 (0.288)
  * ri_s42: 0.373 to 0.254 (0.302)
  * root_s0: 0.321 to 0.202 (0.530)
  * root_s42: 0.283 to 0.365 (0.566)
  Seed variance is large. Per-round search beats the P-head for 3 of 4 checkpoints at its best k.
* **Generation-0 networks** (zero-ply 1.20):
  * NNUE per-step: 0.83 at k=8, 1.04 at k=1024, which gets worse with k.
  * NNUE per-round: 0.53 to 0.57, flat.
* **Per-step control: round-2 searches held at k=8, only the 6 depth-limited searches at k (`avg@k8full`).** The
  mean over finals is 0.58 to 0.66 at every k. Neither part of the per-step scheme improves with k.

### 2. Local convergence in a FIXED reference game

The reference game is built in three steps. The frontier beliefs of the final iteration are frozen. The arm's leaf
values are evaluated once at those beliefs. Each policy's local NashConv/2 is then measured exactly, by best
response per unit of PBS mass, in that fixed game.

Mean over 6 PBSs and the final checkpoints, average policy:

* **NNUE:** 0.071 (k=8), 0.054 (k=32), 0.044 (k=128), 0.039 (k=256), 0.042 (k=512), 0.052 (k=1024).
* **(b) P-head continuation:** 0.010 down to 0.0001. This arm converges.
* **(a) equilibrium continuation:** 0.094 (k=8), 0.039 (k=32), 0.056 (k=128), 0.039 (k=1024).

**Drift is the measure of how far this reference is from the true moving game.** The table tracks the frontier
beliefs and values of iterations t ≥ k/2 against the final iteration.

| k | NNUE belief TV (tail max) | NNUE value drift (1/scale) | (a) value drift (1/scale) |
|---|---|---|---|
| 8 | 0.156 | 0.065 | 0.055 |
| 1024 | 0.020 | 0.008 | 0.026 |

The beliefs are still moving at k=1024.

**Interpretation.** Exact PDCFR+ in a game with belief-independent leaves converges to below 1e-3 (test). The
P-head continuation values depend on the beliefs only through conditioning, and that arm converges too. The NNUE
values and the equilibrium values depend on the beliefs in a non-smooth way. PDCFR+ then chases a moving target
and never settles into an equilibrium of any single fixed local game. So the honest local verdict is that the
local game itself is not stationary, rather than that the solver is not converging.

**Limitation.** The fixed reference uses only the final-iteration beliefs. A policy can be low-exploitability in
the true moving local game and still look exploitable here, and vice versa.

### 3. Frontier-value errors

Errors are |NNUE − exact| at the frozen frontier beliefs of the NNUE search.

* **Reach bins.** The bins use the global joint reach rho of the frontier PBS: on-path is rho ≥ 1e-2, low-reach is
  1e-5 ≤ rho < 1e-2, and off-path is rho < 1e-5. Own types with zero range form a separate bin.
* **Final checkpoints, k=8, weighted mean in 1/scale units:**

| bin | vs V* (equilibrium) | vs V^P-head |
|---|---|---|
| on-path | 0.088 | 0.095 |
| low-reach | 0.071 | 0.123 |
| own type at zero range | 0.209 | 0.124 |

* **Off-path.** Off-path frontiers almost never occur at the final checkpoints. At the init networks they appear
  only at k=128, with error 0.23.
* **Comparison with the 0-ply errors.** #156 reported a maximum 0-ply value error of 0.66. Here the maximum
  frontier error is 0.88 at the final checkpoints, in the zero-range bin, and 1.01 over all checkpoints and k.

### 4. Cost and matched work

* **Per-step deployment, NNUE** (`tables.md` has columns for evaluator rows, node visits and wall time):

| k | evaluator rows | node visits | wall |
|---|---|---|---|
| 8 | 714 | 1.8e5 | 0.5 s |
| 1024 | 86 058 | 2.3e7 | 44 s |

* **Per-round deployment:**

| k | evaluator rows | wall |
|---|---|---|
| 8 | 255 | 0.2 s |
| 1024 | 30 735 | 11 s |

* **Matched work.** Per-step NNUE is flat to worse across two orders of magnitude of work. At every matched level
  of work, the per-round NNUE is below the per-step NNUE: for example, at about 1e3 rows it is 0.248 against 0.60
  to 0.74. Per-round's best value comes at k=32, about 1e3 evaluator rows and 0.5 s. Oracle (a) costs about 10× the
  NNUE wall time because it solves an LP per frontier per call. That oracle overhead is not counted as search cost.

## Causal interpretation (A/B/C/D)

* **Per-step scheme (#156 as deployed): D.**
  * Local convergence improves only weakly with k.
  * Global exploitability does not improve with the NNUE, with oracle (a), or with exact depth=None re-solving.
  * The re-solves are independent, have no gadget or consistency constraint, and keep only root-depth rows.
    Exploitability measured over that composition does not go down as values become exact and k grows. The
    bottleneck is therefore the scheme, not the values or the iterations.
  * Evidence: the exact re-solve arm, which has no network and no truncation, reaches 0.53 at k=1024. The same
    full-depth solve as a single game-tree search would converge to 0.
* **Per-round (ReBeL-composed) scheme: B.**
  * Oracle-(a) global exploitability improves monotonically with k (0.228 to 0.020).
  * NNUE global exploitability improves only from k=8 to k=32 and then plateaus at about 0.27.
  * NNUE local convergence stalls at 0.04 to 0.05 while the frontier beliefs keep drifting.
  * More k therefore stops paying once the NNUE's frontier values become the binding error. Priorities, in order:
    1. Fix the composition: re-solve once per subgame and keep the beliefs consistent.
    2. Value and belief consistency: calibration of off-path and zero-range types, and conditioning on the beliefs.
    3. Only then consider larger-k native search and RL.

**Caveats.**

* The checkpoints' value heads were trained on k=8 targets under per-step search. Their errors at other k values
  and under the other composition are partly a train/test mismatch.
* The per-round oracle-(a) arm still re-solves round 2 without a gadget. Its 0.020 shows that in LP3 the
  consistency loss is small once round 1 is played consistently.

## What does the V-head approximate?

The audit compares the NNUE V-head with three reference functions:

* **V\***: the equilibrium continuation, from a sequence-form LP (HiGHS) at the frontier beliefs. The scalar PBS
  value is unique. The per-type vector is not unique; this solver selects HiGHS's vertex equilibrium, and each type
  receives its best-response value against the opponent's equilibrium strategy.
* **V^P-head**: the network's own P-head plays the continuation.
* **V^deployed**: the deployed per-step average re-solving policy, for the same checkpoint and k, plays the
  continuation. This was affordable, and was run at k = 8, 32 and 128.

**V\* selection spread.** A second equilibrium selection, from a 1000-iteration cold-start PDCFR+ average (local
NashConv ≤ 5e-4), was compared with the LP vector:
* types with positive range: spread 0.000;
* types with zero range: spread 0.024 (mean; 1/scale).

The vector is effectively unique except where a type is never reached.

**Final checkpoints, k=8, |V_NNUE − V_ref| (weighted mean, 1/scale), signed bias in parentheses:**

| context | V* | V^P-head | V^deployed |
|---|---|---|---|
| scalar, on-path | 0.036 (−0.027) | 0.035 (−0.025) | 0.038 (−0.017) |
| vector, on-path | 0.087 | 0.092 | 0.096 |
| vector, low-reach | 0.076 | 0.123 | 0.101 |
| vector, zero-range own type | 0.203 (−0.152) | 0.120 (+0.031) | 0.113 (+0.011) |

**Answer: a hybrid.**

* **On-path.** The three references cannot be told apart. The V-head is about equally far from each, with
  0.035 to 0.038 error on the scalar and 0.09 on the vector, so this audit cannot say which one it learned.
* **Low-reach.** It is closest to V\*.
* **Own types at zero range** (the off-equilibrium-type values that drive regrets of unplayed actions). It tracks
  policy evaluation (V^P-head / V^deployed, bias near 0). It does not track equilibrium best-response values: it
  sits 0.15 below them on average. It systematically under-values deviations, which is exactly the error that
  makes a re-solve's off-path regrets wrong.

**Likely cause.** #156's training mixes search-backed values (iteration-averaged backups of the k=8 search) with
realised terminal returns under re-solved play (the outcome anchor, with weight 0.25 and about 20% of value
targets). Both are policy-evaluation-like signals for unplayed types. Nothing in the targets supplies
best-response values for types the played profile never reaches.

These are offline diagnostics only. None of the references was used, or is proposed, as a training target.

## Limitations

* **No early checkpoints were saved.** Generation-0 random networks stand in for "early". Intermediate generations
  are not covered.
* **The fixed local reference ignores belief drift by construction.** The drift is reported separately and is
  non-negligible.
* **Sampled-policy statistics are noisy.** Global sampled values use 4 draws, and local sampled values are an
  expectation over 64 deterministic quantiles of T.
* **Oracle (a) leaves some values unconstrained.** Its vector values for zero-range types depend on the
  equilibrium selection (spread 0.024). Opponent rows at zero-reach infosets are arbitrary but carry no weight.
* **Oracle (b) uses a fixed continuation policy.** It is the P-head's zero-ply policy with its own propagated
  ranges; it is not re-conditioned on the search's frontier beliefs.
* **LP3 is tiny.** It has 96 public states and 6 depth-limited searches. How much the composition matters, and
  where k saturates, may differ in larger games.

## Not run

* No retraining, no RL sweep, and no new checkpoints. The audit does not test larger-k training.
* The per-round arm was not run for the exact depth=None re-solve. With one search per round, the first search is
  the full game and is trivially exact.
* The per-round arm was not run with a gadget or safe re-solving for round 2.
* V-head references were computed only at k ∈ {8, 32, 128}, and only for the per-step V^deployed. V^deployed
  under the per-round scheme was not computed.
* No direct distance was computed between the reference functions themselves. The "indistinguishable on-path"
  claim rests on the V-head being equally far from all three, not on a measured reference-to-reference gap.
