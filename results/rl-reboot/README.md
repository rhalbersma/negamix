<!-- SPDX-License-Identifier: BSL-1.0 -->
# PVB RL reboot: results archive

Contract: `docs/pvb-rl-reboot.md`. Driver: `training/pvb_rl_loop.py`. Batch runner: `run_batch.sh` (at most 4
concurrent processes, `nice 19`, single-threaded BLAS). Tables: `summarize.py <dir>`.

**Units.** Exploitability is NashConv/2 in tree payoff units (#145 native). Thresholds 0.1 / 0.01 / 0.001.
**Columns.**
* `zp`: zero-ply policy-head exploitability under its own exact ranges.
* `search cur/avg`: the deployed search policy (re-searched at every public state).

**Crossings.** "1st gen ≤ x" is a **first crossing at an evaluation point**, not sustained achievement. No RL result
here is formally certified.

## E0: solver reference (not RL)

The RL search at full depth (`depth=None`, cold start, C++ retained kernel nu = 1, `check=True`) is compared with the
existing numba full-tree PDCFR+ on MP/RPS/RPS*/KP3/LP3, k ∈ {1, 8, 32, 128, 512}. Data: `e0/e0_pdcfr.json`.
* The policies are bitwise equal (max |Δ| = 0).
* Retained-vs-clipped parity holds at every seat update.
* Negative regret is carried: 7 entries in KP3 and about 250 in LP3 at k = 512.
* The existing suites pass on this branch: `e0/test_retained_cfr_optimizer.txt` (9 passed, 88 subtests) and
  `e0/ctest.txt` (8/8).
* The new deterministic suite passes 10/10: `e0/test_pvb_rl.txt`.

| game | k | expl last | expl avg |
|---|---|---|---|
| RPS* | 32 | 5.0e-4 | 6.9e-5 |
| KP3 | 32 | 8.2e-4 | 9.5e-5 |
| KP3 | 128 | 7.3e-12 | 2.5e-8 |
| LP3 | 128 | 0.073 | 0.0068 |
| LP3 | 512 | 0.031 | 9.6e-4 |

In LP3 the PDCFR+ last iterate lags the average by 30× at k = 512. This bears on the choice of target strategy
(E3/E4).

## E1: RL-T, (1,1), tabular PVB-equivalent outputs, MP/RPS/RPS*/KP3, seeds 0 and 42

Setting:
* tables with random N(0,1) policy logits;
* Adam, lr 0.01, 20 fit steps per generation;
* 32 games per generation, 100 generations (3,200 games);
* λ = (1, 1, 0.25, 1).

`e1/v1_zero_init/` holds the archived first pass. With zero logits the uniform init is already the MP/RPS
equilibrium, so it was uninformative there; it otherwise agrees.

**Full table:** `e1/summary.md`.

**Findings**

1. **k is a no-op at d = 1 in alternating-move games for RL-T.** In KP3 only one player acts inside a one-ply
   horizon. The search is then a single-agent problem against fixed frontier values, and PDCFR+ jumps to [g]+, the
   greedy best response, after one update. k = 1 and k = 8 runs are identical to the last digit.
   * Under RL-N, k still matters, because the frontier values depend on the in-search beliefs.
   * In matrix games both players act inside the step, so k matters there.
2. **First-iterate warm starts stall.** With "first iterate = prior, fresh regrets, clock restart":
   * the matrix games plateau: MP 0.17, RPS 0.13 and RPS* 0.094 with the k = 8 last iterate;
   * KP3 plateaus at 0.09–0.11.

   The `avg` target helps a little: MP 0.036, RPS 0.02–0.06, RPS* 0.043, KP3 0.065–0.071. The search restarts from
   scratch each generation. Its few iterations are not a contraction toward equilibrium from an arbitrary prior, and
   the fitter cannot supply the missing averaging (it must not: §9 of the spec).
3. **A policy-warm regret seed makes PDCFR+ own the dynamics.** The seed is R~ = c·m_I·prior (c = 16, m_I the
   infoset's counterfactual mass), and the clock starts at t = 2 so that d_1 = 0.5 keeps the seed. This is the §10
   "R = cπ" warm start, documented as such. It carries **no** persistent-CFR guarantee.

   | game | seed 0 zp | seed 42 zp | 1st crossing ≤ 0.01 (gen) |
   |---|---|---|---|
   | MP | 0.0000 | 0.0000 | 10, 10 |
   | RPS | 0.0000 | 0.0000 | 20, 10 |
   | RPS* | 0.0056 | 0.0001 | 30, 20 |
   | KP3 | 0.031 | 0.035 | — (best 0.019 with the `avg` target) |

   The matrix searches are all full-depth, so the matrix results are model-based learning and **not** evidence of
   neural bootstrapping.
4. **KP3 bootstrapping is genuine but limited at d = 1.**
   * About 59% of the frontier nodes in the searches are tabular-frontier evaluations.
   * About 77% of the root records depend on a reachable frontier; 18 of 81 searches per generation are full-depth.
   * Half of the value targets per generation are terminal returns (one per root record).
   * The zero-ply value error is 0.12 (seed 0) and 0.68 (seed 42), as a max-abs over the reachable contexts.

   The tabular V ignores beliefs. The search policy (0.10–0.15) is therefore worse than the zero-ply policy
   (0.03–0.035): the belief-blind V is wrong once the strategy moves inside the search. This is the representation
   limit that RL-N's belief-conditioned V addresses.
5. **Recipe carried forward:** warm regret seed c = 16, clock0 = 1, k = 8, target `last`. These are pilot values,
   not tuned. The `avg` and k = 1 variants are kept as diagnostics.

## E2: SL, frozen targets: optimizer comparison for the PVB NNUE (KP3, LP3)

The external teacher is the full-tree PDCFR+ average after 256 iterations. The targets are its policy rows, its exact
conditional values and its exact posterior at its own ranges, on every public state. The loss code is the RL loop's,
1000 full-batch steps, seeds 0 and 42. Data: `e2/e2_{kuhn,lp3}.json`.

**This is SL: representation and optimizer validation only.**

`e2/v1_belief_override_bug/` is an archived failure. It exposed a loss bug: with exact ranges supplied, the NNUE's
`joint` is the override joint, so LB was identically zero. LB now trains the learned belief head (joint rebuilt from
`learned_ranges`). The E1 RL-T tables were not affected, because their joint was always learned.

| optimizer | lr | KP3 P/V/B @100 | KP3 P/V/B @1000 | LP3 P/V/B @100 | LP3 P/V/B @1000 | wall (LP3) |
|---|---|---|---|---|---|---|
| SGD | 1.0 | 4e-3 / 2e-4 / 2e-3 | 2e-4 / 4e-4–1e-3 / 5e-4 | 0.41 / 0.05 / 0.40 | 0.007 / 0.003 / 0.004 | 3.6 s |
| SGD+momentum 0.9 | 0.1 | 4e-3 / 3e-4 / 2e-3 | 1e-4 / 0 / 7e-5 | 0.40 / 0.034 / 0.17 | 0.005 / 0.001 / 0.001 | 3.6 s |
| Adam β1 = 0 | 1e-3 | 0.013 / 7e-4 / 0.011 | 3e-4 / 1e-4–3e-4 / 4e-4 | 0.19 / 0.027 / 0.14 | 0.006 / 0.002 / 0.005 | 4.4 s |
| Adam β1 = 0 | 1e-2 | 3e-3 / 3e-3 / 9e-3 | 1e-3 / 2e-3–5e-3 / 0.01 | 0.017 / 0.011 / 0.017 | 0.002–0.008 / 0.002–0.004 / 0.005–**0.108** | 4.2 s |
| Adam | 1e-3 | 0.024 / 1e-3 / 0.011 | 3e-4 / 0 / 2e-4 | 0.20 / 0.025 / 0.14 | 0.002 / 1e-4 / 0.003 | 4.3 s |
| **Adam** | **1e-2** | **3e-4 / 0 / 5e-4** | **3e-5 / 0 / 4e-5** | **0.009 / 0.004 / 0.03** | **3e-4 / 3e-5 / 0.004–0.01** | 4.4 s |

**Findings**
* Standard Adam at lr 1e-2 is the most accurate per step on policy and value in both games, at the same per-step
  work. Its LP3 belief at 1000 steps (0.004–0.010) is slightly worse than momentum's (0.001).
* Removing momentum from Adam (β1 = 0) is not safer in this detached-target regime: at 1e-2 one LP3 seed's belief
  diverged (0.108). This is a different regime from #155, where Adam's second-moment normalization broke direct
  NeuRD dynamics. Here Adam only regresses onto fixed targets.
* SGD needs lr ≈ 1 and is about 40× slower to a 1% policy fit on LP3.
* **Recipe for RL-N:** standard Adam, lr 1e-2, persistent moments across generations. It is the simple choice: no
  closures, no projections, no second network.

## E3: RL-N, (1,1), existing PVB NNUE from random init, KP3, seeds 0 and 42

Setting:
* the existing NegamixNNUE, random init;
* Adam, lr 1e-2 (E2), 50 fit steps per generation;
* 32 games per generation, 100 generations (3,200 games);
* the E1 warm regret seed c = 16, clock0 = 1, target `last`.

Full table: `e3/summary.md`.

| run | zp gen0 → final | max zp, last 3 evals | search cur | note |
|---|---|---|---|---|
| k = 8, const c (primary as planned) | 0.458 → 0.310 / 0.472 → 0.146 | 0.31 / 0.25 | 0.30 / 0.19 | oscillates 0.06–0.31: **not sustained** |
| k = 1, const c (diag) | 0.458 → 0.040 / 0.472 → 0.059 | 0.105 / 0.083 | 0.042 / 0.069 | better, still oscillating |
| k = 32, const c (diag) | 0.458 → 0.203 / 0.472 → 0.148 | 0.20 / 0.21 | 0.21 / 0.38 | worst |
| **k = 8, c_g = 16·g** (one factor changed: regret-seed growth) | **0.458 → 0.052 / 0.472 → 0.030** | **0.052 / 0.031** | **0.052 / 0.032** | **sustained, monotone to a plateau** |
| k = 1, c_g = 16·g (diag) | 0.458 → 0.136 / 0.472 → 0.140 | 0.14 / 0.14 | 0.14 / 0.14 | step too small: freezes |

**Findings**
1. **The closed loop learns from random init with no external teacher.**
   * The zero-ply NNUE goes 0.46 → 0.03–0.05 in 3,200 games.
   * The search policy improves alongside it.
   * About 55% of the frontier nodes in search are neural evaluations, and about 70% of the root records depend on a
     reachable neural frontier.

   It does **not** cross 0.01, and the improvement plateaus after about 40 generations.
2. **Exact fitting removes all hidden averaging.** Adam at lr 1e-2 fits the targets to a policy KL of about 1e-4. The
   network therefore *is* the last search strategy, and the per-generation strategic step is set by the search alone:
   about k/c with a constant seed.
   * With a constant seed the dynamics behave like a constant step size and oscillate: more iterations are worse.
   * A seed that grows with the generation (c_g = c·g, a documented §10 warm-start schedule) makes PDCFR+, not the
     fitter, shrink the step. That is what stabilizes the loop.

   This is the "avoid the Adam debacle" principle at work. No convergence guarantee is claimed.
3. **The plateau is consistent with biased improvement directions.** At d = 1 the target is close to a greedy
   response to V. The zero-ply V error stays at 0.04–0.4 (max-abs over the reachable contexts), and with a shrinking
   step the policy freezes at a biased point. The ablations below test this; E4 (d = 2) is the main test.

## E4: RL-N, (2,2) on KP3 and LP3, root-only vs root+internal; LP3 (1,1) reference

Recipe: the E3 stable setting (k = 8, c_g = 16·g, clock0 = 1, target `last`, Adam lr 1e-2, 50 steps per generation,
32 games per generation, 100 generations). The two arms differ only in `--train-records`. They have the same
per-generation search budget: the same games, iterations and search depth. Optimizer steps are identical (5,000);
root+internal fits more rows per step. Full table: `e4/summary.md`.

| run (RL-N) | zp gen0 | zp final | max zp, last 3 evals | search cur | wall s |
|---|---|---|---|---|---|
| KP3 d2 root s0 / s42 | 0.458 / 0.472 | 0.054 / 0.043 | 0.056 / 0.046 | 0.054 / 0.043 | 71 / 67 |
| KP3 d2 root+int s0 / s42 | 0.458 / 0.472 | 0.058 / 0.052 | 0.058 / 0.059 | 0.059 / 0.054 | 77 / 73 |
| LP3 d1 root s0 / s42 | 1.202 / 1.201 | 0.542 / 0.551 | 0.594 / 0.551 | 0.542 / 0.599 | 185 / 197 |
| LP3 d2 root s0 / s42 | 1.202 / 1.201 | 0.656 / 0.645 | 0.727 / 0.675 | 0.659 / 0.601 | 260 / 264 |
| **LP3 d2 root+int s0 / s42** | 1.202 / 1.201 | **0.424 / 0.402** | **0.493 / 0.432** | **0.497 / 0.534** | 296 / 287 |

**§14 bootstrapping evidence (per-generation means over 100 generations).** Here a "frontier node" is a frontier
history evaluated by the NNUE, and a "terminal node" is a terminal history evaluated exactly.

| run | searches | full-depth searches | frontier nodes | terminal nodes | frac frontier neural | root recs | internal recs | neural-dependent recs | outcome targets | frac value targets = terminal return | NNUE search rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 d2 root s0 | 75.1 | 43.1 | 192 | 1223 | 0.14 | 75.1 | 85.6 | 64.0 | 75.1 | 0.32 | 705 |
| KP3 d2 root+int s0 | 75.3 | 43.4 | 192 | 1220 | 0.14 | 75.3 | 84.6 | 64.0 | 75.3 | 0.32 | 704 |
| LP3 d1 s0 | 140.1 | 6.0 | 2693 | 699 | 0.80 | 140.1 | 0 | 133.9 | 140.1 | 0.50 | 5639 |
| LP3 d2 root s0 | 155.3 | 28.1 | 6449 | 2772 | 0.70 | 155.3 | 355.8 | 461.8 | 155.3 | 0.23 | 14032 |
| LP3 d2 root+int s0 | 150.6 | 18.9 | 6173 | 2769 | 0.69 | 150.6 | 345.5 | 458.5 | 150.6 | 0.23 | 13443 |

**Findings**
1. **KP3 at d = 2 is mostly model-based.**
   * 57% of KP3's d = 2 searches reach the end of the game.
   * Only the root public state (depth 0) still has a neural frontier, at depth 2.
   * 14% of the frontier/terminal leaves are neural, and 64 of about 160 records per generation depend on the NNUE.

   d = 2 gives no gain over d = 1 (0.03–0.05), and internal records give no gain either (0.052–0.058 vs
   0.043–0.054). KP3 is too short to separate these factors.
2. **LP3 is genuine bootstrapping, and internal harvesting helps.**
   * The search horizon is strictly shorter than the game for 82–88% of the searches.
   * 70% of the leaves are neural, and 97% of the records depend on the NNUE.
   * Learning is sustained from random init: 1.20 → 0.40–0.66 in 3,200 games.
   * At identical search budgets, root+internal reaches 0.40–0.42, against 0.65–0.66 for root-only and 0.54–0.55 for
     d = 1.
   * Root-only d = 2 is *worse* than d = 1: the deeper search, trained on root records only, does not pay for itself.
   * The internal records (about 2.3 per root record), harvested from the same searches, make d = 2 worth it.
3. **Sample efficiency is not compute efficiency.** At equal games, d2+internal costs 1.5× the wall time of d1 (290 s
   vs 190 s). It is still ahead at equal wall time (d1 reaches 0.55 at 190 s; d2+internal reaches about 0.5 at its
   60th generation, about 175 s; see `e4/*/log.jsonl`).
4. **No LP3 run approaches 0.1 within 3,200 games.** This is a pilot budget. E5 extends it.

## Ablations (KP3, RL-N, (1,1), E3 stable recipe, 3,200 games, seed 0)

| ablation | zp | search cur (gen 0 → 100) | reading |
|---|---|---|---|
| A: terminal-return learning without search ((0,0)) | — | — | **not run here.** The existing strict (0,0) Monte Carlo results (#151–155) use another loop, budget and loss, so they are not comparable at matched budgets. A (0,0) mode is not implemented: a depth-0 search has no interior and produces no records. |
| B: search, root-only training | see E4 | | LP3 d = 2: 0.65–0.66 |
| C: search, root+internal training | see E4 | | LP3 d = 2: 0.40–0.42 (better than B at identical search budget) |
| D: frozen **random** network, search, no learning | 0.458 (fixed) | 0.328 → 0.438 | the search alone does not learn: E3's gain is NNUE learning |
| E: frozen **trained** network (E3 k8 lin s0), search, no learning | 0.052 (fixed) | **0.350** (c = 16) → 0.052 (c = 1600) | **at d = 1 a sizeable search step makes the trained policy worse** (0.052 → 0.35): the greedy-ish one-ply improvement trusts V where V is wrong |

**E is the most important diagnostic here.** At d = 1 in alternating games the search improves only against V. With
the current value accuracy (max error 0.04–0.4), a large step is harmful, and only a vanishing step is safe. This
points to (i) value accuracy and (ii) deeper horizons that contain the opponent's response as the levers, not more
solver iterations.

## E5 (first pass): KP13, LP13 and long LP3 with the E4 recipe (RL-N, d = 2, root+internal)

| run | zp gen0 → final | max zp, last 3 evals | search cur | games | wall s |
|---|---|---|---|---|---|
| KP13 s0 / s42 | 0.417 → 0.035 / 0.417 → 0.034 | 0.037 / 0.035 | 0.035 / 0.034 | 3200 | 358 |
| LP13 s0 / s42 (16 games/gen, 60 gens) | 1.218 → 0.290 / 1.223 → 0.293 | 0.38 / 0.42 | 0.29 / 0.30 | 960 | 1275 |
| LP3, 400 gens, s0 / s42 | 1.202 → 0.552 / 1.201 → **1.004** | 0.55 / 1.00 | 0.64 / 1.03 | 12800 | 1200 |

* KP13 learns from random init to 0.034–0.035, but it is mostly model-based (13% neural leaves, like KP3).
* LP13 is the most genuinely bootstrapped run: 91–93% neural leaves and 97% neural-dependent records.
* **Long LP3 is not sustained.** Seed 0 wanders between 0.42 and 0.64 after generation 100. Seed 42 reaches 0.40 at
  generation 100, then degrades to 1.0.
* The growing seed does not prevent this. The likely causes are off-trajectory drift of the shared network, with one
  generation of replay and a near-greedy degenerate d = 2 search. This motivates the reviewed sequence below.

Not run: LD4, LD6 and Mia. `PublicGame` is built on `Benchmark`, which does not cover them; they need the LD6/Mia
benchmark adapters or a native port.

# Reviewed sequence on LP3 (RL-N, seeds 0 and 42; baseline: d = 2, root+internal, E4: zp 0.40–0.42 at 3,200 games)

## Step A: strategically complete horizon (`--depth-play round`)

**Interface.** `PublicGame.is_frontier(root, obs, depth)` is game-provided. With `'round'`, the public subgame ends at
the next public chance event, which is the betting-round boundary in Leduc (ReBeL style). Both seats decide inside
it.
* LP3 has 6 round-1 public states, which are depth-limited with post-board neural frontiers.
* It has 90 round-2 public states, which are full-depth (model-based).

**Budget.** 3,200 games and 100 generations, the same as the baseline. All arms use target `last`.

Tables: `s_a/summary.md`, `s_a/calib.md`.

| arm (root+internal unless noted) | zp final s0 / s42 | max zp, last 3 s0 / s42 | search cur | wall s | V-vs-search Huber | V-vs-return Huber |
|---|---|---|---|---|---|---|
| round, growing seed c = 16·g, k = 8 (only the horizon changed) | 0.599 / 0.572 | 0.60 / 0.60 | 0.62 / 0.61 | 321 / 295 | 0.003–0.005 | 0.028–0.036 |
| round, constant seed c = 16, k = 8 | 0.623 / 0.990 | 1.12 / 1.08 | 1.01 / 1.14 | 311 / 323 | 0.03 | 0.035–0.057 |
| round, cold, k = 1 | 1.318 / 1.246 | 1.52 / 1.25 | 1.00 / 1.59 | 122 / 120 | 0.04–0.05 | 0.07–0.08 |
| round, cold, k = 8 | 1.036 / 1.364 | 1.45 / 1.36 | 1.34 / 1.41 | 275 / 259 | 0.05 | 0.047 |
| round, cold, k = 32 | 1.101 / 1.120 | 1.11 / 1.12 | 1.60 / 1.19 | 734 / 737 | 0.04–0.05 | 0.045–0.066 |
| round, cold, k = 8, **root-only** | 1.023 / 1.245 | 1.28 / 1.25 | 1.41 / 1.35 | 220 / 199 | 0.04–0.05 | 0.025–0.047 |

**Result: negative.**
* With cold or constant-seed warm starts, the round horizon **does not learn**: the zero-ply policy stays at or
  above its random-init level (1.2). k does not rescue it (k = 1, 8 and 32 are all ≥ 1.0).
* The growing seed still learns, to 0.57–0.60, but is worse than the d = 2 baseline.
* There is no sibling gain to measure where nothing learns.
* Both players now decide inside the horizon, so regret dynamics are genuinely two-player. That is necessary, not
  sufficient.

**Likely mechanism.** These runs play and train on PDCFR+'s **last** iterate after k iterations of a fresh search. E0
showed the LP3 last iterate lagging the average by 1–2 orders of magnitude. Each search's target is therefore a noisy
point on a cycling trajectory, and the leaves are belief-conditioned, which makes the continuation game itself
strategy-dependent. The value head is well calibrated to its search targets (Huber 0.003–0.05), so the failure is
not a value-fitting failure. Step B changes exactly this, the played and trained profile.

## Step B: random-iteration play (ReBeL Algorithm 1 adapted to PDCFR+), round horizon, cold, k = 8

* T is drawn with Pr(T = t) ∝ t^5, PDCFR+'s actual averaging weight (the t^5 fade).
* π^T's complete profile is played: the seat-0 rows before its update at t and the seat-1 rows before its update at
  t, exactly the rows accumulated into the average. Beliefs propagate with that same profile.
* The policy target is the PDCFR+ average.
* The V target is either `iteravg` (each π^t's values under its own frontier evaluation, averaged with the same w_t;
  ReBeL's contract) or `backup` (the value of the final average profile: the average-policy baseline).
* ReBeL's convergence argument is **not** claimed to transfer: PDCFR+'s discounting and averaging differ from linear
  CFR.

Tables: `s_b/summary.md`, `s_b/calib.md`.

| arm | zp final s0 / s42 | max zp, last 3 | search (avg profile) | wall s | V-vs-search / V-vs-return Huber |
|---|---|---|---|---|---|
| sampled T, iteravg V, root+int | 0.745 / **0.558** | 0.98 / 0.59 | 0.87 / 0.81 | 384 / 393 | 0.03–0.04 / 0.04–0.06 |
| sampled T, backup V of the average profile, root+int | 0.705 / 0.941 | 0.94 / 1.02 | 0.93 / 0.69 | 269 / 250 | 0.04–0.05 / 0.045 |
| sampled T, iteravg V, **root-only** | 1.214 / 1.217 | 1.26 / 1.24 | 1.12 / 1.07 | 326 / 321 | 0.04 / 0.03–0.04 |

**Findings**
* Random-iteration play makes the cold, constant-free round-horizon search learn: 1.20 → 0.56–0.75. Step A's cold
  arms did not learn at all.
* It remains noisy, is not sustained on seed 0, and is worse than the d = 2 baseline (0.40–0.42).
* iteravg and backup V are indistinguishable at this budget: the seed-to-seed spread exceeds the arm difference.
* **The sibling gain survives the new semantics, and strongly:** root-only does not learn at all (1.21).
* About 55% of the leaves are neural. About 60–75 of roughly 140 searches per generation are full-depth (round 2).
* Iteration-averaged values cost about 1.4× the wall time (k extra backups per search).
* Steps C–E below build on the iteravg root+internal arm.

## Step C: lagging V copy for frontier evaluation (N = 5), on the step-B iteravg recipe

The V copy is refreshed every 5 generations; the policy prior comes from the current network. Tables: `s_c/`.

| arm | zp final s0 / s42 | max zp, last 3 | search | wall s | V-vs-search / V-vs-return Huber |
|---|---|---|---|---|---|
| lag 5, root+int | 1.133 / 1.300 | 1.13 / 1.54 | 0.91 / 0.62 | 492 / 472 | 0.04–0.055 / 0.04–0.075 |
| lag 5, root-only | 1.412 / 1.115 | 1.41 / 1.28 | 1.02 / 1.11 | 443 / 437 | 0.05 / 0.06–0.07 |

**Result: negative.** The zero-ply policy does not improve over its random init in either seed. Step B without the
lag reached 0.56–0.75. Stale frontier values, combined with a policy and beliefs that keep changing, make the targets
inconsistent rather than more stable. Step C is rejected, and step D builds on step B.

## Step D: multi-generation replay (`--buffer 8`), on the step-B iteravg recipe

Tables: `s_d/`.

| arm | zp final s0 / s42 | max zp, last 3 | search | wall s | V-vs-search / V-vs-return Huber |
|---|---|---|---|---|---|
| buffer 8, root+int | 0.554 / **0.354** | 0.79 / 0.58 | 0.68 / 1.08 | 851 / 875 | **0.014–0.017** / 0.036–0.041 |
| buffer 8, root-only | 1.005 / 0.707 | 1.12 / 0.82 | 0.80 / 0.58 | 473 / 477 | 0.03 / 0.04–0.06 |

**Findings**
* Replay improves value calibration by about 2.5× (0.013–0.017 against 0.03–0.04 in step B).
* Seed 42's final zero-ply (0.354) is the lowest LP3 value in this sequence.
* Learning is **still not sustained**: the max over the last 3 evaluations is 0.58–0.79. The search policy stays at
  0.68–1.08, worse than the zero-ply policy.
* Root-only now learns somewhat (0.71–1.0), but root+internal stays ahead.
* Compute: 2.2× the wall time of step B at the same games, because the 50 steps per generation now cover about 8×
  the rows.

Kept as a partial positive, and step E builds on it.

## Step E: more games per generation (128 instead of 32), on the step-D recipe

The run uses 50 generations, so 6,400 games: 2× the games and 4× the data per fit. Tables: `s_e/`.

| arm | zp @3,200 games | zp final @6,400 games | max zp, last 3 | search | wall s | V-vs-search / V-vs-return Huber |
|---|---|---|---|---|---|---|
| 128 games, root+int | 0.309 / 0.371 | **0.288 / 0.302** | **0.31 / 0.39** | 0.47 / 0.65 | 1795 / 1809 | 0.008–0.013 / 0.04–0.05 |
| 128 games, root-only | — | 0.530 / 0.566 | 0.73 / 0.62 | 0.73 / 0.57 | 912 / 961 | 0.024–0.026 / 0.047–0.061 |

**Against compute**
* At equal games (3,200) the variance reduction already helps: 0.31–0.37, against 0.35–0.55 for step D and 0.40–0.42
  for the d = 2 baseline.
* It costs 845 s, against 290 s for the baseline and 850 s for step D. At equal wall time it is no better than the
  d = 2 baseline.
* With 6,400 games it is the best and most stable LP3 result of this report: 0.29–0.30, with a last-3 max of
  0.31–0.39.
* It is still far from 0.1. The search policy (0.47–0.65) remains worse than the zero-ply policy.
* The sibling gain survives every arm: root-only reaches 0.53–0.57.

## Sequence summary (LP3, RL-N, no teacher; seeds 0 and 42)

| step | change | zp final | sustained? | verdict |
|---|---|---|---|---|
| baseline | d = 2, last iterate, growing seed | 0.40–0.42 @3.2k games (degrades to 0.55–1.0 by 12.8k) | no | — |
| A | round horizon (last iterate; cold / constant / growing seed) | ≥ 1.0 cold or constant; 0.57–0.60 growing | no | negative |
| B | + random-iteration play, average policy, iteravg V (cold, constant-free) | 0.56–0.75 | no | learns without the seed patch; kept |
| C | + lagging V (N = 5) | 1.13–1.30 | no | negative, rejected |
| D | B + 8-generation replay | 0.35–0.55 | no | V calibration 2.5× better; kept |
| E | D + 128 games/generation | 0.29–0.30 @6.4k (0.31–0.37 @3.2k) | best so far, not certified | variance helps; pays in compute |

In every step root+internal beats root-only. None of these results is evidence of convergence, and LP3 never crosses
0.1.
