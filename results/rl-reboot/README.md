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
