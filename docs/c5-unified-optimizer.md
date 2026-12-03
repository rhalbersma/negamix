<!-- SPDX-License-Identifier: BSL-1.0 -->
# Unified strategic optimizer: realized guard, B/BH predictions, proposals, carried state

This note is on #95 (Track 1). It joins `c5-realized-guard.md` with #88 Phase C's predictive
safeguards. #88 is unchanged. The optimizer comparison is coordinated with #112 (matched-cost
harness); this note supplies the specification and exact fixtures, not the harness.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_unified.py` (about 45 s). Output is in
`c5_unified_out.txt`.

**Definitions.** From #88 `research/pdcfr_audit/phaseC/`, with b = d_t R_t:
* **raw** prediction: [b + g]_+.
* **H** (half prediction): [b + ½ d_t g]_+ at both seats.
* **mono** (M): [b + λ* g]_+, with the smallest λ* ≥ 1 such that ⟨g, Z⟩ ≥ 0.
* **B:** a seat-0 budget Σ w J ≥ 0, trying raw, then half, then mono; seat 1 raw.
* **BH (this note's definition; #88 has no variant of that name):** H at both seats, plus B's
  seat-0 budget trying half, then mono.
* **R:** the realized guard (`c5-realized-guard.md`), with raw predictions.
* **B+R:** B's candidate selection, then R's realized check on the selected candidate.

## 1a. Joint convergence ledger

**Setting (all variants at once).**
* Each seat runs #88's accumulator recurrence R_t = [d_{t−1}R_{t−1} + g_t]_+ per row.
* Each round's played prediction Ẑ_t comes from an **admissible rule**: raw, half or mono, chosen
  by any rule (B, BH or none). Played insertions occur at rounds S, and zero-mass fallbacks are
  allowed.
* The schedule s(t) ∈ {t, t+1} is set per round: simultaneous, alternating, or guard-selected.
* Accumulation follows the realized-guard convention: seat 1's iterate, and the seat-0 iterate it
  faced, both with weight w_t.
* The run starts at t_0 from an arbitrary **admissible** carried state: finite R ≥ 0, finite Z ≥ 0,
  and a carried clock.
* In the subgame trunk, each round's solve has ranged gap γ_t (0 if exact), and typed
  best-response CFVs are passed up.

**Theorem 1.1 (joint decomposition) — T.**

  W_T · NC(σ̄_T) ≤ R̃_0 + R̃_1 − Σ_{t∈Alt} w_t r_t + Σ_t w_t γ_t,

with r_t the realized improvement: J_t in bilinear games, and Φ_t(x_0^{t+1}) − v(A_t) in the trunk.
Each seat's weighted external regret satisfies R̃_i ≤ w_T · max_z Σ_I z(I) ρ_T(I), where

  ρ_T(I) ≤ ‖R_{t_0}(I)‖ + G_I·√(3(T − t_0)) + G_I·Σ_{s∈S} sin φ_s(I) + √(2G_I·V̄_{t_0}(I))

and the terms are:
* G_I: the counterfactual gain bound of row I;
* φ_s: the insertion angle (alternation Theorem 1.1);
* V̄_{t_0} = max(0, ‖Ẑ_{t_0} − b_{t_0}‖ − G_I): the one-time excess of the carried prediction.

*Proof.*
1. The decomposition is `c5-realized-guard.md` Theorems 1.1 and 1.2. They use only the pairing
   rule and the typed best-response upper bound, not the prediction rule.
2. The accumulator bound is #88 §1's projection inequality,
   ‖R_t‖² ≤ ‖b_t‖² + 2⟨b_t − Ẑ_t, g_t⟩ + ‖g_t‖². It needs only ⟨Ẑ_t, g_t⟩ = 0 (centering at the
   played iterate) and a bound on ‖Ẑ_t − b_t‖.
   * **raw:** ≤ G.
   * **half:** ≤ ½ d_t G.
   * **mono:** ≤ G (Phase C, C1 comparator proof).
   * **insertion:** the angle term.
   * **zero mass with Ẑ_t = 0:** ⟨Ẑ, g⟩ = 0 trivially. In the recurrence, Ẑ_{t+1} = 0 means
     d_t R_t + g_t ≤ 0, hence ‖b_{t+1}‖ = d_t‖R_t‖ ≤ ‖g_t‖ ≤ G.
   * **carried:** the one-time excess.
3. Induct as in alternation Theorem 1.1, and use #88's signed ledger Σ w g ≤ w_T R_T. That needs
   w_{t+1} d_t ≥ w_t, which holds for α ≥ 1 and γ ≥ 1. ∎

**Corollary 1.2 (which variants are certified) — T.**

| variant | alternation term | certified? |
|---|---|---|
| simultaneous | Alt = ∅ | **yes**, NC ≤ (R̃_0 + R̃_1 + Σ wγ)/W |
| alternating (raw or H) | Σ w r unconstrained | only given #88's open Γ condition (bilinear) or Γ plus a curvature budget (trunk) |
| B or BH, **bilinear** | r = J, and B keeps Σ w J ≥ 0 (mono gives j ≥ 0 per row) | **yes** |
| B or BH, **subgame trunk** | B constrains the linearized J0, not r | **no**: r < 0 while J0 > 0 (realized Proposition 3.1) |
| **R** (any prediction rule) | Σ_Alt w r ≥ 0 by construction | **yes, in both settings** |
| B+R | as R | yes; B is redundant (bilinear) or inactive or harmful (trunk) |

**What "unconditional" means for R — precise.** "Unconditional" means without:
* Γ = o(W) (#88's open condition), or #88 Lemma 2;
* curvature bounds;
* continuity of LP equilibrium selection;
* any restriction on the game.

It is **not** unconditional in four respects:
1. it needs exact realized values r_t, i.e. exact seat-1 best-response values; in subgames this
   means typed best-response CFVs, with solve gaps counted in Σ w γ;
2. it needs the pairing and accumulation convention to be followed exactly;
3. it needs bounded per-row gains G;
4. the rate O(T^{−1/2}) degrades by the insertion and carried terms above.

Played insertions with non-vanishing angles at a positive fraction of rounds make R̃ grow linearly.
Then **no** schedule guard restores convergence; the proposal ledger must bound the insertions.

**The zero-mass gap — resolved for R (T).**
* The gap of `c5-theorem-ledger.md` §3.2 affects only Γ-based certificates: #88 §3a's ω = 0
  convention.
* Under Theorem 1.1, zero-mass rounds are harmless (step 2 of the proof), and Γ is not used.
* For B and BH, which certify through #88 §2's identity and Σ w J ≥ 0, there is also no gap: the
  budget counts J_t of every round, zero mass included, with J_t = ⟨p_fallback, g_t⟩.

### Are B and R complementary, redundant or interfering?

**Proposition 1.3 — T.**
1. **Same channel.** B, BH and R all control the alternation term, which is the only place
   alternation enters Theorem 1.1. The prediction channel (the accumulator bound) is untouched by
   B, BH and R: every admissible prediction keeps ‖Ẑ − b‖ ≤ G. Only insertions and carried state
   affect it.
2. **Bilinear: redundant.** r_t = J_t, so B's ledger *is* R's ledger. B enforces it by changing
   predictions, R by changing the schedule. With B active, R never triggers.
3. **Subgame trunk: B is the wrong quantity.** B budgets J0 = r + κ + slack ≥ r. It can accept
   rounds with r < 0 (E: 89 in 500 rounds), so it never certifies.
4. **Interference: none in the certificate**, which depends only on R's ledger. In cost and speed,
   B (i) spends one extra forward pass per candidate tried, and (ii) replaces raw predictions by
   half or mono when its budget would fail, which can slow convergence. In the combination, B must
   count only *accepted alternating* rounds; counting rounds that R turned simultaneous is sound
   but over-conservative.

## 1b. Transactional semantics: what a rejected alternation may touch

Round t under R, with the realized check after seat 0's update and before seat 1's update:

| Object | When written | On guard rejection (simultaneous fallback) |
|---|---|---|
| seat-0 accumulator R_t, prediction Z_{t+1}, clock | at seat 0's update (step 1): **independent** of the decision | kept. The update used the values seat 0 actually received |
| seat-0 current policy x_{t+1} | step 1 | kept (it is seat 0's next iterate in either case) |
| seat-0 average | **deferred** until after the decision | accumulate x_t (the faced iterate), weight w_t |
| continuation A_t (y^{A_t}, z^{A_t}) | once per round | reused in both branches |
| seat-1 values at x_{t+1} (candidate) | computed for the check | **discarded**: never applied to R_1 or the average |
| seat-1 values at x_t | only on fallback | computed (bilinear EFG: one evaluate with the reach cached from seat 0's half-round; trunk: one best-response pass, or 0 if the solver returns typed equilibrium values) |
| seat-1 accumulator, prediction, policy, average | after the decision | updated once, with the faced values |
| own-reach distributions | forward pass of x_t (cached), and of x_{t+1} (for J or r) | x_{t+1}'s forward is wasted on fallback |
| R's budget B_t | after the decision | unchanged |
| B's budget (if B+R) | after the decision | add only if alternated |
| played-insertion buffer | before step 1 of round t+1 | unaffected (the guard decides what seat 1 faces, not seat 0's iterate) |

**Contamination risks (R).**
1. Applying the candidate seat-1 values.
2. Accumulating x_{t+1} for round t while seat 1 faced x_t.
3. Counting the rejected round in any budget.
4. Advancing seat 1's clock twice.

All four invalidate Theorem 1.1, not just its tightness.

**Algebraically free versus computationally free — T.**
* **Bilinear.** The decision needs J_t = Σ_I r_{t+1}(I)·⟨x_{t+1}(I), g_t(I)⟩. That uses the
  candidate's own reach r_{t+1}, which is the forward pass seat 1's half-round needs anyway. The
  decision is therefore both algebraically and computationally free when accepted.
  * Each fallback costs one wasted forward pass (the candidate's) and no extra evaluate, because
    x_t's reach is cached.
* **Subgame trunk.** The decision needs Φ_t(x_0^{t+1}): seat 1's best-response pass at the
  candidate range, which alternation computes anyway. Free when accepted.
  * Each fallback needs seat 1's values at x_0^t. These are **algebraically free** (determined by
    the solve A_t, as seat 1's typed equilibrium values), but **computationally free only if the
    solver exposes them**, e.g. LP duals or the final typed best response of a CFR-based
    subsolver. Otherwise one extra best-response pass.

## 1c. Experiments at matched work

**Work units.**
* Bilinear: #88 Phase C's accounting. A half-round costs 3 units (forward, evaluate, realization).
  B and BH add 1 per candidate tried; R adds 1 per fallback.
* Trunk: 1 unit per exact boundary solve (4 per round) and 1 per best-response pass.

**Bilinear (NC of the accumulated average at equal work).**

| game | work | sim | alt | H | B | BH | **R** | B+R |
|---|---|---|---|---|---|---|---|---|
| rand 6×6 | 6000 | 4.0e‑11 | 1.1e‑11 | 2.3e‑8 | 2.9e‑11 | 4.3e‑8 | **1.1e‑11** | 2.9e‑11 |
| rand 30×30 | 6000 | 4.1e‑5 | 1.7e‑5 | **6.1e‑6** | 3.1e‑5 | 1.2e‑5 | 1.7e‑5 | 3.1e‑5 |
| biased RPS | 6000 | 6.7e‑3 | 9.2e‑14 | 1.7e‑13 | 2.3e‑13 | 4.3e‑13 | **9.2e‑14** | 2.3e‑13 |
| pennies | 6000 | 9.6e‑3 | 1.2e‑13 | 1.6e‑11 | 3.1e‑13 | 3.9e‑11 | **1.2e‑13** | 3.1e‑13 |
| perturbed RPS | 6000 | 4.0e‑3 | 6.8e‑14 | **6.1e‑15** | 1.7e‑13 | 1.5e‑14 | 6.8e‑14 | 1.7e‑13 |

* R had zero fallbacks and B zero prediction rejections in these games. R therefore equals
  alternation, with a certificate.
* B is slower at matched work only because of its extra candidate pass.
* H (half prediction) helps in 2 of 5 games. That is a game-dependent speed choice, not a safety
  one.
* Plain RPS starts at the equilibrium (NC = 0 throughout) and is omitted.

**Bilinear with Played proposals** (every 17 rounds, 30% random vertex, work 6000).
* R fell back 0–3 times, all in the first half of the run.
* The NC floor (2.4e‑3 on 6×6, 9.8e‑3 on 30×30) is set by the non-vanishing insertions, as
  Theorem 1.1 predicts. The guard cannot remove it.

**Bilinear with carried state** (t_0 = 50, random R, Z, policy). Convergence at the usual rate.
No zero-mass rounds occurred, and R fell back at most once.

**Subgame trunk G2, matched work.**

| work | sim | alt | B | **R** | B+R | R fallbacks (first/second half) | rounds with J0 > 0 but r < 0 |
|---|---|---|---|---|---|---|---|
| 1200 | 1.39e‑2 | 2.29e‑2 | 2.29e‑2 | 1.44e‑2 | 1.44e‑2 | 19 (12/7) | 37 (alt) / 29 (R) |
| 3000 | 9.07e‑3 | 1.74e‑2 | 1.74e‑2 | **8.71e‑3** | 8.71e‑3 | 41 (22/19) | 89 (alt) / 56 (R) |

* **B never triggers in the trunk.** Its J0 budget stays positive, so B equals unguarded
  alternation.
* **R beats simultaneous at matched work for the larger budget** (8.7e‑3 vs 9.1e‑3), and both beat
  unguarded alternation by 2×.
* **Fallback frequency** decreases slightly in G2 (22 then 19 per half; the halves hold roughly
  equal numbers of rounds). It does not vanish at this horizon. No structural property emerged, so
  vanishing is not pursued (J).

## Recommended default (R)

**R-PDCFR+.**
* Alternating PDCFR+ with raw predictions.
* The realized guard with a simultaneous fallback.
* Seat-1-faced accumulation with unshifted weights.
* Played proposals admitted through the proposal ledger (bounded angles), and solve gaps measured.
* Half prediction is an optional, game-dependent speed setting. B and BH are not used.

**Theorem (default) — T.** Theorem 1.1 with B_T ≥ 0:

  NC(σ̄_T) ≤ (R̃_0 + R̃_1 + Σ_t w_t γ_t)/W_T = O(T^{−1/2}) + (insertion and carried terms)/W.

This is finite-time and holds at every T. It is computable online from optimizer data.

**Implementation contract.**
1. Seat 0 updates unconditionally.
2. Compute r_t from the candidate.
3. Decide.
4. Seat 1 is evaluated once on the faced profile.
5. Write the averages after the decision.
6. The budget counts accepted alternations only.
7. Clocks advance once per seat per round.

**Failure modes.**
* Inexact solves without measured γ: the certificate is invalid.
* A high fallback rate: performance degrades toward simultaneous plus one pass per fallback. It is
  never worse than that.
* Mixed accumulation conventions: the certificate is invalid.
* Non-vanishing insertion angles: no convergence, whatever the schedule.
* Selected-equilibrium values instead of typed best-response CFVs: the "≤" in the trunk fails.

## Fixtures for `claude/native-adversarial` (specifications)

* **F17 (joint decomposition).** Every variant, on all six matrix games. Assert, at every round:
  * Theorem 1.1's identity (bilinear) to 1e‑12·W;
  * ‖Ẑ − b‖ ≤ G for raw, half and mono.
* **F18 (B in the trunk).** G2. Assert that B's prediction rejections are 0 while the rounds with
  r < 0 number > 50 at work 3000, and that NC(B) = NC(alt).
* **F19 (transactional fallback).** Instrument a fallback round. Assert that the seat-1
  accumulator, average and clock are each written exactly once, with the x_t-faced values. Assert
  that the candidate's seat-1 values are never read after the decision.

## Status

| Result | Label |
|---|---|
| Theorem 1.1 (joint decomposition, all variants) | T |
| Corollary 1.2 (certification table) | T |
| Zero-mass gap irrelevant under R and B | T |
| Proposition 1.3 (B and R: same channel; redundant (bilinear) or B inactive (trunk); no certificate interference) | T, E |
| Transactional table; algebraic versus computational freeness | T |
| Matched-work comparisons | E |
| Fallback frequency → 0 | J (not pursued) |
