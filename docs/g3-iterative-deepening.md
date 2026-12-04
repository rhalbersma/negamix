# G3 — Iterative deepening with valid reuse under exact #88: certified bound against total work

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Fixture G3 of the selective-search roadmap (#124), stacked on G1 (#126) and G2 (#127). Exact leaves,
exact certification.

**Not in scope.** Neural caps (C6), training, G5–G10, new optimizers; #88 and calibration unchanged.

**Executable:** `research/c_series/g3/g3_iterative_deepening.py`; output `g3_out.txt` (37 s). Every round asserts
NC ≤ certified bound (Theorem G1, or G2 after the deepening).

**Labels:** T theorem; C conditional; E exact fixture; R recommendation.

## 1. Setup

**Runs.**
* Depth-limited alternating #88 on the trunk (G1 machinery), with exact typed best-response leaves.
* CFR-D-style continuation, re-solved every round by K = 8 warm-started #88 iterations on the continuation rows.

**Deepening at round τ.**
* KP13: τ = 60 of 300; unbalanced cut → balanced. Trunk terminals 156 → 468; continuation terminals 624 → 312.
* LP3: τ = 50 of 200; preflop → preflop + board rank 0. Trunk terminals 120 → 1,920; continuation terminals
  5,400 → 3,600.
* The continuation solver is re-initialized at the deepening in every arm, for equal treatment.

**Arms.**

| Arm | At τ | Certificate after τ |
|---|---|---|
| **cold** | discard Q, Z, ledger and averages; clock restarts | new segment only |
| **reset+Q** | clock restarts; trunk Q, Z transported (Thm A: d₀ = 0 erases Q at the first update) | new segment only |
| **continue** | nothing restarted | whole history, G2(a) |
| **reset+avg** | clock restarts; Q erased; complete average transported with fictitious weight W_τ and its historical ledger | G2(b), λ = 1 |
| A only / B only (references) | never deepen; or start at the deeper cut in round 1 | G1 |

**Work model** (node visits, charged per round):
* trunk: 2 × (trunk terminals + boundary leaf reads);
* leaf oracle (exact best-response leaves): 2 × continuation terminals;
* continuation re-solve: K × 2 × continuation terminals;
* accumulation: all own sequences (per-round continuation, so full complete-profile accumulation, §6 of the G1
  note);
* certification: trunk sequences (ledger; Γ is free);
* transport: one-off copies at τ.

The exact NC is measured but not charged. The **accepted** bound is the best certified deployment so far (anytime
semantics, X5).

## 2. Results (E)

Work to reach an accepted bound, in thousands of node visits ("–" = not reached):

| Game | Arm | Final bound (NC) | ≤ 1e‑3 | ≤ 1e‑5 | ≤ 1e‑7 |
|---|---|---|---|---|---|
| KP13 | cold | 1.0e‑8 (8.1e‑9) | 949 | 1,226 | 1,821 |
| KP13 | reset+Q | 2.7e‑8 (1.3e‑8) | 983 | 1,314 | 2,010 |
| KP13 | continue | **6.9e‑3** (2.4e‑3) | – | – | – |
| KP13 | reset+avg | 1.1e‑5 (3.7e‑6) | 1,470 | – | – |
| KP13 | A only | 1.6e‑2 (4.9e‑3) | – | – | – |
| KP13 | **B only** | **2.7e‑9** (2.1e‑9) | **243** | **521** | **1,116** |

| Game | Arm | Final bound (NC) | ≤ 0.25 | ≤ 0.21 | ≤ 0.20 |
|---|---|---|---|---|---|
| LP3 | cold | 0.210 (0.112) | 4,991 | 14,895 | – |
| LP3 | reset+Q | 0.204 (0.114) | 4,992 | 14,547 | – |
| LP3 | continue | 0.203 (0.115) | 4,991 | 13,988 | 15,034 |
| LP3 | reset+avg | 0.210 (0.112) | 4,992 | 14,896 | – |
| LP3 | A only | 0.209 (0.129) | 3,445 | 19,685 | – |
| LP3 | **B only** | **0.183** (0.098) | 5,091 | **9,974** | **10,671** |

**Work shares:**

| Component | Share |
|---|---|
| continuation re-solve | 74–88% |
| leaf oracle | 9–11% |
| trunk | 1–14% |
| accumulation | 1–2% |
| certification | ≤ 1% |
| transport | ≈ 0% |

**Raw bound immediately after deepening** (before the accepted-bound minimum):
* KP13: cold 0.65, reset+Q 0.72, continue 0.067, reset+avg 0.044.
* LP3: 7.9, 7.2, 0.97, 0.29.

## 3. Findings

1. **Iterative deepening did not pay at matched work in these games — E, negative result.**
   * Starting at the deeper cut (B only) beats every deepening arm: 2.4× less work to 1e‑5 on KP13, and 1.4× less to
     0.21 on LP3.
   * The prefix spent at the shallow cut is largely wasted, and the deeper trunk is cheaper per round here, because
     it shrinks the continuation that the re-solve dominates.
   * This is the expected small-game outcome. Iterative deepening pays when the right depth is unknown, or when
     anytime deployment matters. Neither is tested by a fixed two-depth schedule on games this small.
   * Per the revised G5 rule, this is an input to diagnosis, not a verdict.
2. **Continuing the clock across a frontier change is harmful on KP13 — E, consistent with Theorem A.**
   * The whole-history certificate is valid (asserted every round). But the *strategy* converges slowly: NC 2.4e‑3
     against 8e‑9 for cold.
   * The carried Q holds regrets accumulated against the shallower frontier's leaves. With d_t ≈ 1 (c(60) ≈ 0.98),
     discounting barely removes them, and they steer the policy until new gains overcome them.
   * On LP3 continue was marginally the best deepening arm (reaching 0.21 about 6% sooner than cold, and the only one
     to reach 0.20), so the effect is game-dependent.
   * **R (unchanged S10-closure default):** restart the clock at a frontier change.
3. **Clock reset with transported state is a near no-op, as predicted — E, T.** reset+Q tracks cold within 4–10% of
   work on KP13 and within 2% on LP3. Theorem A: d₀ = 0 erases the transported Q; only the first policy survives.
4. **A transported average with its ledger trades the floor for the anytime start — E, T.**
   * Immediately after deepening the bound is low (0.044 on KP13, 0.29 on LP3, against 0.65 and 7.9 for cold).
   * But the old segment keeps a floor ≈ [W_τ/(W_τ + W′)]·(old segment's bound), which decays like (τ/s)⁶: KP13 final
     1.1e‑5 against 1e‑8 for cold, consistent with that share.
   * Under accepted-bound semantics, which keep the pre-deepening certified strategy deployable anyway, this anytime
     advantage is moot. It matters only if the shallower deployment is discarded.
   * **R:** transport the average with a weight that decays, e.g. λ ≪ 1 or a cap on W₀'s share, or not at all when
     the accepted-bound fallback is kept.
5. **Accumulation, certification and transport costs are negligible here — E, with the G1 §6 audit.** Together
   they are ≤ 3% of work. **The cost is in the continuation re-solve (74–88%) and the leaf oracle (9–11%).** That is
   exactly where neural leaves (C6) and selective expansion (G5) would act, consistent with S12's architectural
   recommendation.
6. **LP3's bound at 200 rounds is limited by the per-round continuation solve** (Γ, K = 8), not by the trunk ledger.
   * Deepening reduces it only modestly: 0.18 for B only against about 0.21 for the others.
   * More inner iterations, or exact subgame solves, would shift this balance. That is an allocation question
     (roadmap P4), not part of G3.

## 4. Status

| Item | Status |
|---|---|
| G3 comparison (cold / reset+Q / continue / reset+avg / A only / B only), bound against total work, cost split | **E** (KP13, LP3); certificate asserted every round |
| Iterative-deepening matched-work gain in small games | **negative** (B only best); feeds G5 diagnosis |
| Continuing-clock harm | **E** (KP13); game-dependent (LP3) |
| Clock-reset transport no-op | **E**, T (Thm A) |
| Transported-average floor | **E**, T (G2(b) weight share) |
