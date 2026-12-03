<!-- SPDX-License-Identifier: BSL-1.0 -->
# Anytime constrained neural fitting with finite-step Adam

This note is on #95 (Track 2):

  minimize L_sup(θ)  subject to  S_pd(π_θ; σ_teacher) ≤ ε_fit,

where the inner optimizer is finite-step Adam with carried moments, not an exact solver. S_str and
exact deployed ΔNC serve as reference gates. Codex's LD6 mass-weighting and gradient-isolation
experiments are the empirical counterpart. This note does not calibrate.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_anytime.py` (about 65 s). Output is in
`c5_anytime_out.txt`.

## 0. Three properties, kept separate

| Property | Status |
|---|---|
| **(P1) Safety:** every accepted network satisfies its certificate under the teacher of its acceptance | T, by construction of the gate (§1) |
| **(P2) Progress:** the procedure keeps decreasing L_sup while feasible | C: needs a local constraint qualification and step-size control; fails without them (E §3) |
| **(P3) Optimality:** convergence to the capacity-limited optimum | only in convex classes with the constraint active (E); **no claim for nonconvex NNUE** |

## 1. The anytime controller

**Objects.**
* The **accepted network** (θ_acc, Adam state, *declared bound* D = S_pd(θ_acc; teacher)).
* A **candidate** (θ_c, Adam state).
* The teacher and its tables.
* The budget ε.

**One proposal.**
1. Copy the accepted state.
2. Take K_c Adam steps on L_sup + (strategic penalty).
3. Gate: accept iff S_pd(θ_c) ≤ ε. This costs one rival pass.
4. Otherwise, depending on the controller: interpolate θ_acc + β(θ_c − θ_acc) for
   β ∈ {½, ¼, ⅛} (one pass each), shrink K_c ← ⌈K_c/2⌉, and/or update duals. Then roll back to
   the accepted state.

**On a teacher, range or budget change.**
1. Re-certify the accepted network (one pass).
2. If it is infeasible, run *restoration*: backtracking descent on a smoothed S_pd until feasible.
3. If restoration fails, **retain** the previous network and flag the budget as infeasible. The
   declared bound becomes its actual S_pd, not ε.

**Theorem 1.1 (anytime safety) — T.** At every time the deployed network has a declared bound D
with NC(deployed) ≤ NC(teacher) + D, and D ≤ ε whenever the budget is not flagged.
* *Proof.* Every acceptance is gated. Every teacher change triggers re-certification before reuse
  (supervision Theorem 5.1 and constrained Theorem 1.1). ∎
* This holds for any optimizer and any number of steps.

**Theorem 1.2 (smoothed certificate) — T.** The smoothed value
S_β = (1/β) log Σ_τ exp(β·val_τ) − base satisfies S ≤ S_β ≤ S + (log #plans)/β. So S_β ≤ ε
implies S ≤ ε.
* Its gradient is a softmax-weighted average of per-plan subgradients. It is used for restoration
  and penalties, and **never** for the gate.

## 2. Adam and strategic weights (2b)

**Proposition 2.1 (Adam cancels the scale of dual weights) — T, E.**
* Coordinate j's update is u_j = c_1 m_j/(√(c_2 v_j) + ε). If the whole gradient of j is scaled by
  λ, u_j is unchanged while |λ g_j| ≫ ε.
* A dual variable λ multiplying the strategic penalty therefore acts only through the **mixture**
  of penalty and supervised gradient within each coordinate. Once the penalty dominates a
  coordinate, larger λ has no effect: the update saturates at η per step.
* *E.* Over 20 steps, |Δθ_0| goes 0.275 → 0.392 → 0.404 → 0.406 for λ = 0 → 1 → 10 → 100 under
  Adam. Under SGD it is 0.130 → 0.538 → 1.28 → 2.74.

**Proposition 2.2 (low-mass suppression by weights works only below the ε cutoff) — T, E.**
* *Setting.* The CReLU bias b is fed only by row L, of mass M_L = 10⁻⁷.
* *E (20 steps).* Scaling L's weight by s gives Δb = 0.317 at s = 1, where M_L|γ| > ε and Adam is
  scale-free. It gives 2.2e‑3 at s = 1e‑3 and 2.2e‑6 at s = 1e‑6 (∝ s, below the cutoff).
  * SGD is ∝ s everywhere.
  * Adam with ε = 1e‑3 is ∝ s already at s = 1 (Δb = 2.2e‑5).
* **Adam's ε is the threshold below which loss weights act multiplicatively.**

**Where the strategic constraint must live — T.**

| Level | Behaviour under adaptive optimizers | Role |
|---|---|---|
| **gradient** (loss weights, dual variables) | scale-invariant on dominated or exclusive coordinates; only relative mixtures matter | shapes direction; cannot bound magnitude |
| **preconditioned update** (post-Adam projection onto a linearized certificate) | optimizer-aware; the bound is first-order only (flips and curvature) | step control |
| **deployed policy** (gate on S_pd) | optimizer-independent and sound | **certification** |

The gate is the only sound level. The other two are efficiency devices.

**Optimizer variants (E, §3).**
* SGD, Adam(ε = 1e‑3), frozen-v Adam, split belief/strategic states, and Adam with post-update
  projection were all compared.
* On this small model the differences are modest. Primal-dual with Adam reached the tightest
  feasible fit (ΔNC 0.002 against the grid floor; see §3), versus 0.018 for SGD.
* These are **diagnostic controls**. None is proposed as a production change. Adam(ε) changes the
  effective learning rate of every low-signal coordinate, and frozen-v changes the training
  dynamics globally.

## 3. Fixture W6 and results (2c)

**Game W6.** W5 (two tied parameter groups, nested entry K1 ⊃ K2, competing constraint E, mixing
rows A and C) plus a branch L of own reach 10⁻⁶.

**Model.** Group logits, plus a **shared CReLU unit** (saturated on all heavy rows, linear only on
L), plus a **value head** sharing that unit (head interference). Adam moments are carried from
pretraining.

**Phases.**

| Phase | Proposals | Teacher | Budget ε | Note |
|---|---|---|---|---|
| 1 | 20 | r1 | 0.10 | |
| 2 | 20 | r2 (moved: ranges, a_1, targets at E and L) | 0.02 | tight but feasible |
| 3 | 10 | r1 | 0.03 | **temporarily infeasible**: tied-class floor 0.053 |
| 4 | 10 | r1 | 0.10 | |

**Exact capacity-limited floors (tied class, 50 × 50 grid).**
* r1: 0.053 at (0.59, 0.49).
* r2: 0.0054 at (0.51, 0.49). The continuous fit reaches 0.002, so the grid floor is a
  resolution artifact.

**Results.** Exact ΔNC of the accepted network at each phase end. A * means the budget was flagged
infeasible and the previous network retained.

| optimizer | controller | ph1 | ph2 | ph3 | ph4 | accepted / rejected | S_pd evals | max stall |
|---|---|---|---|---|---|---|---|---|
| Adam | accept-all (fixed weighting) | 0.060 | 0.054* | 0.060* | 0.060 | 60/0 | 128 | 0 |
| Adam | reject (naive rollback) | 0.060 | 0.009 | 0.090* | 0.060 | 30/30 | 181 | 20 |
| Adam | reject + shrink | 0.060 | 0.019 | 0.077* | 0.060 | 32/28 | 192 | 12 |
| Adam | interpolate | 0.060 | 0.020 | 0.074* | 0.060 | 32/28 | 294 | 18 |
| Adam | **primal-dual** (smoothed S_pd) | 0.060 | **0.002** | 0.077* | 0.060 | 33/27 | 208 | 10 |
| Adam | augmented Lagrangian | 0.060 | **0.002** | 0.077* | 0.060 | 33/27 | 208 | 10 |
| SGD | primal-dual | 0.060 | 0.018 | 0.077* | 0.060 | 31/29 | 161 | 16 |
| Adam ε = 1e‑3 | primal-dual | 0.060 | 0.003 | 0.077* | 0.069 | 31/29 | 164 | 10 |
| Adam + update projection | primal-dual | 0.060 | 0.020 | 0.054* | 0.060 | 33/27 | 190 | 13 |

Frozen-v and split-state Adam match plain Adam within 0.001.

**Gate comparison** (Adam, primal-dual).

| gate | ph1 | ph2 | ph3 | ph4 | accepted |
|---|---|---|---|---|---|
| S_str | 0.134 | 0.080 | 0.134 | 0.134 | **0 of 60** |
| S_pd | 0.060 | 0.002 | 0.077 | 0.060 | 33 |
| exact | 0.060 | 0.002 | 0.077 | 0.060 | 33 |

S_pd is exact on this family, so the S_pd and exact gates coincide.

**Findings.**
1. **Safety held in every run (T, E).** Every accepted network met its gate. The below-floor phase
   was detected in all runs (flagged, previous network retained).
2. **A loose gate stagnates.** The S_str gate rejected every proposal. A sound certificate that is
   too loose makes the controller useless; this is the "rejects every meaningful update" failure.
3. **The training surrogate must be the gate's own (smoothed) subgradient.** The first
   implementation used S_str's active-set coefficients as the penalty under an S_pd gate. That
   steered fits toward S_str's minimizer, which is S_pd-infeasible: restoration failed and the
   augmented Lagrangian accepted 3 of 60. Using the S_pd subgradient fixed it. **Sound ≠ optimal
   (constrained Proposition 3.2) applies inside the controller too.**
4. **Nonsmoothness defeats plain subgradient restoration.** The max over rival plans has kinks.
   Backtracking along one plan's subgradient stalled at ΔNC 0.036 against ε = 0.02. The smoothed
   certificate (Theorem 1.2) restored feasibility in every run.
5. **Deterministic rejection loop.** Naive rollback restores parameters *and* Adam moments, so the
   next proposal is bit-identical and is rejected again (observed: 60 consecutive rejections in a
   development run). On rejection the controller must change something: step count, duals, or
   moments. This is the stagnation diagnostic.
6. **Inactive constraint means supervised optimum, not NashConv optimum.** At ε = 0.10 every
   controller ends at 0.060, the mass-weighted CE optimum, not the floor 0.053. This is correct
   behaviour for the declared objective (P3 versus the constrained objective).
7. **An active constraint drives toward the floor.** At ε = 0.02, primal-dual and augmented
   Lagrangian with Adam reach 0.002 (P3 within the tied class). Rejection-type controllers stop at
   the first feasible point (0.009–0.020).

**Progress and stagnation diagnostics (R).**
* Consecutive rejections; restoration iterations; ratio of accepted to proposed L_sup decrease.
* "Restoration failed after k line-search rounds" is the **infeasibility evidence**. It triggers
  budget relaxation, verification escalation (if the gate is looser than exact), or capacity
  escalation (if the gate is exact).

## 4. Fixtures for `claude/native-adversarial` (specifications)

* **F20 (W6 safety).** Every accepted network in every run has S_pd ≤ its phase ε, unless that
  phase is flagged. Phase 3 is flagged in all runs.
* **F21 (loose-gate stagnation).** The S_str gate accepts 0 of 60.
* **F22 (surrogate mismatch).** An S_str-active penalty under an S_pd gate gives restoration
  failure in phase 2. Pin this as a negative control.
* **F23 (Adam dual cancellation).** |Δθ_0|(λ = 100) − |Δθ_0|(λ = 10) < 0.01 under Adam,
  and > 1 under SGD.
* **F24 (deterministic rejection loop).** Naive rollback with carried moments yields identical
  consecutive candidates (bitwise).

## 5. Status

| Result | Label |
|---|---|
| Theorem 1.1 (anytime safety) | T |
| Theorem 1.2 (smoothed certificate is an upper bound) | T |
| Propositions 2.1, 2.2 (Adam cancels dual scale; ε cutoff) | T, E |
| Gate level is the only sound level | T |
| (P2) progress | C (local CQ + step control), with E counterexamples |
| (P3) optimality | E in the tied class; no claim for NNUE |
| Loose gate → stagnation; surrogate must match the gate; smoothing needed; rejection loop | E (negative results) |
