# LP13 B-AT and #120: a short theoretical reconciliation

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** A concise follow-up to `docs/lp13-strategic-projection.md` (#120). It does **not** reopen #120.

Sources:
* #122 at `fd94612`: B-AT recipe (`training/calibrate_lp13.py`), ablations, stage 1–2 mechanism ranking;
* #121 (LP3 E-current-v2).

No new experiments. **Labels:** T theorem, C conditional, E reported measurement, R recommendation.

## 1. What B-AT optimizes, exactly

From `calibrate_lp13.transit` and `audit_leduc_priority.adjust`, the B-AT policy term at transit weight
t = min(1, fit/16) is

  (1−t)·Σ_I c(I)X_A(I)·KL(b_A(I) ‖ f(r_own))
  + (t/2)·Σ_I c(I)X_T(I)·[KL(b_T(I) ‖ f(r_T)) + KL(b_T(I) ‖ f(r_own))],

all divided by the same fixed denominator. Here:
* X_A is the frozen entry student's own reach and b_A its own-context rows;
* X_T is the teacher's own reach (B3 weight) and b_T its rows;
* c(I) is the per-infoset chance mass, common to both weights;
* r_own and r_T are the student's own and the teacher's exact ranges.

**Reading (T, #120 P3 and §3.5(a)).**
* *Own context.* The anchor term and B3R's own-range term are evaluated on the **same** network outputs f(r_own).
  On that context P3 applies exactly: their sum equals (1 − t/2)·D_ψ(X_{t′}, Y^own) + const, with

  X_{t′} = [(1−t)X_A + (t/2)X_T] / (1 − t/2), so t′ = t/(2−t).

  **On the own context, B-AT is the corrected realization-anchored target of #120 §3.5(c)**, with weight t′ ≤ t.
* *Teacher context.* The term (t/2)·D_ψ(X_T, Y^tc) carries no anchor: it imitates the teacher's selection from
  fit 1. This is the cross-context loss mixing that §3.5(b) flags. At fits < 16 the two contexts have different
  targets (X_{t′} vs X_T).
* *Compared with §3.5(c).* B-AT has no target-consistent context r(X_{t′}), and no certified admission of t. Its
  ramp is fixed, and the teacher is cold at the restart.
  * So the target inherits NC(X_{t′}) ≤ (1−t′)·NC_A + t′·NC_T(τ) (§3.5(d)) without monitoring it.
  * With t′ ≤ t and a 16-fit ramp, this was evidently benign at LP13.

## 2. What the experiments establish

**Equilibrium-selection transit (confirmed, E).**
* Stage 2 ranks selection transit first: the LP-vertex A teacher vs the PDCFR+ B family, TV 0.12–0.13 (16× LP3).
* A **motion-free refit to the PDCFR+ average reproduces the B failure.** This is #120's D1(b) logic in its
  sharpest form: the failure needs no teacher motion, only a different selection.
* B-AT's transit-only ablation halves the own-context error at fit 32 (B3R 33.4/40.0 → 16.4/19.9 mBB).
* Capacity is not supported and objective inadequacy is rejected, as #120 predicted.

**Optimizer timescale (new; not in #120, E).**
* Stage 2 ranks second the **lifetime LR clock**, lr = 10⁻³·(1 + 17·fits/16)^{−1/2}, together with inherited Adam
  moments.
* After A's long fit history this makes the B learning rate small at entry. With n ≈ 600 A fits it is
  ≈ 10⁻³/√640 ≈ 4·10⁻⁵, an estimate from the formula, not a logged value. That is roughly 25× below the
  teacher-round clock's value at the teacher restart (≈ 10⁻³).
* Clock-only gives 11.8/20.4 at fit 32.
* #120's tabular transit fixture used a fixed step size, so it could not see this factor.

**Interaction (E).** Both components together give 3.13/3.54 at fit 32 and certify (window fits 93–124 / 93–124).
* Generalization: on LP3 and KP13, B-AT lowers entry peaks without delaying certification materially.
* D-AT (the same transit at D) lowers the tc/own peak but delays the learned context, so D-tiny stays the D recipe.

## 3. Why neither intervention alone suffices: a tracking-error model (C)

**Assumption (PO1 of #120; local).** Fix a metric d on the student's deployed own-context plans; √D_ψ or
chance-weighted plan ℓ₁ will do. Assume one fit at learning rate η contracts the distance to a *fixed* target by a
factor ρ(η) < 1, with 1 − ρ(η) ≈ κ·η·(steps per fit) for small η (local strong convexity).

**Tracking bound (C).** Let e_k = d(Y_k, X_{t′_k}) and Δ_k = d(X_{t′_k}, X_{t′_{k+1}}) be the target's motion per
fit. Then

  e_{k+1} ≤ ρ·e_k + Δ_k ⟹ e_k ≤ ρ^k·e_0 + Σ_j ρ^{k−1−j}·Δ_j ≤ ρ^k·e_0 + max_j Δ_j / (1−ρ).

With the NC-Lipschitz bound (#120 Thm 2, or U-Lipschitz in plan ℓ₁):

  NC(Y_k) ≤ NC(X_{t′_k}) + L·e_k,  with NC(X_{t′_k}) ≤ (1−t′_k)·NC_A + t′_k·NC_T(τ_k).

| Arm | e_0 | Δ per fit | 1 − ρ | Predicted error at fit 32 | Measured (own, fit 32) |
|---|---|---|---|---|---|
| B3R (abrupt, lifetime clock) | full gap D | ≈ 0 after the jump | small | ≈ ρ³²·D, still large | 33.4 / 40.0 |
| transit only (lifetime clock) | 0 | ≈ D/16 (half on own via t′) | small | ≈ Σ Δ ≈ D: lag accumulates | 16.4 / 19.9 |
| clock only (abrupt) | full gap D | ≈ 0 | larger | ρ³²·D, **and** the path crosses the coherent valley (#120 §0: 15–48 mBB) | 11.8 / 20.4 |
| B-AT (both) | 0 | ≈ D/16 | larger | ≈ D/(16·(1−ρ)), small | 3.13 / 3.54 |

**Reading.**
* The tracking error is ≈ (target motion per fit) / (contraction per fit). The ramp lowers the numerator; the clock
  raises the denominator.
* At the tested horizon (32 fits for the ablation) only their product is small enough.
* Separately, the anchored target stays near the equilibrium set (#120: realization path ≤ 0.009 mBB), while the
  abrupt arm's iterate follows a coherent path through the 15–48 mBB valley. So with the clock alone, even fast
  contraction passes through bad intermediate profiles.

**Status.**
* The recursion itself is elementary (T, given the contraction assumption).
* The contraction assumption, its ρ(η) form and the Lipschitz constant are **unverified** for the network: C.
* Nothing here predicts that either arm alone would fail at a longer horizon. B3R and transit-only may converge
  eventually; the claim is about the tested horizon only.
* *Cheap check (R, no new runs):* estimate ρ from the archived traces as the per-fit ratio of the policy KL to a
  frozen target. That would turn the table's middle column from qualitative to quantitative.

## 4. Status of #120 claims

| #120 claim | Status after #122 |
|---|---|
| Selection mismatch (LP vertex vs CFR family) is the primary mechanism | **confirmed** (stage-2 rank 1; motion-free refit reproduces) |
| Capacity not implicated; objective adequate within one selection | **confirmed** (capacity not supported; objective inadequacy rejected) |
| Frozen ≈ moving because the target set is fixed | **confirmed in substance**; cold-teacher wander exists but ranks 3rd |
| Residual = selection × shared-representation coherence | **weakened**: an independent optimizer-timescale factor (LR clock, Adam state) is needed and ranks 2nd; interference ranks 4th (moderate). The belief-through-trunk displacement (78–99 mBB) is new evidence for interference, but at D, not B. |
| Range extrapolation explains the teacher-range entry score | **weakened for B** (range ranked weak); not tested further |
| Realization-anchored transit helps coherent learners; adopt only on a positive D2 | **confirmed in a variant**: B-AT's anchor is own-context-only (exact P3 there) and helps, but only with the clock |
| §3.5: cross-context loss mixing fits contexts to different selections | **true as a statement about the objective** (B-AT's teacher-context term is unanchored), but **not limiting in practice** at K = 16 with t′ ≤ t |
| §3.5(c) corrected objective (target-consistent context, certified t) is preferable | **open**: not tested. B-AT shows the simpler own-context anchor suffices at LP13 |
| PO1 (tracking), PO2 (own-context contraction) | **open**; §3 gives the conditional form PO1 would make rigorous |

**#121 cross-check (E).**
* At LP3 E-current, admission at α ≤ 1/16 changes certification by ≤ 6 fits. Exact average proposals at 1/16 shorten
  the PDCFR+ last-iterate transient by only 340/90 of ~7,300–9,400 rounds.
* This is consistent with S12 (#123): admission inside a full-traversal teacher gives no material acceleration.
* The observation that the mean of consecutive iterates scores far better during the transient concerns
  last-iterate stabilization, i.e. S11's territory. S11 remains closed.
