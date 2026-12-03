<!-- SPDX-License-Identifier: BSL-1.0 -->
# Realized-improvement guard: certified alternating PDCFR+ in the bilinear and subgame settings

This note is on #95 and continues `docs/c5-alternation-played.md`.
* The **reference** is simultaneous PDCFR+ with one shared exact solve.
* The goal is an alternating algorithm that keeps alternation's speed and carries a convergence
  certificate that needs **no** continuity of LP equilibrium selection, no bound on the #88
  collapse cost Γ, and no curvature bound.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_realized.py` (about 27 s). Output is in
`c5_realized_out.txt`.

## 1. Mixed schedules and the exact identity

**Mixed schedule.** In round t:
* seat 0 always updates against seat 1's current iterate;
* seat 1 then faces either the **new** seat-0 iterate (an *alternating* round, t ∈ Alt) or the
  **old** one (a *simultaneous* round).

Write s(t) ∈ {t+1, t} for the seat-0 index seat 1 faced.

**Accumulation (the pairing rule).** Accumulate, with the **same** weight w_t for both seats:
* seat 1's iterate y_t (with z^{A_t} in subgame mode);
* the seat-0 iterate seat 1 faced, x_{s(t)} (with y^{A_t} in subgame mode).

Seat 0's PDCFR+ state is never modified by the schedule.

**Theorem 1.1 (bilinear identity) — T, E.** With x̄ = Σ_t w_t x_{s(t)}/W and ȳ = Σ_t w_t y_t/W,

  W_T · NC(x̄, ȳ) = R_x + R_y − Σ_{t∈Alt} w_t r_t,   r_t := u(x_{t+1}, y_t) − u(x_t, y_t).

Here R_x is seat 0's weighted external regret against the y_t it faced, and R_y is seat 1's against
the x_{s(t)} it faced.

*Proof.*
1. W·max_z u(z, ȳ) = R_x + Σ_t w_t u(x_t, y_t).
2. W·max_z(−u(x̄, z)) = R_y − Σ_t w_t u(x_{s(t)}, y_t).
3. Add the two lines and use NC = max_z u(z, ȳ) − min_z u(x̄, z). ∎

*E.* The identity holds to 4·10⁻¹⁶ in 24 runs.

There is no boundary term and no weight shift, unlike #88's X⁺ convention and `c5-followups.md`
Theorem 1.1. The price is that the deployed seat-0 average is "what seat 1 faced". That is
consistent accumulation, which the implementation must follow.

**Theorem 1.2 (subgame trunk, one exact solve per round) — T, E.** Setting: shared-cross, as in
`c5-followups.md` §1.3.
* A_t is solved at (x_0^t, x_1^t).
* Seat 0's values are typed best-response CFVs against z^{A_t}.
* Seat 1's values are typed best-response CFVs against y^{A_t} at x_0^{s(t)}.
* Accumulate (p_1^t ⊕ z^{A_t}) and (p_0^{s(t)} ⊕ y^{A_t}) with weight w_t.

Then

  W_T · NC(σ̄) ≤ R̃_0 + R̃_1 − Σ_{t∈Alt} w_t r_t,   r_t := Φ_t(x_0^{t+1}) − v(A_t),

where Φ_t(x_0) = min_z L(x_0 ⊗ y^{A_t}, z), the value seat 0 guarantees with the stale continuation
at the new range.

*Proof.*
1. As in Theorem 1.1, with "≤" because typed best-response CFVs bound the values of every
   continuation plan.
2. The on-policy residual is Σ_t w_t(a_t − b_t), where a_t = v(A_t) and b_t = Φ_t(x_0^{s(t)}).
3. In simultaneous rounds, b_t = Φ_t(x_0^t) = v(A_t), because y^{A_t} is an equilibrium strategy at
   x_0^t. So only alternating rounds contribute. ∎

*E.* The certificate holds in all 9 G2 runs. In simultaneous mode the residual is ≤ 6·10⁻¹⁷·W.

**Remark (inexact solves).** If A_t has ranged saddle gap γ_t, simultaneous rounds contribute ≤ γ_t
and the certificate gains Σ w γ/W. This is the CFR-D term.

## 2. The realized guard

**Algorithm G (realized-improvement guard).** Keep the budget B_t = Σ_{s∈Alt, s≤t} w_s r_s, with
B_0 = 0. In round t:
1. Solve A_t (needed in every mode), compute seat 0's values, run seat 0's PDCFR+ update, and obtain
   x_0^{t+1}. The PDCFR+ state is updated with the values actually received, as usual.
2. Compute seat 1's values against y^{A_t} at x_0^{t+1}. This best-response pass is needed in any
   alternating scheme, and it returns Φ_t(x_0^{t+1}), hence r_t, exactly.
3. If B_{t−1} + w_t r_t ≥ 0, play an alternating round: keep those values and set
   B_t = B_{t−1} + w_t r_t.
4. Otherwise play a **simultaneous round**:
   * compute seat 1's values against y^{A_t} at x_0^t. That is one more best-response pass, or zero
     if the solver returns typed equilibrium values;
   * set B_t = B_{t−1}.
5. Seat 1 updates. Accumulate per §1.

**Theorem 2.1 (certified convergence of guarded alternation) — T.** Under Algorithm G:

  NC(σ̄_T) ≤ (R̃_0 + R̃_1)/W_T,

so NC = O(T^{−1/2}) by #88 §1's regret bound, which holds for any loss sequence and hence any
schedule.

*Proof.* Theorem 1.2 and B_T ≥ 0. ∎

The certificate does **not** need:
* continuity of LP equilibrium selection;
* Γ = o(W) (#88's open condition);
* a bound on the curvature term κ;
* the B/H/M modifications of the iterate (Phase C).

Seat 0's optimizer state stays authoritative, because rejected rounds change only what seat 1
faces.

**Corollary 2.2 (bilinear, zero extra cost) — T, E.**
* In bilinear games r_t = J_t = ⟨x_{t+1} − x_t, g_t⟩ is known from seat 0's own values *before*
  seat 1 is evaluated. So the schedule decision costs nothing.
* This is #88's J-budget with the fallback "simultaneous round" in place of Phase C's H/M
  modification.
* *E (6×6, 9×9, 30×30, 3×3):* zero fallbacks. Guarded and alternating coincide, and both beat
  simultaneous by 1–4 orders of magnitude:

| game | T | simultaneous NC | guarded NC |
|---|---|---|---|
| 6×6 | 100 | 8.7e‑4 | 2.1e‑5 |
| 6×6 | 1000 | 4.0e‑11 | 1.2e‑11 |
| 9×9 | 1000 | 1.5e‑9 | 2.3e‑12 |
| 30×30 | 1000 | 4.1e‑5 | 1.7e‑5 |
| 3×3 | 1000 | 1.4e‑9 | 3.4e‑13 |

The certificate is now unconditional, where #88 left it open.

**E (subgame trunk G2, exact LP solves).** Each round uses 4 solves (one per boundary state). A
best-response (BR) pass is one continuation traversal for one seat.

| mode | T | NC | certificate | fallbacks | BR passes |
|---|---|---|---|---|---|
| simultaneous | 200 | 1.39e‑2 | 1.39e‑2 | — | 400 |
| alternating (unguarded) | 200 | 2.29e‑2 | 2.39e‑2 | — | 400 |
| **guarded** | 200 | **1.34e‑2** | 1.34e‑2 | 19 | 419 |
| simultaneous | 400 | 1.05e‑2 | 1.05e‑2 | — | 800 |
| alternating (unguarded) | 400 | 1.87e‑2 | 1.90e‑2 | — | 800 |
| **guarded** | 400 | **9.37e‑3** | 9.37e‑3 | 33 | 833 |

* Unguarded shared-cross is *worse* than simultaneous here. Its residual is positive (+4.7e‑3·W),
  so alternation hurt.
* The guard removes the harmful alternations (about 8% of rounds) and beats simultaneous at
  T = 400, for 4% extra passes.
* At T = 50 the guard is still behind (7.0e‑2 against simultaneous 8.5e‑2 and alternating 4.8e‑2):
  early budget conservatism.
* The **computational advantage is game-dependent (E)**. The certificate is not (T).

## 3. What a cheaper guard cannot do

**Proposition 3.1 (the linearized guard is insufficient) — T, E.** Gating on J0_t (seat 0's
linearized lookahead) does not control r_t. Two separate mechanisms make r_t < 0 while J0_t > 0:
1. **Curvature.** By concavity of v_b in x_0 (alternation Lemma 2.1), the realized gain is at most
   the linearized one.
2. **Stale zero-range selection** (shared-cross only). Φ_t uses y^{A_t} at types whose range was 0
   in A_t, where y^{A_t} is an arbitrary selection.

*E.* With J0 > 0 but r < 0: 69 of 400 rounds unguarded, and 45 of 400 under the guard.

**Theorem 3.2 (no seat-0-side certificate of r_t exists) — T.** Every quantity available to seat 0
before seat 1's best-response pass leaves r_t undetermined, even its sign. That covers
(x_0^t, x_1^t, z^{A_t}, Q_0^t, the PDCFR+ state, x_0^{t+1}).

*Minimal counterexample.*
* Let type L of seat 0 have zero range at a boundary in A_t, and let x_0^{t+1}(L) > 0.
* Any y(L) completes an equilibrium of A_t. Seat 1's best response to y at x_0^t ignores L's
  continuation, because L's weight is 0, and seat 0's equilibrium condition binds only
  positive-range types.
* Two selections y(L), y′(L) therefore give identical z^{A_t}, Q_0^t and PDCFR+ step, but differ in
  Φ_t(x_0^{t+1}) by x_0^{t+1}(L)·(value difference of y(L) and y′(L) against the best response).
* That difference can be any number in [−2U, 2U]·x_0^{t+1}(L). ∎

*Additional information required.* Either:
* seat 1's best-response pass against y^{A_t} at x_0^{t+1} (which shared-cross computes anyway);
  or
* a selection that is a typed best response for zero-range types (the S1 contract) **plus** a
  curvature bound.

The first is free. So a one-solve guard is possible (Algorithm G), and a zero-pass guard is
impossible in general.

**Proposition 3.3 (damping, partial steps, rollback are dominated) — T.**
* *Partial step.* x_0(λ) = x_0^t + λ(x_0^{t+1} − x_0^t):
  * by concavity of Φ_t along the segment, r(λ) ≥ λ·r(1) and r(λ) ≤ λ·⟨supergradient at x_0^t, Δx_0⟩;
  * a negative r(1) is therefore only scaled by λ, not fixed;
  * the damped iterate is a **played insertion**, with regret penalty from alternation Corollary 1.2
    (an angle term);
  * each trial λ costs a best-response pass.
* *Rollback* (λ = 0) gives r = 0 but is also an insertion.
* The simultaneous round gives r = 0 exactly, with **no** insertion and at most one pass. It
  dominates all three in certificate terms. Damping helps only if r′(0⁺) > 0 and one wants positive
  realized gain at the price of an insertion penalty, which is not needed for the certificate.

**Cross mode (two solves).** r_t = v(B_t) − v(A_t) is exact after B_t's solve. Algorithm G applies,
at twice the solve cost of shared-cross. It is useful only where a second exact solve is cheap.

## 4. Played insertions and carried state

* **Played insertions — T.** If seat 0's played iterate at round t+1 is an inserted x̃, then r_t is
  evaluated *at x̃*. The guard therefore automatically refuses to let seat 1 face a harmful
  insertion, and the realized term stays controlled.
  * The insertion still enters R̃_0 through alternation Corollary 1.2, as the angle penalty. Its
    budget is the proposal ledger's, not the guard's.
  * Composition: NC ≤ (R̃_0[insertion penalty] + R̃_1)/W.
* **Finite carried optimizer state — T.** With carried (R, Z, step counter) at t_0:
  * ‖R_t‖² ≤ ‖R_{t_0}‖² + 3G²(t − t_0);
  * the regret bound gains w_T‖R_{t_0}‖ (finite, hence o(W));
  * the guard's budget may start at B_{t_0} = 0; carrying an old budget is optional and only
    loosens it.

## 5. Costs and controller integration (R)

| Item | Extra cost per round | Controller role |
|---|---|---|
| Bilinear guard | 0 (r = J from seat 0's own values) | default in every tabular or exact phase |
| Shared-cross guard | 0 when accepted; 1 BR pass (or 0 with solver duals) per fallback | default schedule for subgame trunks; log the fallback rate |
| Simultaneous reference | — | certified fallback when the fallback rate exceeds about 50% |

The certificate (R̃_0 + R̃_1)/W is available online at every round from data the optimizer already
holds. It is the optimizer side of the error budget, kept separate from the fit admission budget.

## 6. Fixtures for `claude/native-adversarial` (specifications)

* **F11 (identity).** Mixed schedules on random matrix games. Assert Theorem 1.1 to 1e‑12·W for
  random Alt sets, not just the guard's.
* **F12 (G2 guard).** Assert:
  * certificate ≥ NC in every mode;
  * guarded budget ≥ 0 at every round;
  * at T = 400, guarded NC < simultaneous NC < unguarded NC (pinned E, fixture-specific).
* **F13 (zero-range selection).** Build Theorem 3.2's pair: two LP solutions differing only in
  y(L). Assert identical seat-0 data and r_t of opposite sign.

## 7. Status

| Result | Label |
|---|---|
| Theorems 1.1, 1.2 (mixed-schedule identity and certificate) | T, E |
| Theorem 2.1 (guarded alternation converges; no Γ, κ or selection continuity needed) | T |
| Corollary 2.2 (bilinear guard at zero cost) | T, E |
| Proposition 3.1; Theorem 3.2 (no seat-0-side certificate) | T, E |
| Proposition 3.3 (damping and rollback dominated) | T |
| Played insertions and carried state | T |
| Speed advantage over simultaneous | E, game-dependent |
| Fallback rate → 0 asymptotically | J |
