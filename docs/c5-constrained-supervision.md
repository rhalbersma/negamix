<!-- SPDX-License-Identifier: BSL-1.0 -->
# Strategically constrained neural supervision

This note is on #95 and continues `docs/c5-supervision.md` §3 and §5. It addresses

  minimize L_mass(θ)  subject to  S(π_θ; σ_teacher) ≤ ε_fit,

where:
* L_mass is the realization-weighted (own × chance mass) cross-entropy. It is a well-conditioned
  proper score (supervision Theorem 2.1).
* S is a sound deployment certificate: S ≥ NC(π_θ) − NC(σ_teacher) for the fitted seat.

**Standing caution.** A sound certificate does **not** make its constrained training objective
NashConv-optimal (§3, Proposition 3.2).

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_constrained.py` (about 27 s). Output is in
`c5_constrained_out.txt`.

## 1. Two certificates

Notation: P is the fitted seat and R the rival. τ ranges over the rival's pure plans, h over P's
histories, and I(h) is h's row.

**S_str (span-coupling, from supervision §5).**

  S_str = max_τ [u_R(σ, τ) + Σ_h π_c π_P^σ π^τ(h) · span(h) · TV_{I(h)}] − max_τ u_R(σ, τ).

**S_pd (performance-difference certificate).** For each τ, take:
* the **first-order** term Σ_h π_c π_P^σ π^τ(h)·⟨v_R^{σ,τ}(h, ·), π_θ(I) − σ(I)⟩;
* plus the **second-order coupling** term Σ_h π_c π^τ(h)·span(h)·TV_{I(h)}·Σ_{P-ancestors h′}
  π_P^σ(h′)·TV_{I(h′)}.

Then maximize over τ and subtract max_τ u_R(σ, τ).

**Theorem 1.1 (soundness) — T, E; corrected after the Track 3 audit.** NC(π_θ) − NC(σ) ≤ S_pd and
NC(π_θ) − NC(σ) ≤ S_str. Hence also ≤ min(S_pd, S_str).

*Correction:* the earlier claim "S_pd ≤ S_str" is **false**. The second-order coupling term of
S_pd has no counterpart in S_str, which bounds the same remainder through decoupling with teacher
reach instead. *E (`c5_spd_audit.py`):* S_pd > S_str in 3 of 500 cases, on boundary or tiny-weight
teacher policies. Use the minimum.

*Proof.*
1. The exact performance-difference identity, with fitted reach above h and teacher continuation
   below, is u_R(π_θ, τ) − u_R(σ, τ) = Σ_h π_c π_P^{π_θ}(h) π^τ(h)·⟨v_R^{σ,τ}(h), Δπ(I)⟩.
2. Replace π_P^{π_θ}(h) by π_P^σ(h). The error is ≤ the probability of decoupling at an ancestor,
   Σ_{h′} π_P^σ(h′)·TV_{I(h′)}, times |⟨v_R, Δπ⟩| ≤ span(h)·TV_{I(h)}.
3. Maximize over τ.
4. S_str is sound independently. Decouple the two plays at the first P deviation along the path: the
   probability of decoupling at h is at most π_c π^τ π_P^σ(h)·TV, and after decoupling the payoffs
   differ by at most span(h) (supervision §5). ∎

*E.* Soundness holds on all 401 grid points of each W4(a) and all 2601 of each W5.
* **S_pd is exact on every fixture here.** Every nested P row's actions lead directly to terminals,
  so span = action-value difference and the coupling is tight. This is a structural feature of
  these fixtures, not a general property.
* **S_str is exact on W4 but loose on W5**, with max gap 0.525 (r1) and 0.900 (r2). The loss
  comes from span(B1) = 4 against an actual value swing of 2.5.

**Cost.** One rival best-response pass with an additive per-row bonus. S_pd also needs the rival's
continuation values v_R at P rows, which are a by-product of that pass.

## 2. Convexity, Lagrangian and active sets

**Proposition 2.1 (convexity) — T.**
* In per-row policy coordinates, L_mass is convex and S_str is convex: a max over τ of
  nonnegatively weighted TVs.
* The first-order part of S_pd is convex (a max of affine functions). The second-order coupling is
  bilinear in ancestor and descendant TVs, so S_pd is **not** convex in general.
* For parameterizations affine in the policy (tied rows, as in W4 and W5), P(ε) with S_str is a
  convex program. Slater holds if a representable policy has S_str < ε.
* For neural parameterizations nothing is convex, and the results below are local (C).

**Lagrangian.** ℒ(θ, λ) = L_mass(θ) + λ(S(θ) − ε). Dual ascent:
* θ ← argmin_θ ℒ(θ, λ) (in practice, inexact inner steps);
* λ ← [λ + ρ(S(θ) − ε)]_+.

In the convex case, standard dual subgradient theory gives convergence of the dual value and of
averaged primal iterates (C: imported).

**Proposition 2.2 (adaptive weights = the active set) — T.** Fix θ and let τ* attain the max in S.
A subgradient of S with respect to row I's policy is c_I(τ*)·∂TV_I, with
c_I = Σ_{h∈I} π_c π_P^σ π^{τ*}(h)·span(h) for S_str. Hence:
* the effective per-row weight in the Lagrangian is m_I (mass) plus λ·c_I(τ*), carried by an ℓ1
  (TV) term and not by a proper score;
* rows with c_I(τ*) = 0 are **inactive**.

*E (W5 r1 optimum).* Active rows {A: 0.5, B1: 1.4, C: 0.5}; inactive rows: E and B2.

**Proposition 2.3 (rival entry margins decide inactivity locally) — T.**
* Let region K be entered through a rival decision with margin μ_K, the rival's loss from
  entering, in counterfactual units, at the teacher.
* If the region's maximal bonus Σ_{h∈K} π_c π_P^σ span(h)·TV_{I(h)} < μ_K at θ, then no maximizing
  τ enters K, and every row of K has zero subgradient. By continuity, this persists on a
  neighbourhood of θ.
* The statement is **local**. Once the fit's TV in K grows past the margin, the rows activate
  discontinuously: the dual weight jumps from 0 to λ·c_I.
* Static margin filtering (supervision §3's "cap-filtered" weights) is the special case evaluated
  at θ = teacher. It can be wrong at the fit (§3).

**Active-set method (R).** Every k optimizer steps:
1. Run one rival pass to obtain τ* and c(τ*).
2. Train on L_mass + λ·Σ_{I active} c_I·TV_I(θ).
3. Update λ by the violation.

Cost: one best-response pass per active-set refresh, plus the extra TV term on active rows.

## 3. Fixed weightings versus constrained fitting

**Proposition 3.1 (no rule on reach, mass, targets and teacher margins is capacity-optimal) — T, E.**
* The instances W4(a), for a ∈ {2, 3, 4, 6}, share every reach, own mass, target, chance
  probability and teacher margin; the rival's entry margin at B is 0.3·1 for every a.
* The capacity-limited NashConv optimum is p* = a/(1+a): 0.67, 0.75, 0.80 and 0.86.
* Any weighting rule that depends only on those shared data returns the same p for every a, so it
  is optimal for at most one of them.
* *E.* Every reach/margin-only rule returns an a-independent p. A rule that also uses payoff spans
  (which do differ with a) moves with a, but still misses the optimum:

| rule | p at a = 2 / 3 / 4 / 6 | ΔNC at a = 2 / 3 / 4 / 6 |
|---|---|---|
| uniform | 0.62 (all) | 0.113 / 0.225 / 0.338 / 0.563 |
| on-policy reach | 0.50 (all) | 0.150 / 0.300 / 0.450 / 0.750 |
| rival-agnostic | 0.56 (all) | 0.131 / 0.263 / 0.394 / 0.656 |
| cap-filtered (static) | 0.75 (all) | 0.150 / **0.150** / 0.225 / 0.375 |
| span × cap-filtered | 0.80 / 0.83 / 0.86 / 0.89 | 0.180 / 0.200 / 0.215 / 0.234 |
| **constrained (S_pd, ε = min + 1e‑3)** | 0.66 / 0.75 / 0.80 / 0.86 | **0.101 / 0.150 / 0.180 / 0.215 (optimum up to grid)** |

* The static cap filter is optimal only at a = 3. That instance is supervision §3's W4, where its
  optimality was a coincidence.
* Span × cap-filtered is never optimal. It overshoots because the CE fit is a weighted mean, while
  the NashConv optimum sits at the incentive kink a/(1+a).
* *(Correction during this work:* the first version of the relevance test flipped σ to 1 − σ,
  which leaves a ½-½ row unchanged. The fixed test uses the farthest pure policy.)*

**Proposition 3.2 (a sound certificate is not an optimal objective) — T, E.**
* The constrained fit is optimal for its certificate. It is NashConv-optimal only where the
  certificate is exact on the relevant set.
* *E (W5 r1).* Constraining by S_str (ε = min + 1e‑3) gives ΔNC 0.153. Constraining by S_pd gives
  0.050, the exact optimum.

**W5 (two shared parameters, nested entry K1 ⊃ K2, competing constraint E on p_0, mixing rows A, C;
exact optimum on a 51 × 51 grid).**

| method | r1: θ | ΔNC | r2 (changed ranges): θ | ΔNC |
|---|---|---|---|---|
| exact optimum | (0.60, 0.50) | 0.050 | (0.50, 0.50) | 0.000 |
| uniform | (0.50, 0.74) | 0.208 | (0.50, 0.74) | 0.072 |
| on-policy reach | (0.50, 0.50) | 0.088 | (0.50, 0.50) | **0.000** |
| rival-agnostic | (0.64, 0.50) | 0.070 | (0.62, 0.50) | 0.036 |
| cap-filtered | (0.64, 0.50) | 0.070 | (0.62, 0.50) | 0.036 |
| span × cap-filtered | (0.70, 0.50) | 0.115 | (0.68, 0.50) | 0.064 |
| constrained, S_str | (0.74, 0.50) | 0.153 | (0.74, 0.50) | 0.127 |
| **constrained, S_pd** | **(0.60, 0.50)** | **0.050** | **(0.50, 0.50)** | **0.000** |

* The best *fixed* rule changes between range regimes: rival-agnostic and cap-filtered (equal here)
  in r1, on-policy in r2.
* Constrained fitting with the tight certificate attains the capacity-limited optimum in both.

## 4. Stability under changing teacher, ranges and margins

*E (W5 r1 → r2).* Chance shifts toward K and E, and a_1 changes from 1.5 to 1.
* The optimum jumps from (0.60, 0.50) to (0.50, 0.50).
* The r1 constrained fit reused under r2 **violates** the new budget (S_str 0.190 > ε_2 = 0.165).
* After 15 dual steps under r2, a warm start from r1's λ is *worse* than a cold start (ΔNC 0.106
  against 0.085). The active set changed, and the old multiplier pushed the wrong rows.

**Proposition 4.1 — C.** If the active set is unchanged, strict complementarity holds, and ℒ is
locally strongly convex in θ, then the constrained solution is locally Lipschitz in (teacher,
ranges, margins). This is standard sensitivity analysis, imported. When an entry margin crosses
zero, the active set changes and the solution can jump. Nothing in the problem prevents that.

**Recommendations (R).**
* Recompute the certificate after any teacher or range change before reusing a fit. That costs
  one pass.
* Reset λ only on rows whose margin or active status changed.
* Margin drift between fits obeys `c5-followups.md` Proposition 2.6, |Δμ| ≤ 2U·Σ‖Δw‖_1. This gives
  a conservative way to keep the old active set: deflate margins by the drift bound.

## 5. Local repair with nested certificates

* S is a max–sum over the rival's tree with per-row bonuses, so `c5-followups.md` Proposition 2.1
  (incremental recomputation along changed paths) applies when the bonuses change only in a
  region.
* Nested certified regions can enter through their sublinear envelopes (`c5-followups.md` §3),
  with the bonus folded into the stored points.

**Caveat (T).** With **shared parameters**, every fit step changes TV at *all* rows. Locality
therefore requires re-measuring TV everywhere: a forward pass, with no rival pass. The rival pass
can then be restricted to regions whose bonus changed by more than a tolerance δ. The rest
contributes at most δ·(coefficient), by monotonicity of the max–sum. So the repair is local in
best-response passes, not in forward passes.

## 6. Composable budgets

**Theorem 6.1 (composition) — T.**

  NC(deployed) ≤ NC(teacher) + S(fit; teacher)
              ≤ [R̃_0 + R̃_1 + L_prop + B̄_T]/W + Σ w γ/W + S(fit; teacher),

where:
* R̃_i are the trunk regrets, including the played-insertion angle penalty (alternation
  Corollary 1.2);
* L_prop is the proposal ledger (proposal note Theorem 5.1);
* B̄_T = max(0, −B_T) = 0 under the realized guard (realized-guard Theorem 2.1);
* γ is the per-round solve gap.

*Proof.* NashConv is a sum of best responses. Apply the teacher certificate, then Theorem 1.1. ∎

**Budgets.**

| Budget | Governs | Spent by | Certificate |
|---|---|---|---|
| ε_opt | optimizer convergence | proposal insertions (ledger), alternation (guard), inexact solves | online, from optimizer data |
| ε_fit | neural projection | each fit admission | S_pd per fit, one rival pass |

They compose additively and are controlled separately. This is the separation of strategic
improvement from neural projection.

In Phase E, where the deployed fit becomes the next proposal, the same TV field enters the proposal
ledger with **own-reach** weights. That is a different weighting from S, with no double counting:
one is regret, the other is deployment.

## 7. Fixtures for `claude/native-adversarial` (specifications)

* **F14 (W4(a) family).** Assert the fixed-rule table: reach/margin-only rules give an
  a-independent p, and the span rule is never optimal. Assert that the S_pd constrained fit equals
  argmin ΔNC (to grid) for each a.
* **F15 (W5 nested).** Assert:
  * S_pd ≥ ΔNC and S_str ≥ ΔNC on the grid;
  * the S_str gap > 0.5;
  * S_str-constrained ΔNC − S_pd-constrained ΔNC > 0.1 (sound ≠ optimal).
* **F16 (range change).** Assert that the r1 constrained fit violates the r2 budget. Pin the
  warm-start dual result as fixture-specific E.

## 8. Status

| Result | Label |
|---|---|
| Theorem 1.1 (S_pd and S_str both sound; use their minimum; the ordering claim was withdrawn) | T, E |
| S_pd exact on W4/W5 (structural) | E |
| Proposition 2.1 (convexity in policy space; S_pd second order not convex) | T |
| Propositions 2.2, 2.3 (active sets, local margin inactivity) | T |
| Proposition 3.1 (no reach/margin-only rule is capacity-optimal) | T, E |
| Proposition 3.2 (sound ≠ optimal) | T, E |
| Dual convergence (convex case) | C (imported) |
| Proposition 4.1 (sensitivity under fixed active set) | C (imported) |
| Theorem 6.1 (composable budgets) | T |
| Primal–dual with Adam inner loops | J (interacts with `c5-adam-sensitivity.md`) |
