<!-- SPDX-License-Identifier: BSL-1.0 -->
# Realization-weighted neural projection: geometry, joint supervision, strategic bounds

This note is on #95 (Track 1). It gives the mathematical foundations of the LD6 intervention:
* mass-weighted belief supervision;
* own-realization-weighted policy supervision.

Together these brought the full C transition to 0.261/0.534 milli-native. The sustained 32-fit
certification is still pending, so **no change to the LD6 value objective is proposed here.**

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_projection.py` (about 15 s). Output is in
`c5_projection_out.txt`.

## 1a. Connection to CFR averaging and sequence-form geometry

**CFR averaging is a realization-plan average.**
* Write X_t(I) for seat i's own reach of infoset I under σ_t (the realization weight of I's parent
  sequence), and X_t(Ia) = X_t(I)·σ_t(a|I).
* CFR's average behavioural strategy is x̄(a|I) = Σ_t w_t X_t(Ia) / Σ_t w_t X_t(I). That is the
  behavioural strategy of the averaged **realization plan** X̄ = Σ_t w_t X_t / W.
* Averaging happens in sequence form. Normalization is a read-out.

**Theorem 1 (own-realization-weighted KL is the dilated-entropy Bregman divergence) — T, E.** Let
ψ(X) = Σ_I Σ_a X(Ia) log(X(Ia)/X(I)) be the dilated negative entropy with unit weights. Then for
realization plans X, Y,

  D_ψ(X, Y) = Σ_I X(I) · KL(b_X(·|I) ‖ b_Y(·|I)).

*Proof.*
1. ∂ψ/∂X(Ia) = log b_X(a|I) + 1 − c(Ia), where c(Ia) is the number of own infosets whose parent
   sequence is Ia, because Σ_b X(Jb) = X(Ia) for each such child J.
2. Substitute into ψ(X) − ψ(Y) − ⟨∇ψ(Y), X − Y⟩. The c and +1 terms cancel by the same identity.
   ∎

*E.* The identity holds to 1.8e‑15 on 400 random Kuhn pairs, for both seats. **Interior profiles
only** (Dirichlet samples).

*Audit qualification (boundary).*
* ∇ψ(Y) contains log b_Y(a|I), which is undefined where b_Y(a|I) = 0. The identity is proved on the
  relative interior.
* At the boundary, D_ψ(X, Y) is defined as the limit, with the conventions 0 log 0 = 0 and
  X(I)·KL = 0 when X(I) = 0.
* With support mismatch (b_X(a|I) > 0 = b_Y(a|I) at a row with X(I) > 0), both sides equal +∞.
* So the identity extends with these conventions, but the gradient form does not. Training must
  keep the model on the interior: softmax heads do.

**Consequences.**
1. **Supervision is an M-projection.** Own-realization-weighted policy cross-entropy against a
   teacher X̄, with weights X̄(I), equals D_ψ(X̄, Y_θ) + const. Fitting a shared model therefore
   computes a **right (M-) Bregman projection** of the teacher's averaged realization plan onto the
   model's realization-plan manifold, in dilated-entropy geometry.
   * This is the geometry of entropic CFR / OMD with dilated regularizers. The supervision
     objective is the CFR averaging geometry, not an ad-hoc weighting.
2. **Teacher reach versus candidate reach — T.**
   * Teacher-reach weighting with forward KL gives D_ψ(X̄, Y). The weights are **fixed targets**,
     constants of the teacher, and are never differentiated.
   * Candidate-reach weighting with reverse KL gives D_ψ(Y, X̄): the left (I-) projection, which is
     mode-seeking. The weights Y_θ(I) **must be differentiated** through the candidate's upstream
     policy. These terms are the policy-gradient-like contributions of changed downstream reach.
   * Candidate-reach weighting with forward KL is **not a Bregman divergence** of ψ. Treating its
     weights as fixed (stop-gradient) yields a fixed point that minimizes no objective.
   * *E (W5, tied model):*

| weighting | ΔNC |
|---|---|
| teacher-weighted forward KL (M-projection) | **0.088** |
| candidate-weighted forward KL (full gradient) | 0.151 |
| candidate-weighted forward KL (stop-gradient fixed point) | 0.168 |
| candidate-weighted reverse KL (I-projection) | 0.216 |

**R.** Use teacher reach with fixed weights. This is exactly the LD6 recipe.

3. **Which reach.** The weight is **own** reach X̄(I). It excludes chance and rival reach.
   * Excluding the rival is what makes deterrence rows (zero rival reach) fully supervised, unlike
     on-policy joint-reach weighting (supervision Theorem 3.1).
   * Including chance gives the chance-weighted variant D_c = Σ_I π_c(I) X̄(I) KL ≤ D. It is a
     tighter certificate (§1c). As a training weight it differs only when chance is non-uniform
     across a seat's infosets.

## 1b. A common unnormalized representation for belief, policy and value

**Principle — T.** Each head supervises a **degree-1 (unnormalized) strategic quantity**, by a
mass-weighted proper score of its normalized read-out. By supervision Theorem 2.1, a mass-weighted
proper score is linear in the unnormalized numerator, so all three heads are Lipschitz in the
teacher state. Zero mass means zero weight: the head is unconstrained there, which is
well-conditioned.

| Head | Unnormalized object | Mass | Read-out | Loss |
|---|---|---|---|---|
| belief at public state s | joint history reach π(h) = π_c π_0 π_1 (all players and chance) | public probability m(s) = Σ_{h∈s} π(h) | posterior b(h\|s) | Σ_s m(s) CE(b_s, b̂_s) = KL of the joint (s, h) distribution, given matched marginals |
| policy at infoset I | own realization X(Ia) | own reach X(I) | behavioural b(a\|I) | Σ_I X(I) CE(b_I, q_I) = D_ψ + const (Theorem 1) |
| value at infoset I | counterfactual value cfv(I) (opponent × chance reach times the conditional value) | counterfactual mass m_cf(I) = π_{−i} π_c(I) | conditional value v = cfv/m_cf | Σ_I m_cf(I)(v̂_I − v_I)² |

**Common origin — T.** Each is the chain-rule decomposition of a divergence over the
unnormalized object:
* belief: KL over the joint (s, h) distribution;
* policy: the dilated KL over the realization plan (Theorem 1);
* value: squared error weighted by the mass that turns conditional values into counterfactual ones.

They differ in *whose* reach is the mass, and that is dictated by what the object is:
* posteriors are conditional on public information, so the mass is the **public** probability;
* policies are conditional on own sequences, so the mass is **own** reach;
* counterfactual values are conditional on others' sequences, so the mass is **opponent × chance**
  reach.

Best-response reach enters none of them. It belongs to the strategic certificate (§1c,
supervision §3), not to the projection.

**Value-head options (theory only; no recipe change before certification).**

| Objective | Zero-mass limit | Preserves the strategic quantity? |
|---|---|---|
| uniform conditional MSE | **ill-conditioned**: an O(1) gradient from a mass-1e‑8 numerator change (E: 2.0) | no; dominated by degree-0 noise |
| mass-weighted conditional MSE (mass = m_cf), equal to counterfactual-mass-weighted squared error | well-conditioned (E: 2e‑8) | **yes**: Σ_I m_cf\|Δv\| ≤ √(Σ m_cf)·√(Σ m_cf Δv²), so it controls the plan-weighted counterfactual error that enters CFR-D bounds (C4, C5 §6) |
| unnormalized counterfactual MSE (effective weight m_cf²) | over-damped (E: 2e‑16) | only partly: under-weights mid-mass infosets, so the strategic error is controlled only through Σ m² |
| strategically weighted (plan-max of counterfactual error) | well-conditioned | exactly the CFR-D leaf-error term, but non-smooth (a max over plans); its natural smooth surrogate is the m_cf-weighted MSE row |

**R (theory).** The m_cf-weighted conditional MSE is the value objective consistent with the
policy and belief principles. Whether LD6 should adopt it is a question for after certification.

## 1c. Projection error and exploitability

**Theorem 2 (Pinsker-dilated bound; no best-response pass) — T, E.** For teacher σ and fitted σ′,
with d_j the maximal number of seat j's infosets on a path,

  NC(σ′) − NC(σ) ≤ U · Σ_j √(2 d_j · D_j),

where D_j is either the own-realization-weighted KL or (tighter) the chance-weighted D_c,j.

*Proof.*
1. Lemma 1 (C5 part 1) gives NC(σ′) − NC(σ) ≤ 2U Σ_j max_τ Σ_I a_I TV_I, with
   a_I = Σ_{h∈I} π_c π^τ(h)·X_j(I).
2. Pinsker gives TV_I ≤ √(KL_I/2).
3. Cauchy–Schwarz with weights √X_j(I) gives Σ_I a_I √(KL_I/2) ≤ √(Σ_I (Σ_h π_cπ^τ)² X(I))·√(D/2).
4. Since Σ_h π_c π^τ ≤ 1, the first factor is ≤ √(Σ_I Σ_h π_c π^τ X(I)) ≤ √d_j: at each own depth
   the reach probabilities sum to ≤ 1. ∎

*Audit qualification (shared parent sequences).*
* D_own = Σ_I X(I) KL_I sums **sequence-form coordinates**. Infosets that share a parent sequence
  (different chance or opponent observations) each carry the full weight X(parent·a), so D_own is
  not a probability-weighted divergence and can exceed the pathwise one by the observation
  branching.
* The proof's √d factor uses **pathwise** probabilities: for a fixed rival plan, the reach
  probabilities at one own depth sum to ≤ 1. So the bound is valid with D_own, but loose by that
  branching.
* D_c (chance-weighted) removes the chance part of the overcount. The rival-observation part is
  removed by the max over τ already inside Lemma 1.

*E (Kuhn, 300 random teacher/fit pairs).*
* Sound in all cases.
* Tightness ΔNC/bound: median 0.060 (chance-weighted), 0.035 (own-only); maximum 0.34.

**It costs one pass over the rows, which is the training loss itself.** It is 15–30× loose
typically, so it serves as a **drift monitor and amortized certificate** (§4 of the controller
note). It is not a tight gate.

**Further bounds — T (standard, stated for completeness).**
* **Realization-plan error.** At each own depth, ‖X − Y‖_1 ≤ 2 Σ_{I shallower} X(I)·TV_I. Summed
  over depths this gives ≤ 2d·Σ_I X(I) TV_I ≤ 2d·√(d D/2).
* **Rival counterfactual values.** A change of seat j's policy changes each rival CFV by at most
  U·(the plan-weighted TV along j's sequence), which is the same Lemma-1 quantity.
* **Performance-difference certificate.** min(S_pd, S_str) ≤ 2U·(Lemma-1 Ω) ≤ U√(2 d D). The
  Pinsker bound is therefore the loosest member of a monotone hierarchy:

    exact ΔBR ≤ min(S_pd, S_str) ≤ S_str ≤ 2U·Ω (Lemma 1) ≤ U·Σ√(2dD) (Pinsker-dilated).

  *Audit:* each step holds independently of the S_pd/S_str ordering.
  * S_str ≤ max_τ(bonus) ≤ 2UΩ, because span ≤ 2U and the same teacher reach is used.
  * 2UΩ ≤ U√(2dD) by the proof of Theorem 2.
  * The withdrawn ordering S_pd ≤ S_str is not used, because the chain passes through the
    minimum.

**Where realization-weighted projection succeeds and where it must fail (E, exact capacity
optima).**

| instance | own-realization fit: ΔNC | own × chance fit: ΔNC | optimum |
|---|---|---|---|
| W4(a = 1) | **0.000** (optimal) | 0.038 | 0.000 |
| W4(a = 2) | 0.150 | 0.131 | 0.101 |
| W4(a = 3) | 0.300 | 0.263 | 0.150 |
| W4(a = 6) | 0.750 | 0.656 | 0.216 |
| W5 r1 | 0.088 | 0.067 | 0.050 |
| W5 r2 | **0.000** (optimal) | 0.035 | 0.000 |

* **Succeeds:** whenever the capacity-limited compromise is not pinned at an incentive kink.
  Examples are W4(a = 1) and W5 r2, and any instance where the model can fit the teacher on
  positive-own-reach rows. Then D → 0, so by Theorem 2 ΔNC → 0.
* **Must fail (T, constrained Proposition 3.1):**
  1. **Capacity kinks.** No fixed weighting can track an a-dependent kink. Own-realization
     weighting is a fixed weighting.
  2. **Off-path deterrence with learned beliefs.** The *policy* row is supervised (own reach 1),
     but at deployment the network sees learned beliefs at zero-mass public states. The input is
     unsupervised there, which is part 1's Game D. That is a deployment term, not a projection term.
  3. **Neither own-only nor own × chance dominates.** Chance weighting helps at binding kinks
     (W4(a ≥ 2), W5 r1) and hurts where own-only is already optimal (W4(a = 1), W5 r2).

**Default (R).**
* Projection: own-realization-weighted policy KL, mass-weighted belief CE, and (after
  certification) counterfactual-mass-weighted value MSE.
* Strategic correction (constrained fitting or repair, `c5-anytime-fitting.md`) applies only when
  the certified deployment bound stalls above budget. Expected causes are capacity kinks and
  learned-belief deployment.

## Fixtures for `claude/native-adversarial` (specifications)

* **F29 (dilated identity).** On Kuhn and Leduc, both seats, assert the Bregman identity to 1e‑12
  on random **interior** pairs. At boundary policies, assert the limit conventions: 0 for zero-reach
  rows, +∞ for support mismatch at positive reach.
* **F30 (Pinsker-dilated bound).** Assert soundness on random pairs for both D_own and D_c. Pin
  median tightness < 0.1 (a looseness witness).
* **F31 (success and failure).** W4(a = 1) and W5 r2: own-realization fit optimal. W4(a = 3) and
  W5 r1: suboptimal by > 0.03.
* **F32 (weighting geometry).** On W5, assert teacher-weighted forward KL ΔNC < every
  candidate-weighted variant, and that the stop-gradient fixed point differs from the
  full-gradient minimizer.

## Status

| Result | Label |
|---|---|
| CFR average = realization-plan average | T (standard) |
| Theorem 1 (own-realization KL = dilated-entropy Bregman divergence); M- versus I-projection; weights fixed versus differentiated | T, E |
| Common unnormalized representation (belief, policy, value masses) | T |
| Value-head conditioning table | T, E |
| Theorem 2 (Pinsker-dilated bound) | T, E (loose: median 6%) |
| Monotone bound hierarchy | T |
| Success and failure classification | T (failure: constrained Proposition 3.1, part 1), E |
| Default projection objective | R |
