# G5-EQ2 proof addendum — regrets, gauge, information sufficiency, regularization, attainability

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was requested on 2026-12-04 to close the mathematical investigation, and is stacked on #144. #144 and
its corrections are unchanged.

* LSS is authorized as the first exact reference selection convention for L1: unit weights and a least-norm
  realization tie-break.
* LSS is not yet the definitive neural target.

**Fixture.** `research/c_series/g5eq3/g5eq3_gauge.py`, output in `_out.txt`. It is exact, on the LP3 preflop trunk,
which has two decision levels. There are no experiments, optimizer changes or training.

**Labels.** T proved; E exact fixture; H research hypothesis.

**Notation.**
* Σ_T is p's trunk sequences, including ∅, and ρ ∈ ℝ^{Σ_T} is their realization.
* I_T is p's trunk information sets. par(I) is I's parent sequence, and Ia is the sequence extending it by action a.
* The flow constraints are ρ_∅ = 1 and Σ_a ρ_{Ia} = ρ_{par(I)}.
* Frontier values are q_σ(y) = g_σ(y) + Σ_{J ∈ cont-children(σ)} B_J(y), as in #144 §2.1. They are defined for every
  σ ∈ Σ_T, and are zero where nothing is attached.
* V(ρ) = min_y ⟨ρ, q(y)⟩ on ℝ^{Σ_T}.

---

## 1. EQ2″ — frontier values, tangent projection and recursive CFR regrets (T, E)

**Recursive regrets.** For a trunk policy π and a frontier vector q, define bottom-up over I_T:

  Q_I(a) = q_{Ia} + Σ_{I′ ∈ I_T, par(I′) = Ia} V_{I′},  V_I = ⟨π_I, Q_I⟩,  r_I = Q_I − V_I·1.

This is exactly the trunk update input of S1 and #88. Best-response leaves enter through q, and trunk descendants are
aggregated on-policy.

**Lemma A (derivative = regret, including the downstream flow).** Fix y and f(ρ) = ⟨ρ, q⟩. Perturb the behaviour at
one I ∈ I_T by δ with Σδ = 0, keeping every other behaviour fixed. Then

  df = ρ_{par(I)} ⟨δ, r_I⟩.

*Proof.*
1. The perturbation changes ρ_{Ia} by ρ_{par(I)} δ_a.
2. It changes every trunk sequence σ′ below Ia by ρ_{par(I)} δ_a π(σ′ | Ia), the on-policy product from Ia down to σ′.
   This is the downstream flow.
3. Summing q over these changes gives ρ_{par(I)} Σ_a δ_a [q_{Ia} + Σ_{σ′ below Ia} π(σ′ | Ia) q_{σ′}].
4. The bracket equals Q_I(a), by unrolling the recursion. Σδ = 0 lets us replace Q_I by r_I. ∎

*Verified exactly* on the LP3 preflop trunk for both seats: the error is ≤ 3.9e-10, the finite-difference error of the
check.

**Lemma B (gauge).** Let N = span{e_∅} + span{n_I := e_{par(I)} − Σ_a e_{Ia} : I ∈ I_T}. This is the normal space of
the flow constraints. Then:
* (i) ⟨ρ, n⟩ = 0 for every feasible ρ and every n ∈ N with zero e_∅ component;
* (ii) replacing q by q + Σ_I λ_I n_I leaves every regret r_I unchanged, shifts each level V_I by −λ_I, and leaves the
  root value unchanged.

*Proof.* (i) is the flow constraint. For (ii), every Q_I(a) shifts by the same −λ_I. At the parent, +λ_I from
e_{par(I)} cancels −λ_I from V_I. ∎

*Verified exactly* on LP3: the regret change is ≤ 8.9e-16, the root change ≤ 7.2e-16, with level shifts up to 2.0.

**Theorem EQ2″.** Let ρ lie in the relative interior of p's trunk realization polytope, i.e. every trunk behaviour is
strictly positive. Then the map (δ_I)_{I ∈ I_T} ↦ dρ, with Σδ_I = 0, is a linear isomorphism onto the tangent space T
of the polytope. Both sides have dimension Σ_I (|A(I)| − 1), and the map is triangular in sequence order. Hence:
* **(a)** For any y, the vector of recursive regrets (r_I(y))_{I ∈ I_T} is in one-to-one linear correspondence with the
  projection P_T q(y). Equivalently, it is q(y) modulo N.
* **(b)** The regrets are identical for every y ∈ Y*(ρ) iff V restricted to the affine hull of the polytope is
  differentiable at ρ. This holds by Danskin's theorem applied to the directional derivatives of Lemma A.
* **(c)** By Rademacher in the affine hull, (b) holds for almost every ρ in the relative interior, under relative
  Lebesgue measure.

**Qualifications.**
* *Zero-reach trunk information sets* (ρ_{par(I)} = 0). Lemma A gives df = 0. So r_I is not determined by V at all.
  This is the trunk analogue of the off-support boundary types.
* *Boundary of the polytope* (some behaviours are 0 but the reach is positive). Only one-sided directional derivatives
  exist. Uniqueness of r_I then holds only along feasible directions, and the "iff" of (b) becomes one-sided.
* *Trajectory.* As #144 §2.4 shows, equilibrium-seeking trajectories can sit on kinks. There the per-round regrets, and
  hence the ledger, depend on the selection, even though uniqueness holds almost everywhere.

---

## 2. What each use of a continuation value requires (T)

| use | information required | unique across equilibria? | consequence |
|---|---|---|---|
| **local regret update** at I (#88 / S1) | Q_I modulo constants, i.e. r_I | almost everywhere (EQ2″), not at kinks or zero reach | any exact selection gives the same update almost everywhere |
| **recursive propagation** up the trunk | a **gauge-consistent** q: one representative of q(y) + N for a single y. Levels V_I enter the parent's Q | the gauge class is unique almost everywhere; levels are not | mixing frontier coordinates from different equilibria (or independently learned per-coordinate targets) is **not** gauge-consistent in general: coordinate-wise mixtures of q(y₁) and q(y₂) need not differ by an element of N, so regrets change |
| **safe re-solving** (S1-RS, CFR-D gadget) | per-type rival levels V̄_J at **every** rival boundary type (individual, including the within-σ split) | **no** (#144 §2.3: positive-measure non-uniqueness on LD4) | needs **jointly attainable** levels (LSS, or the run's own weighted averages). Under-estimates make the gadget infeasible (E > 0); over-estimates are safe but loose |
| **certification** (G1, G5-D) | exact typed best-response values B_J(y_dep) against the **deployed** rival continuation, plus D and E | computed by evaluation, not learned | never taken from a learned target |

---

## 3. Audit of the regularized-selection theorem (#144 §3.3) at zero-reach boundaries (T)

**3.1 Strong convexity.** Below a boundary type J, the reach-weighted dilated entropy is
ρ_J ψ_J(x̃_J) with x_J = ρ_J x̃_J.
* In **realization** coordinates x_J the Hessian is ρ_J⁻¹ ∇²ψ_J. So strong convexity does *not* degenerate as
  ρ_J → 0; it strengthens.
  * The regularized saddle point is therefore unique in realization space.
  * Its realization depends Lipschitz-continuously on the PBS.
* In **normalized behaviour** coordinates x̃_J the modulus is ρ_J μ_J. That **does** degenerate as ρ_J → 0, so
  Lipschitz continuity of behaviour cannot be read off the realization-space argument.
* The correction: behavioural continuity at zero reach must come from the separate homogeneity argument. Payoff and
  regularizer below J both scale with ρ_J, so the behaviour is the recursive softmax of counterfactual values, and it
  is continuous because those values are (they depend on the rival's realization, which is Lipschitz). #144 §3.3 used
  this argument. Strong convexity alone does not deliver it.

**3.2 Mass normalization of the allowance.**
* At an information set with counterfactual values Q (in counterfactual units, i.e. including chance × rival mass m),
  the softmax with temperature λ has counterfactual regret ≤ λ log |A|. Recursively, a type's counterfactual regret is
  ≤ λ H_J.
* **The allowance λH is in counterfactual (mass-weighted) units.** Per unit mass it is λ H_J / m_J, which is
  **unbounded as m_J → 0**. Low-mass types get near-uniform play.
* Since D and Γ are in counterfactual units, the certificate allowance D_t ≤ λ Σ_p N_{S,p} H_max (#144) stands.
  Strategic quality per unit mass at low-mass types is not controlled.
* **The alternative is joint-mass-normalized regularization** (temperature λ m_K at a rival set K). It gives a uniform
  per-unit-mass allowance λH. But its behaviour is softmax(Q/(λm)) = softmax(Q̂/λ), with Q̂ the per-unit-mass value.
  That is undefined at m = 0, and Q̂ can be direction-dependent as m → 0, just like typed values (#144 §2.5). So it can
  lose continuity at zero opponent mass.
* **Trade-off (T).** Reach-weighted regularization gives continuity with a counterfactual-unit allowance.
  Mass-normalized regularization gives a uniform per-unit allowance but may lose continuity at zero mass. Neither gives
  both.

**3.3 Zero opponent mass.** Counterfactual values → 0, so reach-weighted softmax → uniform, continuously. The typed
value is 0 in counterfactual units, so there is nothing to certify.

---

## 4. Approximate supergradients do not give pointwise gradient or regret accuracy near kinks (T)

Let f be concave with ‖f − V‖_∞ ≤ ε. Then ∂f(ρ) ⊆ ∂_{2ε}V(ρ) (#144). This does **not** bound gradient error
pointwise.

* **Away from kinks.** If V is affine on the ball B(ρ, δ) (V is piecewise linear), every g ∈ ∂_{2ε}V(ρ) satisfies
  ‖g − ∇V(ρ)‖_* ≤ 2ε/δ.
  * *Proof:* V(ρ + h) = V(ρ) + ⟨∇V, h⟩ ≤ V(ρ) + ⟨g, h⟩ + 2ε for all ‖h‖ ≤ δ, so ⟨∇V − g, h⟩ ≤ 2ε. ∎
* **Near a kink** (distance δ ≲ 2ε/Δ, with Δ the gradient jump), the error can be the full jump Δ.
  * *Example:* V = min(ρ₁, ρ₂) and f = ε-softmin, so ‖f − V‖ ≤ ε log 2. At ρ₁ = ρ₂ + δ, ∇f = (σ(−δ/ε), σ(δ/ε)),
    against ∇V = (0, 1). The error is about ½ for δ ≲ ε.
* Regrets are tangent projections of these gradients (EQ2″), so the regret error obeys min(Δ, 2ε/δ) as well.
* With #144's attractor hypothesis H, trajectories concentrate exactly where δ is small. **Uniform value accuracy then
  gives no regret accuracy where it matters.**

---

## 5. When does joint attainability imply D = 0? (T)

Recall D_t = Σ_p max_{π_T} Σ_J π_T(J) [B_J(y_dep) − ℓ_J]⁺, where ℓ are the learning targets and y_dep is the rival's
**deployed** round-t continuation.

**Proposition.** D_t = 0 provided all of the following hold:
1. **Same equilibrium.** ℓ = B(ŷ) with ŷ = y_dep, i.e. the targets are attained by *the deployed* rival continuation.
   Attainability by some other equilibrium y′ is not enough: D = max-plan Σ [B(y_dep) − B(y′)]⁺ can be positive. In CE1,
   (1, 0) against (0, 1) gives D = 1.
2. **Matching leaf semantics.** If ℓ are on-policy values, p's own deployed continuation is the counterfactual-best-
   response completion against ŷ (Lemma R1). If ℓ are best-response leaves B(ŷ), item 1 suffices.
3. **Exactness.** Under floating-point tolerances, D_t ≤ the #142 §A.7 allowance. That includes the δ/ρ_J
   amplification at reached types with small reach, which is *not* weighted down by the reach (#144 §5a.3).
4. **No learned perturbation below the true values.** For learned targets ℓ̂, D_t = max-plan Σ [B(y_dep) − ℓ̂]⁺.
   Attainability of the *exact* vector does not protect against approximation error below it.

**No coordinate mixing.** Each coordinate attained by a different equilibrium violates item 1.

**Converse (T).** If D_t = 0 and p's deployed continuation is a counterfactual best response, then ℓ_J ≥ B_J(y_dep) on
every plan-reachable type.

**For S1-RS** (#144 §5a.4), the analogue concerns the stored V̄ against the re-solved continuation. Joint attainability
of V̄ is exactly gadget feasibility (E = 0, with an exact solve). It holds for the run's own weighted averages under the
CBR hypothesis, and fails at floor-reach types (#143).

---

## 6. Hypothesis H-G — offset invariance and a smaller regret head (H; not established)

**Observation (T).** Lemma B shows that the trunk regret updates (the S1 / #88 learning signal) depend on the frontier
values only modulo the gauge space N. So a model whose only purpose is to drive the trunk regrets needs to output
P_T q, which has Σ_I (|A(I)| − 1) degrees of freedom. It does not need per-boundary-type levels.

**LD4 seat 1 at the balanced-shallow frontier (exact count).**
* There are 224 boundary types, and 144 trunk sequences beyond ∅ (32 trunk information sets, 8 − b₁ actions after a
  first bid b₁).
* The regret-relevant dimension is 144 − 32 = 112.
* The target P_T q is also **unique almost everywhere** (EQ2″), unlike the 224 individual typed values (#144 §2.3).

**Hypothesis.** A "regret head" that predicts P_T q (or Q_I modulo constants per trunk information set) has:
* a well-posed target almost everywhere;
* roughly half the outputs on LD4 seat 1.

**Why it is only a hypothesis.**
* It cannot serve safe re-solving or certification (§2), which need jointly attainable per-type levels.
* It does not remove the kink discontinuities (§4).
* At zero-reach trunk information sets its target is undetermined.
* The output saving is modest: a factor (|A| − 1)/|A| per information set, plus the within-σ aggregation.
* Whether a reduced head improves *learning* (sample efficiency, error at kinks) is an empirical question. It needs an
  authorized L-series experiment.

---

## 7. Status

**Proved and fixture-verified (EQ2″).**
* Lemma A: directional derivative = reach × regret, including the downstream flow.
* Lemma B: gauge invariance of the regrets and of the root value.
* The regrets are unique across equilibria almost everywhere on the relative interior. They are not determined at
  zero-reach trunk information sets, and only one-sidedly at the boundary.

**Settled by this addendum.**
* §2: information requirements, separated by use.
* §3: regularization audited — realization-space strong convexity holds; behavioural continuity comes via
  homogeneity; the λH allowance is in counterfactual units, with a stated trade-off.
* §4: there is no pointwise gradient or regret accuracy near kinks.
* §5: the exact conditions for D = 0.

**Hypothesis.** §6, H-G.

**Closing.** This closes the G5-EQ mathematical investigation, apart from the open items already listed in #144:
LSS continuity beyond EQ3, the choice of w_J, and the attractor hypothesis.
