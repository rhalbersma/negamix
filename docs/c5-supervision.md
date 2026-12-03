<!-- SPDX-License-Identifier: BSL-1.0 -->
# Conditioning-aware neural supervision: target stability, optimizer stability, deployment exploitability

This note is mathematical research on #95, triggered by Codex's LD6 target-sensitivity trace at
`abeadc66` (α = 1/4096):
* mean policy-target TV ≈ 0.064 and worst ≈ 0.99, at rows with own reach 7.6e‑9 to 8e‑8;
* worst conditional posterior TV ≈ 0.998;
* mass-weighted posterior TV < 4e‑6;
* support masks unchanged;
* post-fit deployment exploitability 51/16 milli-native under both Played and Shadow.

**Scope.**
* No production recipe changes and no calibration.
* Empirical target-head ablations are Codex's. Gap-aware *fitting* experiments are Claude Code's.
  This note supplies definitions, theorems, counterexamples and exact fixtures only.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_supervision.py` (about 3 s). Output is in
`c5_supervision_out.txt`.

## Audit qualifications (added after `9514ec5`)

These qualify statements below. Where a statement and a qualification differ, the qualification
governs.

1. **Gradient stability (Theorem 2.1, item 2) assumes fixed inputs and bounded Jacobians (S1).**
   * Input changes add L_x‖δN‖_1 when there is no activation flip; flips add jump terms
     (`c5-adam-sensitivity.md` §2).
   * Gradient stability **does not transfer to Adam** on coordinates fed only by low-mass rows:
     Adam's per-coordinate normalization undoes mass weighting there until M·|γ| ≲ ε
     (`c5-adam-sensitivity.md` Proposition 2.1, E: deployed |Δp| = 0.16 at M = 1e‑8).
2. **"Unnormalized targets are 1-Lipschitz" (Lemma 1.1) refers to a specified metric:** ℓ1 on the
   unnormalized numerators N(I, ·), meaning realization-average numerators or reach-weighted
   posterior masses.
   * Continuity in the *teacher state* holds because these numerators are linear in the teacher's
     iterates and reach.
   * It is not a statement about the regret accumulators R, which enter the targets only through
     the iterates.
3. **Counterexample 4.3 concerns converged optimization.**
   * After a fixed finite number of smooth updates (ε > 0, no flips), the fitted parameters are a
     continuous function of the targets (`c5-adam-sensitivity.md` Theorem 1.1).
   * The double well shows discontinuity of the *limit*.
   * Under Adam the finite-step response at a symmetric point is O(ηK), with no exponential phase
     (Proposition 2.5 there).
4. **Margin-filtered training weights (§3) and the margin-aware certificate S_str (§5) are different
   mathematical objects.**
   * The former is a heuristic choice of loss weights.
   * The latter is a sound bound on ΔNC.
   * The §3 optimum of "strategic (cap-filtered)" on W4 was a coincidence: it is optimal only at
     a = 3 of the W4(a) family (`c5-constrained-supervision.md` Proposition 3.1).
   * The §5 statement "S_str equals ΔNC on W4" does not generalize: on nested W5 it is loose by up
     to 0.9. The tighter certificate S_pd is in `c5-constrained-supervision.md` §1.
5. **LD6's shared-parameter explanation (§4) is an empirical hypothesis, not a result.**
   * There are now two candidate channels: uniform-per-row supervision (§2), and Adam's
     exclusive-coordinate and CReLU-saturation channel (`c5-adam-sensitivity.md` Propositions 2.1
     and 2.2), which survives mass weighting.
   * Codex's target-head factorial decides between them.

## 0. Three different stabilities

Supervision failures are often blamed on "the network". The chain has three links, and each has its
own constants and assumptions:

| Link | Input → output | Governed by | Section |
|---|---|---|---|
| Target stability | teacher state → supervision target | target construction (normalized or not) and its weighting | §1, §2 |
| Optimizer stability | target → fitted parameters | loss, model class, optimizer, conditioning | §4 |
| Deployment exploitability | fitted policy → NashConv | the game: reach, incentive margins | §3, §5 |

**Standing assumptions.**
* **(S1)** A shared model with logits z_I = f_θ(I) per row I and Jacobian bound ‖∂z_I/∂θ‖ ≤ G_Φ.
* **(S2)** Payoffs lie in [−U, U].
* **(S3)** NashConv is measured exactly. No assumption is made that the optimizer reaches a global
  minimum, or that small training loss implies small exploitability. Both are false in general
  (§3, §4).

## 1. Target stability: normalized versus unnormalized targets

Let N(I, ·) ≥ 0 be an unnormalized target at row I: a realization-weighted average numerator, or
a reach-weighted posterior. Its mass is M_I = ‖N(I, ·)‖_1, and the normalized conditional target
is p_I = N_I / M_I.

**Lemma 1.1 (inverse-mass sensitivity) — T, E.**

  TV(p_I, p′_I) ≤ ‖N′_I − N_I‖_1 / max(M_I, M′_I),

and the bound is tight up to a factor → 1.

*Proof.* ‖N/M − N′/M′‖_1 ≤ ‖N − N′‖_1/M + ‖N′‖_1·|1/M − 1/M′| ≤ 2‖δN‖_1/M. Exchange the roles of
N and N′ to get the same bound with M′. ∎

*E.*
* Across 2000 random cases the ratio is ≤ 0.985.
* LD6 shape: own reach 7.6e‑9 with ‖δN‖_1 = 1.5e‑8 gives conditional TV 0.987.

*Consequences.*
* Unnormalized targets are 1-Lipschitz in the teacher state.
* Normalized conditional targets (policies, posteriors, normalized values) are degree-0, with
  Lipschitz constant 1/M. This is C5 part 2's continuity classes (d) and (e): the LD6 numbers are
  the predicted instance, not an anomaly.
* The mass-weighted TV (< 4e‑6) and the worst-row TV (≈ 0.99) are the two sides of Lemma 1.1.

## 2. Proper scoring rules with mass weighting

**Theorem 2.1 (mass weighting linearizes every proper scoring rule) — T.**
* Every proper scoring rule for a categorical target is affine in the target distribution:
  S(p, q) = Σ_a p(a)·s(a, q).
* Hence the mass-weighted loss M_I·S(p_I, q_I) = Σ_a N_I(a)·s(a, q_I) is **linear in the
  unnormalized numerator**.

Consequently:
1. For log loss, Σ_I M_I·CE(p_I, q_I) = −Σ_{I,a} N(I,a) log q(I,a). This is the
   **sequence-form KL** between the target and model realization plans, up to a constant. By the
   chain rule, KL(P^seq ‖ Q^seq) = Σ_I π^P(I)·KL(p_I ‖ q_I) when N is the target's own-reach
   realization. It is strictly proper for the realization plan on rows of positive mass.
2. **Gradient Lipschitz in N:** ∇_θ = Σ_I (∂z_I/∂θ)ᵀ (M_I q_I − N_I), so
   ‖δ∇‖ ≤ 2 G_Φ ‖δN‖_1, **with no 1/M factor**. Brier and other rules are analogous, with their
   own score-gradient bounds.
3. **Uniform conditional supervision** (weight 1 per row) gives ‖δ∇‖ ≤ G_Φ Σ_I ‖δp_I‖_1. A single
   row of negligible mass can contribute 2·G_Φ (Lemma 1.1).

*E (shared linear-softmax model, 40 rows; one row of mass 7.6e‑9 perturbed to conditional TV 0.63).*
* Uniform conditional CE: ‖δ∇‖ = 1.86, against ‖∇‖ = 11.6.
* Realization CE: ‖δ∇‖ = 1.4e‑8, within the bound 9.4e‑8.

*So yes:* mass-aware proper scoring removes inverse-mass sensitivity **at the target and gradient
level**. The price is that rows whose target mass vanishes receive no supervision. Their deployed
policy is whatever the shared model extrapolates, and §3 shows that this can be strategically
decisive.

## 3. Why reach weighting alone cannot guarantee strategic quality

Changing seat i's policy changes NashConv only through the rival's best response, BR_{−i}(σ_i).
Lemma 1 of C5 part 1, with per-row payoff spans, bounds that change:

  BR_{−i}(σ′_i) − BR_{−i}(σ_i) ≤ max_τ Σ_I π_c(I) · π^τ_{−i}(I) · π_i^σ(I) · span_I · TV_I .   (★)

The rival factor is the **exploiter's** reach, maximized over τ, not the on-policy reach. Each
common weighting replaces it with something else:

| Weighting | Row weight | Failure mode | Proof device |
|---|---|---|---|
| uniform conditional | 1 | inverse-mass instability (Lemma 1.1); wastes shared capacity on negligible rows | §1 |
| on-policy reach | π_c π_i π_{−i}^σ | zero weight on deterrence rows the rival avoids *because* of the current policy | part 1, Game D |
| counterfactual | π_c π_{−i}^σ | also zero at deterrence rows; drops own reach, so reintroduces inverse-mass instability | Lemma 1.1 |
| own-gap or advantage | reach × own action gap | zero at mixed rows (own indifference), where every deviation is exploitable by the *rival* | zero-sum: own regret ≠ rival gain |
| exploiter best-response reach (to the fit) | π_c π_i π^{BR(fit)}_{−i} | circular and discontinuous: the weight depends on the fit through an argmax | W4: no fixed point |
| rival-agnostic (★ with max_τ ≤ 1) | π_c π_i | **sound** as a bound; may spend shared capacity on rows no exploiter can profitably reach | W4 row D |
| strategic (cap-filtered) | π_c π_i, dropping rows whose maximal effect cannot exceed the rival's entry margin | sound; uses `c5-followups.md` Proposition 2.2 | W4 |

**Theorem 3.1 (on-policy and counterfactual reach weighting are strategically blind) — T, E.**
For every ε > 0 there is a game, and a fit with **zero** on-policy-reach-weighted (or
counterfactual-weighted) loss on every row of positive weight, whose NashConv exceeds the teacher's
by a constant.

*Proof.*
* Take the deterrence row: the rival's on-policy reach is 0 there, so its weight is 0, and any
  policy at the row has zero weighted loss.
* A policy below the deterrence threshold makes entry profitable. That gives part 1's Game D, or
  W4 row B (ΔNC = 0.3). ∎

**Fixture W4 (E).** A single shared Bernoulli parameter p ties four rows of seat 0. The fit is the
closed-form weighted-CE minimizer, p = Σ m t / Σ m.

| Row | Description | Chance | Own reach | Rival on-policy reach | Target |
|---|---|---|---|---|---|
| A | mixed matching-pennies row | .3 | 1 | 1 | ½ |
| B | deterrence: rival Out/In, In pays the rival 3 − 4p | .3 | 1 | 0 | 1 |
| C | tiny own mass ε = 1e‑6, no rival | .2 | ε | — | t_C ∈ {1, 0.01} |
| D | dominated entry: the rival loses ≥ 1 whatever p | .2 | 1 | 0 | 0 |

ΔNC(p) = 0.3·|2p − 1| + 0.3·[3 − 4p]_+, minimized at p = 0.75 with ΔNC = 0.15 (the capacity
limit). Here t_C is the target at row C, and flipping it from 1 to 0.01 is the tiny-mass target
change.

| weighting | p (t_C = 1) | ΔNC | p (t_C = 0.01) | ΔNC | target-stable? |
|---|---|---|---|---|---|
| uniform | 0.625 | 0.225 | 0.378 | 0.521 | no |
| on-policy reach | 0.500 | 0.300 | 0.500 | 0.300 | yes, deterrence-blind |
| counterfactual | 0.700 | 0.180 | 0.304 | 0.653 | no |
| own-gap × reach | 1.000 | 0.300 | 0.010 | 1.182 | no |
| rival-agnostic (★) | 0.5625 | 0.2625 | 0.5625 | 0.2625 | yes |
| strategic (cap-filtered) | 0.750 | 0.150 | 0.750 | 0.150 | yes, optimal here |

*Reading.*
* Row C's target change (absolute size 1e‑6) moves the uniform, counterfactual and own-gap fits by
  O(1). That is target instability transmitted through **shared** parameters.
* On-policy weighting is stable but blind to deterrence.
* Rival-agnostic weighting is stable and sees B, but is distracted by D.
* The cap-filtered weights are stable and hit the capacity-limited optimum. That last fact is a
  coincidence of this fixture (C): no fixed per-row weighting of a proper scoring rule is
  NashConv-optimal in general under capacity limits, because ΔNC has kinks at incentive margins and
  a weighted mean does not.

**Is best-response reach weighting better? — T (negative) and R.**
* *Exploiter-BR reach to the fit* is the right quantity in (★), but it is a discontinuous function
  of the fit. In W4, row B is weighted iff p < 0.75, so the weighted fit maps p < 0.75 to 0.75 and
  p ≥ 0.75 to 0.5, and has **no fixed point**.
* *BR reach to the teacher* is fixed, but misses exactly the entries that the fit's errors create
  (Game D).
* The sound, continuous alternative is the max over τ in (★): rival-agnostic weights π_c π_i,
  tightened by trunk incentive caps (rows whose largest possible effect stays below the rival's
  entry margin need no supervision).
* Gap-*aware* supervision should use gaps of the **rival's** incentives (margins), not seat i's own
  action gaps (R; the experiments are Claude Code's).

## 4. Optimizer stability: when a small target change gives a small update

**Proposition 4.1 (one step) — T.** For any differentiable loss, a gradient step's parameter
perturbation is η‖δ∇‖. By §2, ‖δ∇‖ ≤ 2 G_Φ ‖δN‖_1 for mass-weighted proper scores, and
≤ G_Φ Σ_I ‖δp_I‖_1 for uniform conditional ones.

**Proposition 4.2 (fitted parameters, strongly convex case) — T, E.**
* *Hypothesis.* The regularized loss L(θ; N) is μ-strongly convex and H-smooth in θ on a region
  containing both minimizers, and gradient descent uses step η ≤ 1/H.
* *Claim.* ‖θ*(N′) − θ*(N)‖ ≤ ‖δ∇(θ*)‖/μ. The GD trajectories from a common start stay within
  the same bound at every step (contraction).
* *E (linear-softmax, L2 with μ ≥ 0.05):* ‖δθ*‖ = 0.195 ≤ 2.03.

**Counterexample 4.3 (nonconvex: an arbitrarily small target change, an O(1) parameter jump) — T, E.**
* Take L(θ) = (θ² − 1)² + 0.1·(p − ½)·θ with gradient descent from θ = 0.
* Targets p = 0.499 and p = 0.501 give θ* = +1 and θ* = −1. A shared row with logit 3θ then moves
  from policy 0.953 to 0.047.
* No Lipschitz bound from target to parameters can therefore hold without a local-convexity or
  basin assumption. Neural optimization is not assumed globally stable here.

**Proposition 4.4 (parameters to deployed policy to exploitability) — T.**
* A logit perturbation Δ = ‖δz_I‖_∞ ≤ G_Φ‖δθ‖ changes the row policy by
  TV ≤ (e^{2Δ} − 1)/2.
* Inserting this into (★), or into the margin-aware metric of §5, gives a deployment bound.
* The full chain is: δN (target) → ‖δ∇‖ (§2) → ‖δθ‖ (Proposition 4.2, *if* its hypotheses hold) →
  TV_I at **all** rows (shared model) → ΔNC (★).
* Each link has its own assumption, and only the first and last are assumption-free.

**Reading of the LD6 trace (C, hypothesis only).**
* The rows whose conditional targets flip have own reach of about 1e‑8, so their *direct*
  contribution to (★) is negligible.
* A 51 milli-native deployment effect therefore has to come through the optimizer channel: uniform
  per-row supervision turns O(1) conditional changes into O(1) gradient changes (§2), and shared
  parameters carry them to strategically weighted rows.
* This is consistent with Played ≈ Shadow, since the targets are the same in both. It is **not**
  proved. The discriminating measurement (post-fit TV at high-weight rows under row-masked or
  mass-weighted targets) is Codex's ablation.

## 5. A strategically weighted target metric for automatic fit admission

**Definition.** For a fitted policy σ′ against the teacher σ, and each rival entry region K with
margin μ_K (from one trunk pass, `c5-followups.md` §2), let

  S_str(σ′; σ) := V_rival(U + δ) − V_rival(U),   δ_I := π_c(I) π_i^σ(I) span_I TV(σ_I, σ′_I),

computed by the incremental max–sum pass of Proposition 2.1 with δ entering at each row's
position. For disjoint single-entry regions this reduces to
Σ_K [Σ_{I∈K} δ_I − μ_K]_+, summed over both seats' fits.

**Theorem 5.1 (sound admission) — T (proof sketch), E.** NC(σ′) ≤ NC(σ) + S_str(σ′; σ).

*Proof.*
* By (★), per-row coupling bounds the increase of the rival's value at each row by δ_I, for any
  rival continuation.
* The rival's best response is the max–sum over its tree (Proposition 2.2). Monotonicity in leaf
  values gives the bound, and the margins μ_K are exactly the slack before the rival switches. ∎

*Variants and E.*

| Metric | Formula | Property | E |
|---|---|---|---|
| Lemma-1 (2U) | 2U Σ_I π_c π_i TV | sound, loosest | W4 ratio ≥ 5; Kuhn: 0 violations in 150 pairs, Ω/S median 0.90 |
| span-weighted | Σ π_c π_i span_I TV_I | sound, no margins | — |
| margin-aware S_str | as defined | sound | **equal to exact ΔNC** on W4 at all 201 values of p (to 3e‑16) |

**Admission rule (R, complementary to the proposal ledger).** Accept a fit iff
S_str(fit; teacher) ≤ ε_fit; otherwise keep the previous deployed network. In Phase E, where the
fit becomes the next proposal, the same TV field also bounds the proposal's insertion terms
(`c5-alternation-played.md` §1).
* The **proposal ledger** controls the optimizer's regret.
* **Fit admission** controls deployment exploitability.
* They are separate certificates and need separate budgets.

**What the metric buys over an exact best-response gate.** Both cost one traversal. The metric is
looser in general but:
1. it is **row-attributable**: it says which rows to repair;
2. it composes with certified caps (regions not revisited, `c5-followups.md` §3);
3. it is differentiable away from the margin kinks.

A regularizer built on it is Claude Code's territory, and is not proposed here.

**Limits — C.**
* S_str uses the teacher's own reach. A fit that *raises* own reach into a previously unreached row
  is still covered, because (★) is a coupling bound.
* Margins computed at the teacher are valid only while the rival's trunk is unchanged
  (`c5-followups.md` Proposition 2.6).
* Low-mass rows enter S_str with weight ≈ own reach, so S_str certifies them **directly**. It does
  not certify the optimizer channel: a tiny-mass target change can still move high-weight rows
  through shared parameters. That is a fit-to-fit effect, which S_str detects after the fit but
  cannot prevent before it.

## 6. Fixtures for `claude/native-adversarial` (specifications only)

* **F5 (W4).** Four rows tied by one parameter; six weightings. Assert:
  * the ΔNC table above to 1e‑12;
  * the instability of uniform, counterfactual and own-gap weighting under t_C: 1 → 0.01;
  * margin-aware S_str = ΔNC for all p, and every metric ≥ ΔNC.
* **F6 (gradient).** Linear-softmax shared model; one row of mass 7.6e‑9. Assert that the uniform
  CE gradient perturbation is O(1), and that the realization CE perturbation is
  ≤ 2G_Φ‖δN‖_1.
* **F7 (double well).** Assert that a target change of ±1e‑3 selects θ* = ±1. This pins the
  negative result that no global optimizer-stability bound holds.

## 7. Status

| Result | Label |
|---|---|
| Lemma 1.1 (inverse-mass sensitivity, tight) | T, E |
| Theorem 2.1 (mass-weighted proper scores are linear in N; gradient Lipschitz in N) | T, E |
| Theorem 3.1 (on-policy and counterfactual weighting strategically blind) | T, E |
| BR-reach weighting has no fixed point in general (W4) | T, E |
| No fixed per-row weighting is NashConv-optimal under capacity limits | C |
| Propositions 4.1, 4.2, 4.4; Counterexample 4.3 | T, E |
| LD6: deployment effect via the optimizer channel | C (hypothesis; Codex's ablation decides) |
| Theorem 5.1 (margin-aware admission metric is sound) | T (sketch), E |
