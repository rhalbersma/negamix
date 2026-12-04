# Mathematical changelog — December 4 manuscript, revision 1

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Files.**
* Baseline: `paper/negamix_december4.tex` (PR #147, `e35df17`). It is unchanged, and so is the November source.
* Revision: `paper/negamix_december4_rev1.tex` and its `.pdf` (32 pages, against 28 for the baseline).
* Build: `pdflatex` twice. There are no new warnings; the one overfull box (10 pt) is inherited from the baseline.

**Sources incorporated.**
* #143 — the L-series G-L0/3d audit.
* #144 — G5-EQ2.
* #146 — the G5-EQ2 proof addendum.

**Superseded.** The decomposition and multiplicity counts of #142.

**Labels.**
* **C** correction of an incorrect statement;
* **N** new proved result;
* **Q** qualification or scoping of an existing claim;
* **E** new or updated empirical statement;
* **P** preserved.

## Abstract

* **N/Q.** Two added sentences:
  * the recursive regrets (the tangent projection of the frontier values) are unique almost everywhere on the
    reachable belief manifold, while individual typed values need not be;
  * the paper specifies a jointly attainable deterministic stateless selection, and the re-solving certificate carries
    explicit D and E terms.

## §8 Exact continuation search (completion, S1, deployment)

**§8.1 Counterfactual completion.**
* **Q.** The threshold allowance (δ₀ + δ₁)/τ + 4Uτ K is now derived:
  * reached-type gap ≤ (δ₀ + δ₁)/ρ_h;
  * realization shift ≤ 2Uτ K;
  * optimum τ* = √((δ₀ + δ₁)/(4UK)).
* **Q.** The allowance is stated in unnormalized counterfactual units. It enters D through a maximum over deviation
  plans and is **not** weighted by the deviating type's own reach, so small positive reach is the worst case (#143).
* **P.** Any threshold remains certifiable because D is evaluated exactly. Exact-zero completion remains the reference.
* *Replaces* the baseline sentence asking for review of the allowance's normalization and applicability.

**§8.2 Changing continuations.** **P**, unchanged (S1 order result; the constant left for review).

**§8.3 Memory-efficient deployment.**
* **C/N.** The S1-RS re-solving certificate is stated with explicit terms:
  W_T NC(deployed) ≤ R₀ + R₁ + Σ_t w_t Γ_t + D_cum + W_T E (new eq. `rsDE`).
  * D_cum is zero only for exact-BR caps, or under the mutual-counterfactual-best-response hypothesis.
  * E is the gain from *independently measured* cap violations.
  * This corrects the regret-only form, which needs hypotheses that fail in floating point.
* **E.** #143: 48/48 full certificates hold. Five theorem-literal runs violate the regret-only form; these are
  hypothesis failures, not counterexamples. On LD4, E = 0.107 with D ≈ 0. A zero reported LP slack hid violations up
  to 3.6e-8.
* **Q.** The table commentary is updated:
  * "zero reported gadget slack" no longer implies exact feasibility;
  * the floor-reach cases are now measured with D and E;
  * the constraint-residual audit is reported, and the adversarial audit is still pending.

## §9 Equilibrium selection (rewritten)

**§9.1 Frontier values.**
* **C.** The baseline's V(ρ) = min_y Σ_h ρ_h B_h(y) omitted terminal payoffs reached through opponent continuation
  actions before the player's next decision (LD4: player 0 can challenge after player 1's trunk bid).
* **Replaced by** frontier values q_σ(y) = g_σ(y) + Σ_{h ∈ C(σ)} B_h(y) and V(ρ) = min_y ⟨ρ, q(y)⟩ on the trunk
  realization. The baseline form is now stated as the special case it is.
* **N.** Theorem 9.1: ∂V(ρ) = conv{q(y) : y ∈ Y*}, with uniqueness iff V is differentiable.
* **Q.** The theorem identifies the **hull, not the attainable set**. A hull point can be unattainable: with ranges
  (0, 0, 1) and B = (max(y, 1 − y), y, c), the point (1, ½, c) is at distance ¼ from the attainable set.

**§9.2 Reachable manifold.**
* **N.** Lemma 9.2: the directional derivative along a behavioural perturbation is ρ_par ⟨δ, r_I⟩, with r_I the
  recursively aggregated regret, downstream flow included. Regrets and the root value are invariant under the
  flow-constraint gauge; levels shift. Verified exactly on the LP3 preflop trunk.
* **N.** Theorem 9.3: regrets are unique across equilibria iff V restricted to the affine hull is differentiable.
  This holds for almost every point of the relative interior.
* **Q.** Regrets are undetermined at zero-reach trunk information sets, and only one-sided on the boundary.
* **E.** Individual LD4 player-1 typed values are non-unique on a positive-measure set of reachable beliefs
  (8e-3 / 4e-3 at random full-support beliefs; exact BR and ε-extrapolation checks), while V is differentiable there.
* **E.** On the S1 trajectory there is at least one genuine kink (stable second differences −1.8e-2 / −1.6e-2).
* **Conjecture.** Equilibrium-seeking trunk dynamics are attracted to kinks.
* **C.** The baseline sentence "a.e. differentiability in an ambient domain does not imply it on the reachable belief
  manifold" is kept in spirit, and now resolved: the ambient statement is irrelevant; the relative statement covers
  exactly the regrets.

**§9.3 Counterexamples and measurement.**
* **P.** The kink example (no continuous selection).
* **N.** The O-EQ1 example: the coordinate minima (0, 0, c) are unattainable and **outside the hull**, and as targets
  they force D ≥ 1.
* **E.** The natural-game reached witness from #143 (KP3, uniform root): coordinate minima (−1/3, −1/9, 7/18) against
  the selected (−1/3, 0, 7/18), joint gap 0.111. It persists off the symmetric point.
* **N.** The limit from positive reach is direction-dependent: along e_h it converges to min_{Y*} B_h; along
  (1, −2, 0) at ρ₀ = (0, 1, 1) the limit is 1.
* **C (supersedes #142 counts).** #142's multiplicity counts were measured on the ε-relaxed equilibrium set. The
  maxima (≈ 0.11) are genuine, but the counts are inflated (35 / 25 / 13 at ε = 1e-7 / 1e-9 / 1e-11).
* **Q.** Most reached-type multiplicity is the structural within-sequence split, which is invisible to regrets. The
  baseline's "87–89 % belief-induced" concerns individual typed values, not the regret-relevant projection.

**§9.4 Information requirements.** **N**, table:
* local update: r_I;
* recursive propagation: a gauge-consistent q from a single equilibrium; coordinate mixing corrupts regrets;
* safe re-solving: jointly attainable per-type levels;
* certification: exact evaluation with D and E.

**Proposition 9.4 (D = 0).** **N.** Conditions:
1. the targets are attained by the **deployed** continuation, not merely by some equilibrium;
2. matching leaf semantics;
3. errors within the allowance;
4. no learned under-estimates.

**§9.5 LSS.**
* **N.** Definition: unit weights on off-support epigraph variables, then a least-norm tie-break, then completion.
* Properties: exact, deterministic, stateless, jointly attainable (D = 0), Pareto-safe off support, regret-consistent
  almost everywhere, discontinuous at kinks.
* Compared with an arbitrary LP vertex, coordinate minima and proximal selection.
* **Q.** LSS is the first exact reference convention. It is not yet the definitive neural target.
* *Replaces* the baseline's "a jointly feasible stateless selection … open research questions".

**§9.6 Approximation.**
* **N.** The jump lower bound (from the baseline, retained).
* **N.** For concave approximators, ∂f ⊆ ∂_{2ε}V. The gradient and regret error is ≤ 2ε/δ when V is affine on a
  δ-ball, and can be the full jump within about 2ε/Δ of a kink. There is no pointwise accuracy near kinks.
* **Q (regularization audit).** Reach-weighted dilated entropy has strong convexity in realization coordinates that
  strengthens as reach falls; in behaviour coordinates it degenerates. Continuity comes from homogeneity.
  * The allowance λH_h is in counterfactual units, so per unit mass it is λH_h/M_h, which is unbounded.
  * Mass-normalized temperature gives a uniform per-unit allowance but can lose continuity at zero opponent mass.
  * Regularization is admissible only as a charged approximation.
* **Hypothesis.** A regret-projection head: 112 vs 224 outputs for LD4 player 1, with an a.e.-unique target. Not
  established.

**Table `tab:eqnew`.** **P**, values unchanged. One note added: LSS has not been run as a trajectory arm.

## §13 L-series

* **E/Q.** After the target-selection gate, the following was added:
  * LSS is the reference convention, but not yet the neural target;
  * #143 realizability 72/72 KP3 and 102/104 LD4, the 2 exceptions being in the δ/ρ regime;
  * joint-minimum gaps 6/61 and 21/74, used as a diagnostic only;
  * conditional targets B_h/M_h are well defined only relative to a fixed selection convention.

## Appendix B (review ledger)

* **Q.** The intro sentence now records the incorporation of PRs 143, 144 and 146 and the supersession of #142.
* **C.** Row 142: decomposition and counts superseded by 144.
* **N.** New rows: 143 (witness, gaps, realizability, D/E audit) and 144/146 (frontier decomposition, hull vs
  attainable, regret uniqueness, gauge, information requirements, regularization, D = 0, LSS). The remaining
  obligations are listed: LSS continuity, weights, the attractor conjecture, the regret head.

## Unchanged (P)

* §§1–7 and §§10–12: the kernel, ledgers, PDCFR+ lemmas, thresholds, error decomposition, controller, play
  contracts, memory and experiments.
* Appendix A, the bibliography, and all tables other than the §8.3 commentary.
