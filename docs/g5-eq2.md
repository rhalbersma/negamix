# G5-EQ2 — selection theory: attainability, reachability, neural targets and a convention for L1

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #142. #142 and all earlier controls are unchanged.

* It is a focused mathematical follow-up.
* Its fixtures are minimal exact games plus small exact LP checks at a few fixed LD4 PBS. There is no experimental
  sweep, no training, no selective schedule and no optimizer change.
* Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.
* The conclusions for Claude Code's L-series (#140) are in §6. A summary was posted on #140.

**Fixtures** (all in `research/c_series/g5eq2/`; each `.py` has a matching `_out.txt`):

| file | content |
|---|---|
| `g5eq2_fixtures.py` | CE3 (O-EQ1), CE4 (hull vs attainable set), CE5 (direction-dependent limit), CE1 regularized, CE1 jump |
| `g5eq2_tieclasses.py`, `g5eq2_random_pbs.py` | tie-class and random-PBS spreads (exploratory) |
| `g5eq2_tolerance.py`, `g5eq2_exact_br.py`, `g5eq2_sharpness.py` | relaxation audit (`g5eq2_sharpness.py` also writes `.json`) |
| `g5eq2_frontier.py`, `g5eq2_kink.py`, `g5eq2_kink_pairs.py` | corrected decomposition and exact kink tests |

**Labels.** T proved; E exact measurement; H hypothesis; A audit finding (a correction of #142).

---

## 1. O-EQ1 is resolved: coordinate-wise safe minima need not be jointly attainable (T, E)

**CE3.** Seat p has three types with own ranges ρ = (0, 0, 1). The completed typed values are
B(y) = (y, 1 − y, c) for y ∈ [0, 1], with c constant.

* V(ρ) = min_y c = c, so Y* = [0, 1].
* The coordinate-wise minima over Y* are (0, 0, c).
* But B_1 + B_2 ≡ 1 on Y*, so no equilibrium attains (0, 0, c). Its sup-norm distance to the attainable set
  T = {(y, 1 − y, c)} is 1/2.
* (0, 0, c) is not even in conv T = ∂V(ρ). It is not a supergradient.

**Certification cost (E).** Used as learning targets, the minima force D ≥ 1 per unit mass against *every* deployed
equilibrium, because some trunk plan reaches both J₁ and J₂. The jointly attainable selection y = ½ (§4) gives D = 0.

**Natural-game reached-type witness (E, #143).** The L-series KP3 fixture (#143, head `1f7a345`,
`results/l-series/g-l0-3d/kink_fixtures.json`, checked here) gives a natural-game counterpart in which **all three
types are reached**.
* At the uniform root, seat 1's selected vector is (−1/3, 0, 7/18). The per-type minima over the exact equilibrium
  set are (−1/3, −1/9, 7/18).
* The joint gap is 0.1111 counterfactual units, i.e. 1/27 per unit rival mass. Seat 0's gap of 3e-9 is LP
  tolerance.
* The same gap persists when seat 0's J reach is moved to 0.5, so it is not an artefact of the symmetric point.
* So joint non-attainability also occurs for *reached* coordinates. The cause is a kink of V, as in CE1. CE3's
  off-support mechanism is a different one.

**This establishes O-EQ1 negatively.** The game is realizable as an extensive form: types are dealt by chance, p's
trunk chooses whether to enter each type, and the rival is uninformed.

## 2. Audit of EQ1–EQ3 (#142)

### 2.1 Correction (A): the decomposition in #142 §A.1 is incomplete

#142 wrote max_x u_p(x, y) = c + Σ_J ρ_J B_J(y), with c the payoffs at trunk terminals. That is false whenever **the
rival acts in its continuation before p's next decision**. Terminals then follow a p trunk sequence σ without passing
through any boundary type of p. LD4 seat 1 is such a case: seat 0 can call immediately after seat 1's trunk bid.

**Corrected decomposition (T).** For every p trunk sequence σ, define the frontier-sequence value

  q_σ(y) = g_σ(y) + Σ_{J ∈ children(σ)} B_J(y),

where g_σ(y) is the payoff of terminals whose p-sequence is σ; it is linear in y and may involve rival continuation
actions. Then

  max_x u_p(x, y) = Σ_σ ρ_σ q_σ(y),

with ρ = p's trunk realization. Define V(ρ) = min_y Σ_σ ρ_σ q_σ(y), which is concave in ρ.

**EQ1′.**
* conv{q(y) : y ∈ Y*(ρ)} = ∂V(ρ).
* The vector q is unique across equilibria iff V is differentiable at ρ.
* *Proof:* Danskin, as before. ∎
* #142's EQ1 is the special case in which each frontier sequence has exactly one boundary child and g_σ does not depend
  on y. Then q_σ = B_J + constant.

**Exact check (E).**
* At a random LD4 PBS, moving reachable probability changes the exact objective identically at two equilibria.
  Meanwhile the boundary-only class sums at those equilibria differ by 3.9e-3 (reproduced in
  `g5eq2_kink_pairs.py`).
* Including g_σ reduces the non-unique within-information-set differences:
  * from 16 to 4 (seed 0) and from 32 to 3 (seed 1);
  * on the trajectory, from 17 to 1 (t = 40) and from 36 to 17 (t = 160).
* The residual cases are settled by the exact kink test in §2.3.

### 2.2 Attainable typed set vs convex hull (T, E)

**EQ1 identifies conv T, not T.** T = {q(y) or B(y) : y ∈ Y*} itself need not be convex.

* Coordinates with **positive own reach** are linear in y on Y*. By interchangeability, a best response is
  counterfactually optimal on its support. So their projection of T is convex.
* Coordinates with **zero own reach** are only convex functions of y, so T can be a curved set.

**CE4.** ρ = (0, 0, 1). J₁ has a real decision with payoffs y or 1 − y, so B₁ = max(y, 1 − y). J₂ is a dummy with
B₂ = y, and B₃ = c.
* (1, 0, c) and (1, 1, c) are attainable.
* Their midpoint (1, ½, c) lies in conv T = ∂V but at distance 1/4 from T.

**Rule.** A target taken from ∂V(ρ), for example a gradient of a learned value, may be **unattainable** by any
equilibrium. Certification then pays D > 0. Only selections from T are D-free.

### 2.3 Almost-everywhere uniqueness on the reachable PBS manifold (T, E)

#142's "unique almost everywhere" refers to Lebesgue measure on ℝ^{∂_p}. **Reachable PBS form a null set there**, for
three reasons:

* *Ties.* All children of one p trunk sequence share the same own reach.
* *Behavioural simplices.* Within one trunk information set, the realizations of its sequences sum to the set's reach.
* *Pinned reach.* Some trunk information sets have reach fixed at 1.

The reachable set is p's trunk sequence-form polytope. Its tangent space is cut out by the flow constraints.

**Theorem EQ2′ (T).** On the relative interior of the reachable polytope, V is differentiable along every tangent
direction for almost every reachable PBS (relative Lebesgue measure). The quantities determined there are exactly the
projections of q onto the tangent space: the within-information-set differences

  q_{σa} − q_{σb}, for a, b actions of one trunk information set,

including their aggregation up the trunk. These are **the trunk's instantaneous counterfactual regrets**, the only
quantity S1 / #88 consumes.

**Not determined by any reachable variation:**
* the per-information-set level (the normal space of the flow constraints);
* the split of q_σ between g_σ and the individual boundary typed values B_J of its class.

These can be non-unique on a **positive-measure** set of reachable PBS.

**Exact LD4 evidence (E).**
* **Individual typed values.** At random full-support reachable PBS, seat 1's individual typed values are genuinely
  non-unique: 8.0e-3 (seed 0) and 4.0e-3 (seed 1).
  * The spread survives ε → 0 extrapolation (`g5eq2_sharpness_out.txt`).
  * It is confirmed by exact best-response evaluation at both extreme equilibria (`g5eq2_exact_br_out.txt`).
* **No kinks at random PBS.** V is differentiable along every tested reachable direction there: the exact second
  difference is 0 at h = 10⁻³ times the probability (`g5eq2_kink_out.txt`, `g5eq2_kink_pairs_out.txt`).
* **Seat 0** (rival trunk between its sequences and its boundary types; no rival-continuation terminals): unique to
  ≤ 3.3e-7 everywhere tested.

### 2.4 Does LD4's endogenous mass confine reachable ranges to non-differentiable regions? (T, E, H)

* **Structurally, yes for individual typed values; no for the regret-relevant quantities (T).**
  * Seat 1's boundary types are separated by seat 0's *continuation* bid, and seat 0 can call before seat 1 acts.
  * So the individual B_J and the g_σ / B_J split are never probed by reachable variation. They are non-unique on a
    positive-measure set of reachable PBS.
  * The within-information-set differences of q_σ are unique almost everywhere (EQ2′).
* **On the S1 trajectory, V itself sits on kinks along reachable directions (E).**
  * At t = 160, 17 within-information-set q differences are non-unique. 8 were inspected with exact second
    differences:
    * one is stable (−1.8e-2 at h = 10⁻² and −1.6e-2 at 10⁻³ times the probability), a genuine kink;
    * one decays (−1.6e-2 → −2.6e-3);
    * six vanish at the smaller step.
  * So there is at least one genuine kink in a reachable direction.
  * Random PBS show none: seed 1 has a kink within 10⁻² times the probability but not at the point itself.
* **(H) Equilibrium-seeking trunk dynamics are attracted to kinks.** At a full-game equilibrium the rival typically
  mixes in its continuation. That requires indifference, which places p's ranges on a non-differentiability set of
  V. Measured, not proved.

### 2.5 Directional limits for off-support coordinates (T, E)

#142 stated that min_{Y*} B_J is "the limit from the positive-reach side". The precise statement:

* **Along the ray** ρ + εe_J with all other coordinates fixed, every equilibrium selection y_ε satisfies
  B_J(y_ε) ≤ min_{Y*(ρ)} B_J =: m, and B_J(y_ε) → m.
* *Proof:*
  1. Let ȳ attain m. Optimality of y_ε gives ε B_J(y_ε) ≤ ε m + [V(ρ) − ⟨ρ, q(y_ε)⟩] ≤ ε m.
  2. Every limit point of y_ε lies in Y*(ρ), so B_J ≥ m there. Continuity then gives convergence. ∎
* **Along other directions the limit can be any value in [min, max]. CE5:** ρ₀ = (0, 1, 1) and B = (y, y, 1 − y).
  * Along e₁, B₁ → 0.
  * Along (1, −2, 0), B₁ → 1. The fixture holds for ε = 10⁻², 10⁻³ and 10⁻⁴.
* **Reachability.** e_J is reachable only if J's own reach can vary independently. For tied or pinned coordinates the
  "positive-reach side" is undefined, and the canonical value then has to be chosen by convention (§4).

### 2.6 Continuity (EQ3, restated on the reachable set) (T)

**EQ3(i) (deterministic selection exists) is unchanged.**

**EQ3(ii) (no continuous selection in general) is unchanged.** CE1 lies inside the reachable set.

**EQ3(iii) is restated on a relatively open set U of reachable PBS.**
* A selection continuous on U forces the projection of the selected q onto the tangent space to equal ∇(V|_U) on a
  dense set. Continuity then requires V|_U to be C¹ (Rockafellar, Thm 25.6, applied in the affine hull).
* The normal components (per-information-set levels and within-class splits) are not constrained by V|_U. Whether a
  continuous selection of them exists depends on lower hemicontinuity of Y*, which fails in general.
* **Necessary condition:** V|_U is C¹. Sufficiency is not claimed.

### 2.7 Audit consequences for #142 (A)

**B.1 multiplicity counts were measured on the ε-relaxed set** (ε = 10⁻⁹(1 + |v*|)).
* The maxima (seat 1: 0.11–0.112) are genuine: unchanged as ε → 0 and under HiGHS tolerances of 10⁻¹⁰, and confirmed
  by exact best responses.
* The *counts* are inflated by relaxation. At t = 160, the number of seat-1 reached types with spread > 10⁻⁶ is 35, 25
  and 13 at ε = 10⁻⁷, 10⁻⁹ and 10⁻¹¹ (`g5eq2_tolerance_out.txt`).

**B.1's interpretation as "V non-differentiable at reached types" is corrected.**
* Most of the reached-type multiplicity is the structural within-σ split (§2.3). It is invisible to the trunk's
  regrets.
* Genuine kinks of V along reachable directions exist on the trajectory (§2.4), but they are fewer.

**B.2's "typed motion" metric measures individual typed values.** That overstates the motion of what S1 actually
learns from: within-information-set q differences. Part C's trajectory metrics (NC, certificates) are unaffected.

---

## 3. Implications for neural approximation (T)

### 3.1 Uniform lower bound across a discontinuity

**Claim.** Let a target selection τ have one-sided limits a ≠ b at a PBS ρ₀ along a reachable path. Then every
continuous approximator f, including any network with continuous activations, satisfies

  sup_{ρ ∈ U} ‖f(ρ) − τ(ρ)‖ ≥ ‖a − b‖ / 2

on every neighbourhood U of ρ₀. This also holds with dist(f(ρ), T(ρ)) in place of ‖f − τ‖ wherever T is a singleton
off the kink.

* In CE1 the jump is 1, so the bound is ½ (`g5eq2_fixtures_out.txt`).
* L^p error can still be small, because the jump region has small measure.
* But (H, §2.4) equilibrium-seeking trajectories concentrate near kinks. So the measure-small region is where the
  queries live.

The bound applies to **kinks of V in reachable directions**. The structural within-σ splits are worse still: there,
no target is determined at all.

### 3.2 Scalar continuation-value learning

**The scalar target is continuous.**
* V is continuous and piecewise linear. It is concave in p's own trunk realization and convex in the rival's.
* So a scalar value network faces **no discontinuous target**: uniform approximation ‖f − V‖_∞ ≤ ε is attainable in
  principle.

**Recovery of typed values (what is lost).**
* If f is concave in own ranges (e.g. a partially input-concave architecture) and ‖f − V‖_∞ ≤ ε, then
  ∂f(ρ) ⊆ ∂_{2ε}V(ρ). Recovered typed values are 2ε-supergradients: they never overstate p's value at another range
  by more than 2ε.
* Without such structure, a uniform value error gives **no** control of gradient error.

**The losses.**
1. **Attainability.** Gradients lie in (an ε-enlargement of) conv T, not T (CE4). Certification pays D. In CE1 at the
   kink, ℓ = (½, ½) against a deployed y = L gives a gap of ½ at J₁.
2. **Only reachable directions are recovered.** That means regrets: within-information-set differences of q. Levels
   and within-σ splits (the individual boundary values) are not recoverable from V at all.
3. **Off-support coordinates** need one-sided directional differences. With step h, these have error 2ε/h.
4. **For S1 this is the right object.** The trunk consumes exactly the reachable-direction derivatives, so scalar
   value learning provides the a.e.-unique learning signal.

### 3.3 Regularized selection: a continuous target with an explicit allowance

**Construction.** Use reach-weighted dilated entropy for both seats, with temperature λ > 0, in the continuation
sequence-form game at fixed trunks.
* The regularized saddle point is unique, because dilated entropy is strongly convex on the sequence-form polytope.
* It depends continuously, and indeed Lipschitz, on the PBS by strong monotonicity. *This is the standard result,
  stated here without re-proof.*

**Off-support completion.**
* Payoff and regularizer both scale with own reach below a boundary type. So the regularized behaviour below J is the
  recursive softmax of counterfactual values (an agent logit response).
* That behaviour is independent of ρ_J > 0 and extends continuously to ρ_J = 0. **Completion is continuous** —
  unlike the exact case.

**Strategic error allowance.**
* The continuation NashConv is ≤ λ (R_ψ0 + R_ψ1), where R_ψ is the range of the regularizer.
* Each type's counterfactual regret is ≤ λ H_J, where H_J = max over paths below J of Σ log |A(I)|.
* In S1 / G5-D: with on-policy learning leaves, Γ ≡ 0 and D_t ≤ λ Σ_p N_{S,p} H_max. With best-response leaves, D = 0
  and Γ_t ≤ λ (R_ψ0 + R_ψ1).
* Theorem S1-W (#139) applies with ε_S = λ H_max.

**CE1 fixture** (λ = 0.05): y_λ = σ((ρ₂ − ρ₁)/λ) is smooth. The rival's exploitability is ≤ 0.008, within
λ log 2 = 0.035.

**Caveat.** This replaces exact equilibria by λ-approximate ones. It is an explicit, certified substitution, to be
used only with D or Γ reported, never silently (G5-EQ instruction).

### 3.4 Stateless vs history-dependent (proximal) selection

**Stateless selection τ(PBS).**
* It is a function, so it is a well-posed supervised target for a PBS-conditioned network. It can be regenerated
  offline at sampled PBS.
* It is discontinuous on the kink set of V in reachable directions (EQ3, §3.1), and arbitrary in unreachable
  components unless fixed by convention.

**Proximal selection** (#142 Part C).
* It depends on the previous selection, so the *same* PBS gets different labels on different histories.
* A network conditioned on the PBS alone has irreducible label error: at least half the spread of the labels that
  occur at that PBS.
* It cannot be regenerated at an independently sampled PBS, as ReBeL-style data generation does.
* Its benefit (#142: LD4 bound 0.083 → 0.045) is a **trajectory-level** property of the solver. It is not a property
  of a learnable target.
* To learn it, the previous selection (or a summary of it) would have to be part of the network input.

---

## 4. A jointly feasible, deterministic, stateless convention for L1 (specification, T)

**LSS — lexicographic safe selection.** For each seat s, it selects the rival component that p = 1 − s faces.

1. **L0 (exactness).** Y*_s = the exact continuation equilibrium set at the PBS (the LPResolve constraints at value
   v*_s).
2. **L1 (joint off-support safety).** Minimize Σ_{J : ρ_J = 0} w_J z_J over Y*_s.
   * z_J is the dual (epigraph) variable of p's best-response value at J. At the optimum, z_J = B_J(y).
   * Fixed weights w_J > 0, for example w_J = 1, or a fixed per-type normalization independent of y.
   * This is **jointly attainable** by construction, because one y attains the whole vector.
3. **L2 (unique tie-break).** Among the L1-optimal points, take the least-Euclidean-norm continuation realization of
   s. This is a strictly convex QP, so the solution is **unique**.
4. **Then** apply the #137 counterfactual completion of both seats.

**Properties (T).**
* Exact equilibrium. Jointly attainable (D = 0). Deterministic, and defined mathematically rather than by solver
  internals.
* Stateless: a pure function of the PBS.
* L1 values are Pareto-minimal among attainable off-support vectors. **They equal the coordinate-wise safe minima
  whenever those are jointly attainable.**
* The regret-relevant quantities agree with every other exact selection wherever V is differentiable along reachable
  directions, i.e. almost everywhere (EQ2′).
* In CE3, LSS gives y = ½ and B = (½, ½, c), with D = 0. The coordinate-wise minima would give D = 1.

**Comparison.**

| property | arbitrary LP vertex | coordinate-wise minima | proximal (#142) | **LSS** |
|---|---|---|---|---|
| exact equilibrium | yes | per coordinate only | yes (ε = 10⁻⁹ relaxation) | yes |
| jointly attainable (D = 0) | yes | **no** (CE3: D ≥ 1) | yes | yes |
| deterministic | solver- and version-dependent | yes | given history | yes (strict convexity) |
| stateless (function of PBS) | yes (given solver) | yes | **no** | yes |
| off-support values | arbitrary in [min, max] | safe minima | arbitrary near the previous point | Pareto-safe, jointly attainable |
| continuity | no | no (reached kinks) | path-smoothed, not a function | no at kinks (unavoidable, EQ3); may jump where Y* changes dimension |
| learnable as a PBS target | noisy (solver) | yes, but unattainable | no | yes |
| cost | 1 LP | 1 LP per off-support type | 2–3 LPs | 2 LPs + 1 QP |

**Implementation notes.**
* L2 needs a QP (e.g. HiGHS via highspy). A lexicographic LP with a fixed generic objective is an acceptable
  LP-only substitute, but it is deterministic only up to generic uniqueness and loses symmetry invariance.
* Exactness in floating point uses the #142 §A.7 allowance. Selection tolerances are charged through D.

---

## 5. Summary

**Settled.**
* O-EQ1 (no joint attainability in general).
* A corrected decomposition, with frontier-sequence values q_σ.
* Attainable set vs hull.
* Almost-everywhere uniqueness holds only for the regret-relevant reachable directions. Individual LD4 seat-1 typed
  values are non-unique on a positive-measure set.
* The direction dependence of off-support limits.
* EQ3 restated on the reachable set.
* Neural implications: a ½-jump lower bound; scalar value learning gives the a.e.-unique signal but not attainable
  typed values; regularization gives a continuous target with an explicit λ allowance; proximal selection is not a
  learnable target.
* The LSS convention.

**Hypothesis.** Equilibrium dynamics are attracted to kinks of V.

**Open.**
* Continuity properties of LSS beyond EQ3.
* Choice of the off-support weights w_J.

## 5a. Cross-track qualifications from #143 (G-L0/3d)

This section was added at the maintainer's request (comment on #142). The figures are as reported in #143's
`results/l-series/g-l0-3d/README.md` at `1f7a345`. Only the KP3 witness in §1 was re-checked here from its JSON.

1. **Joint minima are a diagnostic, never a target.**
   * #143 reports positive per-example joint-minimum gaps in 6 of 61 KP3 and 21 of 74 LD4 seat-examples (max 0.111
     and 0.203), under its archived PBS distribution. These are not population frequencies.
   * This agrees with §1 and §4: LSS L1 minimizes a *weighted sum*, which is jointly attainable, not coordinate-wise.
2. **Selected LP vectors are realizable up to the δ/ρ regime.** #143 reports 72/72 KP3 and 102/104 LD4 smoke
   examples jointly realizable. The 2 LD4 failures have a reached type at about 2.9e-7 own reach, with completed
   counterfactual regret about 0.003. That is #142 §A.7 (E1)'s δ/ρ amplification. They stay flagged.
3. **Tiny trunk reach does not make deviation costs negligible (T).**
   * D_t is a *max over trunk plans*. A type with tiny own reach ρ_J contributes its full counterfactual gap
     B_J − ℓ_J to D when a deviating plan reaches it. That contribution is not weighted by ρ_J.
   * Under (E1) that gap is itself up to (δ₀ + δ₁)/ρ_J.
   * So small positive reach is the worst case for certification, not a negligible one. This is why the §A.7
     allowance has a δ/τ term, and why exact-zero completion with 1e-80 floors fails the CBR hypothesis (#140, #143).
4. **Theorem S1-RS (#139 §A.5) needs explicit D and E terms in floating point.**
   * The theorem assumes every round's continuation is a mutual counterfactual best response (D ≡ 0), and an exact
     gadget re-solve.
   * #143 shows both assumptions fail in practice. With exact-zero completion and floor-level (1e-80) rival types, V̄
     built from on-policy leaves is unattainable at those types. The gadget is then infeasible, and its measured
     violation E carries the excess (LD4: E = 0.107 with D ≈ 0).
   * HiGHS can report zero slack while violating constraints by up to 3.6e-8.
   * **Restated certificate (T):**

       W_T · NC(deployed) ≤ Σ_p Σ_I [max L_I]⁺ + Σ_t w_t Γ_t + D_cum(V̄ source) + W_T · E.

     Here E is the rival's gain from the *independently measured* gadget violations, in the same max-plan form.
     D_cum is zero only if V̄ is built from best-response leaves, or if the CBR hypothesis holds.
   * #143: 48/48 full certificates hold with D and E included. Five theorem-literal runs (on-policy V̄, exact-zero,
     floor reach) violate the regret-only form.
   * These are runs in which the hypothesis is violated, not counterexamples to the theorem as stated. But
     production certificates must always add the measured D and E, and never trust a reported ε_LP = 0.

## 6. Conclusions for the L-series (#140)

1. **Do not assume reached-type uniqueness for individual typed values.** It holds only where frontier sequences have
   a single boundary child with no rival-continuation terminals. On LD4 seat 1 it fails on a positive-measure set of
   PBS.
2. **The a.e.-unique, regret-relevant targets are within-information-set differences of frontier-sequence values.**
   Prefer them (or a scalar value with structured gradients) as training targets.
3. **Off-support targets.** Use the jointly attainable LSS rule. Do not use coordinate-wise minima: CE3 shows them
   unattainable, with a certification cost.
4. **The 1e-80 reach floor in #140 is the O-1 regime** (#142 §A.7). Your threshold result (10⁻⁹ restores the
   best response up to measure-10⁻⁷⁸ sets) is consistent with the allowance (δ₀ + δ₁)/τ + 4 u_max τ K.
5. **Proximal selection is not a learnable PBS target.** Use it only inside a solver.
6. **Multiplicity measured over ε-relaxed equilibrium sets inflates counts**, though not maxima. Extrapolate ε → 0,
   or use exact second differences of V.
7. **From #143, now incorporated (§1, §5a).**
   * The KP3 reached-type kink witness.
   * Joint minima as a diagnostic only.
   * Neural L1 stays blocked until an explicit feasible selector convention (LSS, §4) is adopted.
   * Certificates must carry D and the independently measured gadget term E.
