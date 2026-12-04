# G5-EQ — equilibrium selection and target stability

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #139. #139 and every earlier control are unchanged:
`g5r`, `g5rr` and `g5x` are imported, not edited. No neural training, selective schedules or optimizer tuning.
Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

**Executables** (in `research/c_series/g5eq/`; all run at nice 19):

| file | content | output |
|---|---|---|
| `g5eq_counterexamples.py` | Part A counterexamples | `_out.txt` |
| `g5eq_select.py` | the exact equilibrium set and its selections | — |
| `g5eq_diag.py`, `g5eq_reached_detail.py` | Part B | `g5eq_diag_out.txt`, `g5eq_diag.json`, `g5eq_reached_detail_out.txt` |
| `g5eq_arms.py` | Part C | `g5eq_arms_out.txt`, `g5eq_arms_<GAME>.json` |

**Labels.** T proved; E exact measurement (one deterministic configuration); H hypothesis; O open.

**Coordination.** The L-series (Claude Code, #140) measured multiplicity on its own kernel. §A.6 states the
mathematical conclusions that apply there. The L-series pipeline experiments were not repeated here.

---

## Part A — mathematical characterization

### A.1 Setting and the value function

**A fixed PBS** means fixed trunk behaviours (π⁰, π¹). Then:
* The continuation is a zero-sum game. Each seat s chooses a continuation realization in the polytope X_s(π^s),
  with its trunk sequences fixed.
* The equilibrium set is a product X*_0 × X*_1 of convex polytopes.

**Typed values for seat p.**
* ∂_p is p's set of boundary types. ρ_J = π^p-realization of parent(J) is p's own reach.
* For a rival continuation y, the **completed typed value** B_J(y) is p's counterfactual best-response value below J.
  It is weighted by chance × rival reach.
* After completion, this is the on-policy value at every J (#137 Lemma R1). By #137 C1a/C1b it depends only on the
  rival's component y, not on p's own equilibrium component.

**Decomposition (T).** By perfect recall, p's continuation decisions split over the boundary subtrees:

  max_{x ∈ X_p} u_p(x, y) = c + Σ_{J ∈ ∂_p} ρ_J B_J(y),

where c collects the payoffs at trunk terminals, fixed at this PBS.

* The rival's equilibrium component is Y*(ρ) = argmin_y Σ_J ρ_J B_J(y).
* Define V(ρ) := c + min_{y ∈ X_{1−p}} ⟨ρ, B(y)⟩ for all ρ ∈ ℝ^{∂_p}. As a minimum of functions linear in ρ, V is
  **concave**.

**Endogenous mass.** If the rival makes continuation decisions above J, J's counterfactual mass depends on y. This
happens in LD4 at this frontier: seat 1's boundary types follow seat 0's third bid, which belongs to seat 0's
continuation. The decomposition still holds, because the mass is inside B_J(y).

### A.2 Theorem EQ1 — typed values are supergradients (T)

Let T(ρ) = {B(y) : y ∈ Y*(ρ)} be the set of completed typed-value vectors over all continuation equilibria.

  **conv T(ρ) = ∂V(ρ)** (the superdifferential of V at ρ).

Consequently, the completed typed-value vector is the same for every equilibrium **iff V is differentiable at ρ**,
and it then equals ∇V(ρ).

*Proof.*
1. X_{1−p} is compact, y ↦ B(y) is continuous, and V is a minimum over y of the functions ρ ↦ ⟨ρ, B(y)⟩.
2. Danskin's theorem (the Valadier form for a min of affine functions) gives
   ∂V(ρ) = conv{B(y) : y attains the minimum} = conv T(ρ).
3. A convex hull is a singleton iff the set is. ∎

### A.3 Corollary EQ2 — the three regimes, coordinate by coordinate (T)

| regime | statement |
|---|---|
| **zero opponent mass** (for every y ∈ Y*) | B_J ≡ 0 on Y*: the value is unique and equal to 0. With endogenous mass, the mass can be zero for some equilibria and positive for others; such a J then falls under the next two rows |
| **positive own reach** (ρ_J > 0) | On Y*, B_J(y) = L_J(y) := (1/ρ_J) ⟨x*_p below J, A_p y⟩ for any x*_p ∈ X*_p. This holds by interchangeability, plus counterfactual optimality of a best response on its support. Each coordinate's set is therefore the **interval [min_{Y*} L_J, max_{Y*} L_J]**, computable by two LPs. The value is unique iff V'(ρ; e_J) = −V'(ρ; −e_J). This holds for **almost every** ρ, because a concave function is differentiable almost everywhere. It **fails at kinks** (CE1) |
| **zero own reach** (ρ_J = 0) | Y*(ρ) does not depend on B_J (its coefficient is 0), so B_J ranges over all of {B_J(y) : y ∈ Y*} — typically a nondegenerate interval (CE2). The right derivative V'(ρ; e_J) = min_{Y*} B_J is an LP (minimize the dual variable z_J). It is the limit of the unique values obtained when J is given a vanishing positive reach (proof: perturbing ρ by εe_J selects, as ε ↓ 0, the minimizers of B_J within Y*(ρ)) |

**Canonical value at zero-reach types.** The right derivative V'(ρ; e_J) = min_{Y*} B_J is the *safe* typed value:
the value the rival can guarantee against a deviating type. It is continuous from the positive-reach side.

**Caveat (O-EQ1).** The vector of these minima, one per zero-reach coordinate, need not be attained by a single
rival equilibrium. As learning targets, they are then below the deployed best-response values, and certification
pays the difference through G5-D's D term.

### A.4 Theorem EQ3 — selection (T)

**(i) A deterministic selection exists at every fixed PBS.** Examples:
* a lexicographic LP with fixed objectives over Y*;
* a strictly convex secondary criterion, such as the least-norm element of Y*, which is unique because Y* is convex
  and compact.

**(ii) No continuous selection exists in general**, of either typed values or strategies.
* CE1 (below): for ρ_1 < ρ_2, Y* = {L} and T = {(1, 0)}. For ρ_1 > ρ_2, Y* = {R} and T = {(0, 1)}.
* So every selection jumps at ρ_1 = ρ_2.

**(iii) Exact condition.** A selection of typed values from T(·) that is continuous on a neighbourhood U exists iff
V is differentiable on U, and it is then ∇V.
* (⇐) A differentiable concave function is C¹ on an open set (Rockafellar, Thm 25.5).
* (⇒) At differentiable points the selection must equal ∇V, and those points are dense. By Rockafellar Thm 25.6,
  ∂V(ρ₀) is the convex hull of limits of gradients at nearby differentiable points. Continuity at ρ₀ therefore forces
  ∂V(ρ₀) to be a singleton.
* A continuous *strategy* selection would give continuous typed values, because B is continuous. So it is impossible
  wherever V has a kink.
* The converse fails: X* can be non-singleton even where V is differentiable.

**Consequence for S1.**
* By #139 A.3, any selection is admissible for the regret bound. The bound therefore never fails because of
  selection.
* What selection controls is target motion, i.e. the constants and the observed rate.
* Theorem EQ3 shows that selection-induced jumps are unavoidable at kinks. They are avoidable only away from kinks,
  and at zero-reach coordinates.

### A.5 Minimal counterexamples (T, verified by enumeration in `g5eq_counterexamples_out.txt`)

**Setup.** Seat p has two private types J_1, J_2, with ranges ρ_1, ρ_2 forming the PBS. Each type has one decision
between two payoff-identical actions. The rival does not observe the type and plays L with probability y.

**CE1** — B_1 = y and B_2 = 1 − y, so V = min(ρ_1, ρ_2).
* At ρ = (1, 1), every y is an equilibrium, and the typed values range over the segment between (0, 1) and (1, 0).
  This is **non-uniqueness at strictly positive ranges**.
* At ρ = (0.999, 1.001), the typed values are (1, 0). At ρ = (1.001, 0.999), they are (0, 1). This is **a
  discontinuity of every selection**.

**CE2** — B_1 = y and B_2 = ½.
* At ρ = (0, 1), every y ∈ [0, 1] is an equilibrium and B_1 ∈ [0, 1]: **zero own reach, nondegenerate**.
* At ρ = (10⁻⁶, 1), the equilibrium is unique, with B_1 = 0 = min_{Y*(0,1)} B_1. This is **the right-derivative
  value**.

### A.6 Conclusions shared with the L-series (#140)

#140 item 5 measured the following. On its kernel and at its PBS inputs, off-support types vary by up to 0.079 per
unit rival mass across exact equilibria, while reached types vary by at most 1.5e-7 (solver tolerance).

**What Theorem EQ1/EQ2 says about this.**
* Reached-type uniqueness holds exactly where V is differentiable. That is almost every PBS, but **not** every PBS.
* **The same kernel on our LD4 S1 trajectory (§B.1) shows genuine reached-type non-uniqueness.** Seat 1's reached
  types spread by up to 0.11 cf units, with own reach 0.27–0.29. So "reached ⇒ unique" must not be assumed.
* **For off-support types** the natural deterministic rule is the right derivative min_{Y*} B_J, i.e. the safe
  value. It is one LP per type and is continuous from the positive-reach side.
* **Open:** whether these minima are jointly attainable by one equilibrium (O-EQ1).

### A.7 Obligation O-1 — explicit error allowance for threshold completion (T)

The exact-zero completion (#137 C1) is exact only in exact arithmetic. Let δ_s be the LP objective error for seat s,
and complete every information set whose own reach is ≤ τ.

**(E1) LP imprecision at reached sets** (ρ > τ). For a reached boundary type J,

  ρ_J (B_J − ℓ_J) ≤ Σ_{J'} ρ_{J'} (B_{J'} − ℓ_{J'}) = BR_p − u_p ≤ δ_0 + δ_1,

so B_J − ℓ_J ≤ (δ_0 + δ_1)/ρ_J ≤ (δ_0 + δ_1)/τ.

**(E2) Threshold completion moves realization.** Completing p changes p's realization by at most τ on each maximal
completed set. So every rival counterfactual value changes by at most 2 u_max τ K_p, where K_p bounds the number of
maximal completed sets under one rival information set.
* C1a (exact realization invariance) and C1b (order independence) then hold only up to this amount.

**(E3) Combined.** Complete p first, then the rival against the completed p. The rival's root counterfactual regret
is then ≤ (δ_0 + δ_1)/τ + 4 u_max τ K_p, and symmetrically for p. Hence

  D_t ≤ Σ_p N_{S,p} · [(δ_0 + δ_1)/τ + 4 u_max τ K].

The best threshold, τ* = √((δ_0 + δ_1) / (4 u_max K)), gives a per-type allowance ε_S ≤ 4 √(u_max K (δ_0 + δ_1)).

**Rules adopted.**
1. A threshold never silently invalidates anything: every certificate already includes the exactly computed D_t
   (G5-D), so any threshold is self-certifying.
2. The exact-zero convention stays the default. Under it, sets with 0 < ρ ≪ τ can carry counterfactual regret up to
   δ/ρ. This matches #140's finding of regret 0.12 at reaches near 1e-80.
3. A threshold may be adopted only with D_t reported, and with τ chosen against the allowance above.

In #137–#139 and in this note, D/W ≤ 6e-16 under exact-zero completion, so no threshold is needed in these runs.

---

## Part B — LD4 diagnostic on the #139 S1 trajectory (E)

**Setup.** The S1 trajectory is regenerated through a recording subclass of `CompletedLP`. It is **bit-identical to
#139** in all 160 rounds, and the optimizer is untouched.

### B.1 Multiplicity at fixed PBS inputs

**Method.**
* Reached types: the exact range of L_J over the equilibrium set, by two LPs.
* Zero-reach types: the exact minimum, plus a lower bound on the maximum from three alternating steps.
* The diameter of the equilibrium set is lower-bounded using 6 generic objectives.

**Seat 0's typed values** (rival continuation = seat 1):
* Reached types are unique to solver tolerance: raw spread ≤ 3.3e-7 at t = 40 and 160.
* The exception is t = 1. With the symmetric uniform trunk, 3 of 112 types spread by up to 1.6e-2, i.e. at a kink.
* Zero-reach types (42–51) spread by ≥ 0.20–0.50 per unit mass.

**Seat 1's typed values** (rival continuation = seat 0):
* **Reached types are genuinely non-unique.**
  * 24 of 44 (t = 1), 31 of 71 (t = 40) and 25 of 63 (t = 160) have a spread above 1e-6.
  * The maximum raw spread is 0.11 cf units, at own reach 0.27–0.29. No reached type has ρ < 1e-6, so this is not a
    tiny-reach artifact.
  * The large per-unit-mass figures (up to 18.6) come from small-mass types (mass 6e-3).
* Zero-reach types (17–29) spread by ≥ 0.5–1.0 per unit mass (median).
* *Hypothesis (H):* seat 1's boundary mass is endogenous, because it follows seat 0's continuation bid. That lets the
  rival shift mass between seat-1 types along its equilibrium face.

**Equilibrium-set diameter** (L1 over continuation sequences): at least 7–16 (seat 0's set) and 27–58 (seat 1's set).
**Strategy multiplicity is very large.**

### B.2 Strategy motion vs typed-value motion; belief vs selection

All values are means per round, over quarters of the trajectory.

| rounds | strategy motion, seat 0 / 1 (L1) | typed motion, reached types | belief-induced minimum | selection-induced | zero-reach typed motion |
|---|---|---|---|---|---|
| 2–40 | 39.1 / 55.0 | 1.87 | 1.68 | 0.20 | 0.83 |
| 41–80 | 33.8 / 54.4 | 1.60 | 1.39 | 0.21 | 0.70 |
| 81–120 | 33.0 / 53.6 | 1.53 | 1.34 | 0.19 | 0.65 |
| 121–160 | 32.8 / 54.2 | 1.49 | 1.30 | 0.20 | 0.68 |

**Definitions.**
* The belief-induced minimum is min over y ∈ Y*_t of Σ_{J reached} |L_J(y) − ℓ_{t−1,J}|. It is the motion that *any*
  exact selection at the new PBS must incur, relative to the previous targets.
* Selection-induced motion is the actual motion minus that minimum.

**Findings.**
* **The continuation strategies jump almost completely every round** (L1 distance of 33–55), within very large
  equilibrium faces.
* **The typed values move far less.** On reached types, about 87–89% of their motion is forced by the change in
  PBS, and only 11–13% is selection.
* Zero-reach types add 0.65–0.83 per round on top.

### B.3 Exact LP targets vs K8 continuation targets

The K8 control is regenerated bit-identically: final accepted bound 4.003436e-2, matching #133.

**Target motion** (second-half mean, both seats, all boundary types): K8 **0.35** against exact-LP S1 **3.13**,
about 9× less.

**Distance from the K8 targets to the exact equilibrium typed set**, at the K8 trajectory's own PBS (reached types,
L1):
* t = 1 and 40: 0.02–0.14.
* t = 80, 120, 160: **0** for both seats. The K8 targets are exactly attainable by an exact equilibrium.
* The original LP selection is 0.37 away from them on seat 1's reached types at the same PBS.
* So on reached types, the late-trajectory K8 targets are a *valid exact-equilibrium selection* that the LP's
  arbitrary vertex does not pick.

---

## Part C — bounded intervention (E)

**Setup.** S1 (`g5r_reference.Sim`, unchanged) with three exact-equilibrium selections. Each is followed by the
#137 counterfactual completion.

| arm | selection |
|---|---|
| **orig** | `CompletedLP`. Reproduces #139 bit for bit (LD4 and LP3) |
| **secondary** | a fixed generic linear functional, minimized over Y*_s |
| **proximal** | minimize the L1 distance to the previous continuation realization over Y*_s, then the secondary functional among the minimizers |

**The equilibrium set.**
* Y*_s is the LPResolve constraint system plus the value constraint "opponent best-response value ≤ v* + 10⁻⁹(1+|v*|)".
* No regularization or approximate-equilibrium substitute is used.
* The tolerance shows up as a measured continuation equilibrium error. The maximum is 5.7e-9 (LD4) and 5.0e-8 (LP3).
* It is fully charged in the certificate through D:
  * LD4: D/W = 2.5e-7 (secondary) and 1.3e-4 (proximal);
  * LP3: D/W ≤ 1.5e-8.
* LD4-proximal's D is much larger than its equilibrium error. That is the δ/ρ amplification of A.7 (E1) at reached
  types with small own reach.

**Proximal tie-break.** The first attempt bounded the distance by d* + 1e-9(1+d). That was infeasible at HiGHS
tolerance (d ≈ 30), so it is now 1e-7(1+d). The equilibrium constraint is unchanged, and there were 0 fallbacks.

**Certificates.** Every round asserts NC ≤ bound(D_cum) ≤ bound(per-round D), with 0 failures.

**Results** (round thresholds 0.3 / 0.2 / 0.1 / 0.05):

| game, arm | NC | certified bound | accepted | ledger/W | D/W | target motion | strategy motion | pred. err. | slope NC / bound (S) | rounds to thresholds | LPs (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LD4 orig | 7.51e-2 | 8.26e-2 | 8.22e-2 | 8.26e-2 | 3e-17 | 3.13 | 43.9 | 1.83 | −0.31 / −0.42 | 19 / 29 / 101 / – | 320 (12.5) |
| LD4 secondary | 7.46e-2 | 7.97e-2 | 7.65e-2 | 7.97e-2 | 2.5e-7 | 2.61 | 30.5 | 1.76 | −0.36 / −0.40 | 18 / 28 / 81 / – | 640 (23.3) |
| **LD4 proximal** | **3.73e-2** | **4.53e-2** | **4.53e-2** | 4.52e-2 | 1.3e-4 | **1.49** | **18.8** | 1.15 | **−0.96 / −0.92** | 17 / 23 / 46 / **142** | 958 (129) |
| LD4 K8 control (#133) | 1.59e-2 | 4.00e-2 | 4.00e-2 | — | — | 0.35 | — | — | −0.93 / −0.74 | 891k–8,468k node visits | — |
| LP3 orig | 5.19e-2 | 5.53e-2 | 5.28e-2 | 5.53e-2 | 6e-16 | 3.92 | 22.4 | 1.96 | −0.84 / −0.90 | 20 / 25 / 86 / – | 400 (2.8) |
| LP3 secondary | 4.86e-2 | 5.11e-2 | 5.10e-2 | 5.11e-2 | 1.3e-8 | 3.76 | 22.8 | 1.90 | −0.90 / −0.93 | 15 / 23 / 83 / – | 800 (5.7) |
| LP3 proximal | 5.40e-2 | 5.56e-2 | 5.56e-2 | 5.56e-2 | 1.5e-8 | 3.97 | 21.9 | 1.97 | −0.72 / −0.75 | 14 / 29 / 86 / – | 1,198 (26.5) |

**Matched work** (`g5eq_matched_out.txt`).
* **Node visits.** These are identical per round across the three arms: 26.9k on LD4 and 33.6k on LP3. LP work is
  excluded.
  * On LD4, at the arms' final node work (4,297k), the K8 control (74.3k per round, including its re-solve) is only at
    round 57: accepted 0.125, NC 0.071.
  * At matched node work, proximal (0.045) therefore beats the K8 control. Its final bound is close to the K8
    control's 160-round value (0.040), but its NC is higher (0.037 vs 0.016).
* **LP wall time** (approximated as uniform per round). Proximal costs 0.81 s per round against 0.08 s for orig on
  LD4, about 10×.
  * At orig's total LP time (12.5 s), proximal has reached only about round 15 (accepted 0.32). Secondary has reached
    about round 86 (accepted 0.098).
  * **At matched LP wall time, neither intervention beats orig in this implementation.** Each selection rebuilds
    dense LPs, and that cost is implementation-dependent and was not optimized.
* **Cheap-leaf counterfactual.** Unchanged from #139. The arms differ only in LP work, which that model does not
  charge.

**Findings.**
1. **Selection matters on LD4 (E).** Proximal selection halves the certified bound (0.083 → 0.045) and NC
   (0.075 → 0.037), and steepens the empirical slopes from −0.42 to −0.92 (bound).
   * Target motion falls 3.13 → 1.49 and strategy motion 43.9 → 18.8.
   * This supports hypothesis H-R1 from #139: equilibrium-selection jumps impair the trunk on LD4.
   * The remaining gap to the K8 control's NC (0.016) is consistent with §B.3: K8 targets move about 4× less still.
2. **Secondary selection helps slightly** (LD4 0.083 → 0.077; LP3 0.055 → 0.051). A fixed functional does not track
   the previous selection, so motion falls only 17%.
3. **LP3 control: no gain from proximal** (0.0556 vs 0.0553). LP3's target motion is unchanged by selection
   (3.9–4.0). That fits B.2's observation that most typed motion is forced by the PBS change, where the equilibrium
   faces are small.
4. **Cost.** Proximal costs about 3 LPs per seat per round, with larger LPs (an extra L1 variable per continuation
   sequence). It is 10× the LP time of orig in this implementation.

---

## Summary

**Proved (T).**
* Completed typed values across continuation equilibria form the superdifferential of the concave value function
  (EQ1). They are unique iff that function is differentiable.
* Reached types: unique almost everywhere, but not at kinks.
* Zero-reach types: free over the equilibrium set, with the right derivative (min over Y*) as the canonical safe
  value.
* A deterministic selection always exists. A continuous one exists exactly where V is differentiable (EQ3).
* Minimal counterexamples: CE1 and CE2.
* Explicit threshold-completion allowance: ε_S ≤ (δ_0 + δ_1)/τ + 4 u_max τ K, optimized at τ* (O-1).

**Measured (E).**
* On the LD4 S1 trajectory, strategies jump within huge equilibrium faces.
* Seat 1's reached typed values are genuinely non-unique.
* 87–89% of reached-type motion is forced by PBS motion.
* K8 targets move about 9× less than exact-LP targets, and late in the run they lie inside the exact equilibrium
  typed set.
* Proximal exact selection halves the LD4 certificate. It does not help on LP3, and costs about 10× the LP time.

**Open.**
* O-EQ1: joint attainability of the zero-reach minima.
* H: why seat 1's reached types sit on kinks (endogenous mass).
* An LP implementation without per-round rebuilds, so that matched-wall-time comparisons are fair.

Stopping after the three arms, as instructed.
