<!-- SPDX-License-Identifier: BSL-1.0 -->
# C5 follow-ups: cross-accumulation specification, trunk caps, nested compositional caps

This note is stacked on `docs/c5-search-audit.md` (#95) and closes the C5 workstream, subject to
independent review.

**Scope.**
* #88 is untouched.
* No production code is changed and no calibration is run.
* ChatGPT's C6 work (certificate transport, invalidation, selective repair, adaptive-search
  convergence) is not duplicated. Where a result here is a *validity condition* that C6 transport
  must respect, it is stated as such, with no transport or invalidation policy attached.

**Labels.** As in the parent note:
* **T**: theorem with proof.
* **C**: conditional result, or a proof with a stated gap.
* **J**: conjecture.
* **E**: executed check.
* **R**: recommendation (engineering judgement, not a mathematical claim).

**Executables** (`research/c_series/c5/`, numpy and scipy/HiGHS, outputs committed next to them):

| Script | Content | Runtime |
|---|---|---|
| `c5_cross.py` | Follow-up 1, fixture G2. Arguments are optional T values; output in `c5_cross_out.txt` | 90 s for T ∈ {50, 200, 800} |
| `c5_caps.py` | Follow-ups 2 and 3, fixture S(4); output in `c5_caps_out.txt` | 7 s |

**Standing assumptions (A).**
* **(A1)** Two-player zero-sum, perfect recall. Payoffs to seat 0 lie in [−U, U].
* **(A2)** Values are in counterfactual units: they are multiplied by chance and rival reach, and
  not by own reach.
* **(A3)** The trunk optimizer is alternating PDCFR+ (α = 2.3, γ = 5, w_t = t^γ), seat 0 first. Any
  external-regret minimizer can replace it in every statement below, except where PDCFR+'s
  alternation term is named explicitly.
* **(A4)** The boundary values passed up are **typed best-response CFVs** against the solve's
  continuation (the S1 contract). They are not selected-equilibrium values or network values; see
  parent §3 classes (b) and (c).

---

## 1. Cross accumulation: implementation-ready specification

### 1.1 Objects

**Boundaries.** Boundary public states b carry entry ranges x_0^t(b) ∈ ℝ^{types of seat 0} and
x_1^t(b), the own-reach realization weights of the trunk iterates p_0^t and p_1^t.

**Solve.** Solve(b, x_0, x_1) returns a continuation (y, z): seat 0's part y and seat 1's part z.

**Typed best-response CFVs.** These are what seat i's trunk sees at b:

  B_0(b, X; x_1, z) = max over seat-0 continuation plans of X's counterfactual value against
  (chance · x_1 · z),
  B_1(b, Y; x_0, y) likewise.

With an exact equilibrium solve, Σ_X x_0(X)·B_0(b, X; x_1, z) is the solve's value. This is
the identity used in §1.5.

### 1.2 The round (two solves per round): T for consistency, R as the default when solves are exact

For t = 1, …, T:

| Step | Operation |
|---|---|
| 1 | A_t ← Solve(b, x_0^t, x_1^t) for every b |
| 2 | v_0^t(b, X) ← B_0(b, X; x_1^t, z^{A_t}) |
| 3 | Seat-0 PDCFR+ update with trunk values built from v_0^t → p_0^{t+1} |
| 4 | **Accumulate seat 0:** N_0 += w_t·p_0^t. For every b, N_Y(b) += w_t·x_0^t(b) ⊙ y^{(0)}_t(b), with y^{(0)}_t = y^{B_{t−1}} for t ≥ 2 and y^{A_1} for t = 1 |
| 5 | B_t ← Solve(b, x_0^{t+1}, x_1^t) for every b |
| 6 | v_1^t(b, Y) ← B_1(b, Y; x_0^{t+1}, y^{B_t}) |
| 7 | Seat-1 PDCFR+ update → p_1^{t+1} |
| 8 | **Accumulate seat 1:** N_1 += w_t·p_1^t. For every b, N_Z(b) += w_t·x_1^t(b) ⊙ z^{A_t}(b) |
| 9 | Keep y^{B_t} for step 4 of round t+1. Discard the rest of A_t and B_t |

**Deployment.** Normalize N_0 and N_1 at each trunk infoset, and N_Y(b) and N_Z(b) at each
continuation infoset (realization-weighted single-clock average). Rows with zero accumulated
reach get any fixed default. They have zero deployed reach, so the choice does not affect
NashConv; it does matter for zero-reach deterrence (parent part 1), which is a separate issue.

**Pairing rule (C), the invariant behind the spec.** The continuation accumulated *for* seat i
together with the trunk iterate p_i^s, at the weight w_s, must be exactly the continuation against
which the **rival** computed its values in the rival update that faced p_i^s.
* Seat 0 faces p_1^t in round t (step 2), against z^{A_t}. Hence step 8.
* Seat 1 faces p_0^{t+1} in round t (step 6), against y^{B_t}. That iterate is accumulated at
  round t+1 with weight w_{t+1}. Hence the one-round shift in step 4.

**Boundary terms.**
1. **p_0^1** was faced by no seat-1 update. Its pairing (y^{A_1}) is arbitrary and costs at most
   U·w_1 in the bound.
2. **Seat 1's last update** (round T, facing p_0^{T+1}) is never accumulated. It drops out of the
   certificate.

**Certificate weights.** In the certificate, seat 1's round-t quantities carry the weight w_{t+1}
of the profile they faced, and seat 0's round-t quantities carry w_t. PDCFR+'s internal discounting
is unchanged. The certificate's seat-1 regret is a reweighting by w_{t+1}/w_t ∈ [1, 2^γ], so
regret-minimization guarantees transfer with at most that constant factor.

**Cost.** Two solves per boundary per round. Extra memory is one stored y^{B_{t−1}} per boundary.

### 1.3 One solve per round ("shared-cross"): T for consistency, R as the default when solves are expensive

* Step 5 is dropped.
* Step 6 uses v_1^t(b, Y) = B_1(b, Y; x_0^{t+1}, y^{A_t}): the stale y re-evaluated at the new
  range, which needs a best-response pass but no solve.
* Step 4 accumulates y^{(0)}_t = y^{A_{t−1}} (y^{A_1} at t = 1).
* Steps 2 and 8 are unchanged.

This mode is exactly consistent at half the solve cost. The price appears in the alternation residual
Ω (§1.5), because seat 1's values are best responses to a continuation solved at the old range.

### 1.4 The exact mismatch diagnostic

For seat i's update in round t, let ρ_{−i} be the rival continuation actually accumulated with the
profile seat i faced (§1.2 pairing). Define

  Δ_i^t = max over seat-i trunk plans τ of Σ_{b,J} τ(b, J) · [ B_i(b, J; ρ_{−i}) − v_i^t(b, J) ]_+ .

This costs one best-response pass over the trunk (a max–sum with leaf values equal to the positive
parts), plus one typed best-response pass per boundary against ρ_{−i}.

| Mode | Δ_0^t | Δ_1^t |
|---|---|---|
| cross, shared-cross | 0 identically (ρ = the continuation used) | 0 identically |
| own (two solves, own parts) | z^{B_t} (accumulated) versus z^{A_t} (used) at x_1^t | y^{A_{t+1}} (accumulated) versus y^{B_t} (used) at x_0^{t+1} |
| shared (one solve, own parts) | 0 | y^{A_{t+1}} versus y^{A_t} at x_0^{t+1} |

### 1.5 Certificate: T, verified by E

**Theorem 1.1 — T.** Under (A), in every mode,

  W_T · NC(σ̄) ≤ R̃_0 + R̃_1 + Ω + Σ_t w_t Δ_0^t + Σ_{t<T} w_{t+1} Δ_1^t + U·w_1,

where:
* **R̃_0** = max_τ Σ_t w_t ⟨τ, g_0^t⟩ is seat 0's weighted external trunk regret with the values
  used.
* **R̃_1** is the same for seat 1, with weights w_{t+1}, over t < T.
* **Ω** = Σ_t w_t ⟨p_0^t, Q_0^t⟩ + Σ_{t<T} w_{t+1} ⟨p_1^t, Q_1^t⟩ is the on-policy alternation
  residual.

*Proof.*
1. W·BR_1(p̄_0 ⊕ ȳ) = max over seat-1 plans of Σ_s w_s·value(plan; p_0^s ⊕ y^{(0)}_s).
2. For s ≥ 2, the profile (p_0^s, y^{(0)}_s) is the one seat 1 faced in round s−1. Its value
   against any plan is ≤ ⟨plan, Q_1^{s−1}⟩ + (that plan's share of Δ_1^{s−1}), by the definition of
   B_1 as a maximum over continuation plans and of Δ.
3. The term s = 1 is ≤ U·w_1.
4. Sum, then add and subtract ⟨p_1^{s−1}, Q_1^{s−1}⟩. Seat 0 is symmetric, without a shift.
5. NC = BR_0 + BR_1, because the game is zero-sum. ∎

**Corollary 1.2 (exact consistency) — T.** For cross and shared-cross, the Δ terms vanish and the
certificate is computable from the values actually used. NC(σ̄) → 0 whenever (R̃_0 + R̃_1 + Ω)/W → 0.

**Identity 1.3 (alternation residual with exact solves) — T, E.** In cross (and in own, whose
trunk trajectory is identical),

  Ω = w_1·v(A_1) − Σ_{t<T} w_{t+1}·[v(B_t) − v(A_{t+1})],

where v is the solve's value to seat 0.
* A_{t+1} and B_t differ only in seat 1's trunk step x_1^t → x_1^{t+1}. Ω is therefore the
  weighted sum of seat 1's *realized lookahead gains* in the trunk game with equilibrium leaves.
* E: the identity matches the computed Ω to 4·10⁻¹⁷·W.

**Status of convergence — C.** R̃_i/W → 0 is standard. Ω/W → 0 is exactly the alternation
(lookahead) question of #88 and Phase B, now for the *non-bilinear* trunk game with equilibrium
leaves. That game is concave–convex in (x_0, x_1); typed best-response CFVs are super- and
subgradients.
* Convexity in x_1 bounds seat 1's realized gain *above* by its linearized gain ⟨Q_1^t, Δp_1⟩. It
  does not bound it below, so the B-type safeguard (Σ w J ≥ 0 on linearized values) does **not**
  transfer verbatim.
* Sufficient: Σ_t w_{t+1} ‖Δx_1^t‖_1 = o(W), by Lipschitz continuity of v.
* Whether PDCFR+ guarantees this here is **open (J)**. It is not reopened beyond this
  identification.

### 1.6 Fixture G2 and results: E

**The game.**
* Hidden types X (seat 0) and Y (seat 1) with a non-uniform prior.
* Trunk: seat 0 plays a_1, then seat 1 plays a_2.
* Four boundary states b = (a_1, a_2).
* Continuation: seat 0 plays c_1, then seat 1 plays c_2.
* Payoffs: uniform on [−2, 2], rounded (seed 3).
* Exact LP equilibria (HiGHS, deterministic vertex selection).
* Deployed NC is computed by exact best responses of both seats.

| mode | T | NC | certificate | Σ w Δ / W | Ω / W | solves |
|---|---|---|---|---|---|---|
| own | 50 | 5.04e‑2 | 1.29e‑1 | 7.6e‑2 | +1.0e‑3 | 400 |
| cross | 50 | 5.23e‑2 | 5.23e‑2 | 0 | +1.0e‑3 | 400 |
| shared | 50 | 4.80e‑2 | 1.24e‑1 | 8.6e‑2 | −2.8e‑4 | 200 |
| shared-cross | 50 | 3.71e‑2 | 3.75e‑2 | 0 | −2.8e‑4 | 200 |
| own | 800 | 9.06e‑3 | 1.61e‑1 | 1.54e‑1 | −1.7e‑5 | 6400 |
| cross | 800 | 6.95e‑3 | 6.95e‑3 | 0 | −1.7e‑5 | 6400 |
| shared | 800 | 1.69e‑2 | 1.14e‑1 | 1.01e‑1 | +3.3e‑3 | 3200 |
| shared-cross | 800 | 1.30e‑2 | 1.32e‑2 | 0 | +3.3e‑3 | 3200 |

T = 200 is in `c5_cross_out.txt`. The certificate was violated in none of the 12 runs.

**Findings.**
1. **Cross modes certify themselves (E).** Cross and shared-cross have zero mismatch, and their
   certificates are tight to three significant figures.
2. **Own-pairing mismatch does not decay (E).** For own and shared, the mismatch per unit weight
   *does not decay* (0.15 and 0.10 at T = 800), so their certificates are useless. Their NC
   still falls: own reaches 9.1e‑3 against cross's 6.9e‑3, from the identical trunk trajectory.
   Convergence of own-solve accumulation remains **J** (parent row 20). The new information is that
   its *certificate* fails even when its NC does not.
3. **Likely mechanism (C).** Δ is driven by equilibrium-selection jumps between the two solves at
   nearby ranges: a vertex switch of the LP, which is parent §3 class (c). The jumps do not shrink
   with the step size, while the selections themselves can still average out. This explains (2)
   but is not proved to be the only cause.
4. **Ordering (E, one fixture).** cross < own < shared-cross < shared in NC at T = 800. One
   fixture does not rank the modes; the certificate column is the decision-relevant one.

**Recommendation (R).**
* Use cross with exact two-solve rounds.
* Use shared-cross when a solve per seat is unaffordable.
* Never deploy own-pairing accumulation with a certificate claim.
* Log Δ_i^t (§1.4) in any own-pairing run.

---

## 2. Trunk incentive caps: cost, tightness, validity

### 2.1 Setting

Fix a seat d, the **rival** whose best-response value is certified; the other seat is the
defender.
* d's best response is a backward **max–sum over d's infoset tree**: a sum over the defender's
  and chance's successors of d's sequences, and a max at d's infosets.
* Frontier regions F are given by their leaf values U_p in counterfactual units. A leaf value can
  be an exact value, a cap or an interval endpoint.
* Let V(U) be d's trunk best-response value. V is convex, piecewise linear and non-decreasing in U
  (parent §5.2).
* At every node q of the max–sum, let V_q be its value. At each d-infoset q with child c, let
  gap_q(c) = V_q − V_{q·c} ≥ 0.

**Margin.** For a frontier region p reached from the root through d-infosets q_1, …, q_k, with
children c_1, …, c_k on the path to p, define

  μ_p = Σ_{j=1}^k gap_{q_j}(c_j).

These are the same units as parent §5.2, which states margins per unit entry reach. Divide by
reach to convert.

### 2.2 Results

**Proposition 2.1 (cost) — T.**
* Given the frontier values, all margins cost one bottom-up max–sum pass plus one top-down
  accumulation pass. That is O(|trunk nodes of d's tree| · branching).
* The cost is independent of the number and size of the regions below the frontier.
* After a set S of regions changes, the exact new V needs only an **incremental** recomputation
  along the union of the root paths of S, using the stored V_q:
  O(|⋃_{p∈S} path(p)| · branching).

*Proof.* Both passes are standard. Unchanged subtrees keep their stored values. ∎

*E (S(4)).*
* Trunk: 2 streets. Frontier: 16 regions.
* Margins cost one pass over 31 trunk public nodes. A full best-response traversal of the game
  visits 511.

**Proposition 2.2 (single-region tightness) — T, E.**
* If only U_p changes, by δ ≥ 0: V(U + δ·e_p) = V(U) + [δ − μ_p]_+ **exactly**.
* For δ < 0: δ ≤ ΔV ≤ 0.

*Proof.*
1. At a sum node, an increment passes through unchanged.
2. At a d-infoset q, increasing child c by i ≥ 0 gives an increment of [i − gap_q(c)]_+.
3. Compositions satisfy [[i − a]_+ − b]_+ = [i − a − b]_+ for a, b ≥ 0.
4. For decreases, the max can switch to a sibling. That gives the bracket and no exact formula. ∎

*E.* 320 increases: max error 2.2·10⁻¹⁶. 320 decreases: all inside the bracket.

**Proposition 2.3 (interacting regions) — T, E.** For a set S of changes δ_p ≥ 0:
* **Sibling actions** (distinct children of a common d-infoset): the increments combine by **max**.
  Sub-additive: individually safe changes remain jointly safe at that node.
* **Common sum ancestor** (regions below a common defender or chance node under the same d-path):
  the increments combine by **sum** before the next max. Super-additive: individually safe changes
  (δ_p ≤ μ_p for each p) can be jointly unsafe.
* Consequently, **Σ_p [δ_p − μ_p]_+ is not an upper bound on ΔV.** Per-region margins are valid
  only singly. A joint decision needs Proposition 2.1's incremental pass, or Theorem 2.4.

*E.*
* Regions (1,1,0,0) and (1,1,1,1) of S(4) split at a solver node (public (1,1)).
* With δ = 0.6·μ each, neither moves V alone.
* Jointly, ΔV = +0.0181.

**Theorem 2.4 (budget allocation: sound independent acceptance) — T, E.**

*Construction.* Choose a tolerance ε ≥ 0. Define slacks top-down:
* s_root = ε.
* At a d-infoset q: s_{q·c} = s_q + gap_q(c).
* At a defender or chance node q: s_{q·c} = λ_q(c)·s_q, with λ_q ≥ 0 and Σ_c λ_q(c) ≤ 1.

*Claim.* If every changed region satisfies δ_p ≤ s_p, then V increases by at most ε.

*Proof.* Show by induction upward that every node's increment is ≤ s_q − gap_q(parent's choice),
or ≤ s_q at sum children:
* At a sum node, increments add: ≤ Σ_c λ(c)·s_q ≤ s_q.
* At a max node, new V_q = max_c (V_{q·c} + inc_c) ≤ max_c (V_{q·c} + s_q + gap_q(c)) = V_q + s_q. ∎

*Remarks.*
* With a single changed region and λ = 1 along its path, s_p = ε + μ_p, so Proposition 2.2 is
  recovered and the allocation is tight.
* With several regions, the λ choice is a policy decision (for example, split by expected re-solve
  frequency). Any choice is sound.
* This is the decoupling device for **multiple interacting frontier regions**: after one trunk
  pass, each region can be re-solved and accepted against its own s_p with no further coordination.

*E.* 2000 random allocations and perturbations: max(ΔV − ε) = 1.7·10⁻¹⁶.

### 2.3 Changing trunk strategies

**Proposition 2.5 (whose trunk matters) — T.**
* **d's own trunk strategy:** d's caps and margins do **not** depend on it, because V is a maximum
  over d's plans.
* **Defender's trunk strategy and chance:** these enter as the counterfactual weights w(p) at the
  frontier. They change both the frontier values U_p(w) and the margins.

When seat i's trunk changes, therefore, only the caps that certify seat −i's best response
(d = −i) need revisiting.

**Proposition 2.6 (margin drift) — T, E.**
* *Hypothesis.* Frontier values are the exact best-response values of d's subtree below p, as
  functions of w, and conditional values per defender history are bounded by U.
* *Bound.* Let q_1(p) be the topmost d-infoset on p's path, and F(q_1) the frontier regions
  below it. For defender weights w and w′,

  |μ_p(w′) − μ_p(w)| ≤ 2U · Σ_{p′ ∈ F(q_1(p))} ‖w′(p′) − w(p′)‖_1 .

*Proof.*
1. μ_p = V_{q_1} − (the best plan value through p within q_1's subtree), because there is no
   d-infoset above q_1 and the chain of gaps telescopes.
2. Both terms are maxima of linear functions of the leaf weights with coefficients in [−U, U],
   hence U-Lipschitz in ℓ_1.
3. Take the difference. ∎

*E.* 300 random trunk perturbations (η ≤ 0.2):
* max |Δμ| / bound = 0.074, so the bound is valid but loose (by about 13×).
* 6 (trial, region) pairs had a margin halve, i.e. caps computed at the old trunk would be stale.

**Validity condition (T): what C6 transport must respect.**
1. A margin or slack computed at defender trunk strategy σ is a valid acceptance threshold at σ′
   only after one of:
   * recomputation (one trunk pass, Proposition 2.1); or
   * subtraction of the Proposition 2.6 drift.
2. The drift bound is cheap, needing the weight changes only, but is loose by about 13× on S(4).
3. Recomputation is exact and costs a trunk pass.

When to do which is C6's policy question, and is not addressed here.

### 2.4 Assumptions specific to §2

* Frontier values must be **upper bounds** for the certificate direction (exact values, caps, or
  upper interval endpoints). Lower ends certify nothing (parent §5.1).
* Margins computed from *estimated* frontier values (network means) are heuristics. They become
  sound only when combined with upper ends: the margin of the upper-end vector certifies
  deterrence.
* Zero-weight regions (w(p) = 0) have U_p = 0 in counterfactual units. Their margin is inherited
  from the path, and the cap applies to every selection there (parent row 11).

---

## 3. Nested compositional caps: a worked example

### 3.1 Range-robust caps (the missing validity condition) — T

Parent Lemma 4.1 composes caps that are **typed best-response values at the certification
reach**. They are degree-1 in the defender's reach (parent class (b)), so they are not valid when
the defender's strategy *above* a certified region changes. This is the normal situation when an
outer region is re-solved. Two range-robust replacements follow.

**Per-history caps.** For each defender history h at region root r (or defender type X),
κ_h(r) = max over d's plans of d's value **conditional on h**.
* This costs one best-response pass per history, or one pass of a "d sees h" relaxation.
* Then V_r(w) ≤ Σ_h w_h·κ_h(r) for all w, because a max of sums is ≤ the sum of maxes.
* Valid for **every** upstream reach, as long as the defender's strategy *inside* r is unchanged.
* Loose by the value of d's information about h.

**Sublinear envelope — T.**
* V_r(w) is convex (a max over d's plans of linear functions) and positively homogeneous of degree
  1. It is therefore **sublinear**: V_r(Σ_i λ_i w_i) ≤ Σ_i λ_i V_r(w_i) for λ ≥ 0.
* Store the per-history points (e_h, κ_h) and the certification point (w_0, V_r(w_0)). Then for
  every w:

  V_r(w) ≤ cap_r(w) := Σ_h w_h κ_h − λ*(w) · (Σ_h w_{0,h} κ_h − V_r(w_0)),
  λ*(w) = min_{h : w_{0,h} > 0} w_h / w_{0,h} .

* This closed form is the LP min{Σ_i λ_i V_i : Σ_i λ_i w_i = w, λ ≥ 0}. The LP's coefficient on
  λ_{w_0} is ≤ 0, so it maximizes λ_{w_0} subject to w − λ w_0 ≥ 0.
* Properties:
  * **exact** on the ray through w_0;
  * **never worse** than per-history caps;
  * evaluates in O(|histories|).
* It degrades to the per-history caps when w zeroes a history that w_0 had positive. Low-mass
  fragility reappears exactly where parent part 1 predicts.
* More stored points tighten the bound further. The LP form is in `c5_caps.py:envelope`.

**Lemma 3.1 (nested composition stays sound) — T.**
1. If inner regions carry valid upper-bound points (κ or envelope), an outer region's points
   computed with the inner caps as leaves are valid upper-bound points.
2. Hence the outer envelope is a valid cap.

*Proof.* The max–sum is monotone in leaf values (parent row 12). Each stored point is an upper bound
of the true V at that weight. Sublinearity of the true outer V then gives the envelope bound. ∎

### 3.2 The example: E

**Game.** S(4): the solver (seat 0) holds a private type X with prior (0.45, 0.55). There are 4
streets of (solver acts, exploiter acts), with binary actions. The exploiter sees public actions
only. Leaves pay U[X, public] ∈ [−1, 1]. The public tree has 511 nodes.

**Nesting** (all regions are public subtrees):
* **R0:** root.
* **R1:** after street 1 = (0, 1). Contains streets 2–4.
* **R2:** the 4 street-3 roots inside R1 (16 in the whole game). Contains streets 3–4.
* **R3:** the street-4 roots.

**Certification (once, earlier).** R3 caps (per-type and envelope points) are computed first. R2
points are computed with the R3 caps as leaves (Lemma 3.1).
* Cost: 1680 node visits.
* Soundness against the exact best response at random reaches: envelope − exact ∈ [0, 0.164]
  (lower end −6·10⁻¹⁷).

**Decision.** The solver's street-2 strategy inside R1 is changed (400 random changes). Since only
the solver changed, NC changes only through the exploiter's best response (Proposition 2.5). The
change is accepted iff the cap-based exploiter value satisfies V̂ ≤ V_old + ε, with ε = 0.002.
V̂ is computed by:
1. a best-response pass over R1's street 2, stopping at the R2 roots, where cap_r(w) is evaluated
   at the **new** reaches;
2. recombination up the root path with the stored sibling values. Siblings outside R1 are
   unaffected, because their solver weights did not change.

| caps | accept | reject (truly unsafe) | reject (conservative) | unsafe accepted | soundness violations | visits per decision |
|---|---|---|---|---|---|---|
| per-type only | 0 | 4 | 396 | 0 | 0 | 9 |
| sublinear envelope | 327 | 4 | 69 | 0 | 0 | 9 |

Full traversal costs 511 visits per decision. R1's subtree alone has 127 public nodes.

**What the example demonstrates.**
1. **Soundness (T, E).** V_true ≤ V̂ always. Therefore "accept ⇒ the exploiter gains at most
   ε", for every change that respects the validity conditions:
   * the solver's strategy inside each certified R2 is unchanged;
   * the caps are evaluated at the new reach;
   * sibling values are recomputed if their weights moved.
2. **No descendants visited.** No certified descendant is visited: 9 nodes against 511. The R2
   and R3 subtrees are never entered after certification.
3. **Usefulness depends on range-robustness (E).** Per-type caps, which are the obvious
   range-robust choice, are sound but rejected every change. The envelope's certification point
   made 82% of changes acceptable. The 69 conservative rejections are changes that move reach far
   from w_0 in ratio, where the envelope relaxes toward per-type caps.
4. **Margins absorb changes.** Many accepted changes have V_true − V_old = 0 exactly. R1 lies
   partly below non-chosen exploiter actions, so the trunk margins (§2) absorb the change. This is
   the §2 and §3 interaction in a single pass.

### 3.3 Assumptions and limits specific to §3

**Required.** These are the validity conditions; violating one voids the cap:
* the defender's strategy is unchanged inside each region whose cap is reused;
* caps are evaluated at the post-change reach;
* stored sibling values are reused only where their defender weights are unchanged. Otherwise use
  Proposition 2.6's drift bound, or recompute.

**Not shown.**
* Per-history caps need one pass per defender history at certification. With large type spaces,
  use the "d sees h" relaxation pass (one traversal) instead; it is equally sound and possibly
  looser.
* How often to refresh w_0 is C6.

**One fixture.** The acceptance rate (327/400) is a property of S(4) seed 7 and the change
distribution. It is not a general efficiency claim.

---

## 4. Fixture specifications for `claude/native-adversarial`

All three specs are deterministic and minimal, and can be ported to the native oracles
(`ExactContinuation`, `Local.check`, the S5b running bound). This branch does not push to the
adversarial branch.

| # | Fixture | Oracle | Assertions |
|---|---|---|---|
| F1 | G2, seed 3. Two-stage trunk and continuation, both seats act in both. 4 boundaries | Exact LP continuation; exact best response of both seats | (a) Theorem 1.1 certificate ≥ NC in all four modes, every sampled T. (b) Δ ≡ 0 for cross and shared-cross. (c) Identity 1.3 to 1e‑12·W. (d) Own and shared mismatch/W > 0.05 at T = 800 (pinned, *expected*). (e) Own and cross trunk trajectories bitwise identical |
| F2 | S(4), seed 7, frontier at public length 4 | Max–sum trunk best response | (a) Proposition 2.2 exact for δ ≥ 0 (1e‑12) and bracketed for δ < 0. (b) Super-additive pair (1,1,0,0) + (1,1,1,1): each at 0.6μ gives ΔV = 0, jointly +0.0181. (c) Theorem 2.4 under random λ. (d) Drift ratio ≤ 1 |
| F3 | S(4) nested, R1 = (0,1), R2 = public length 4, R3 = length 6 | Full best-response traversal | (a) V_true ≤ V̂ for all changes. (b) Zero unsafe acceptances. (c) Visits(cap-based) ≪ visits(full), with no visit to any R2 or R3 node after certification. (d) Envelope acceptance > per-type acceptance |

---

## 5. Status

| Result | Label |
|---|---|
| Cross and shared-cross spec (§1.2, §1.3); pairing rule (C); boundary terms | T |
| Theorem 1.1 (certificate with exact mismatch Δ) | T, E |
| Identity 1.3 (alternation residual with exact solves) | T, E |
| Convergence of cross accumulation given Ω/W → 0; Ω/W → 0 under vanishing weighted step | C |
| Ω/W → 0 for PDCFR+ on the concave–convex equilibrium-leaf trunk | J (open; #88 lookahead question) |
| Own and shared certificates do not decay (fixture G2) | E |
| Own-solve NC convergence | J (unchanged) |
| Mechanism: selection jumps drive Δ | C |
| Propositions 2.1–2.3, 2.5, 2.6; Theorem 2.4 | T, E |
| Sublinear envelope, Lemma 3.1, nested acceptance soundness | T, E |
| Acceptance-rate and visit numbers | E (one fixture) |
| Mode defaults (cross versus shared-cross); λ policy | R |
