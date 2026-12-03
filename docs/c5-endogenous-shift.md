<!-- SPDX-License-Identifier: BSL-1.0 -->
# C5 (part 1). Teacher-conditioned accuracy, endogenous belief shift, and deployment exploitability

This is mathematical research stacked on C4 (#95); no production code is changed. Labels:
**T** theorem with proof, **C** conditional or candidate, **H** heuristic diagnostic,
**E** executed check. The executable file is `research/c_series/c5/c5_shift.py` (numpy only; about
2 s).

## 0. Motivation and setting

The LP3 Phase B observation is H: we have only the reported numbers, not a re-analysis.
* Seed 0, with a frozen teacher and 64 more fits: teacher-conditioned 0.86 mBB/hand,
  own-strategy deployment 4.30.
* Seed 42 reached 0.99 in all contexts at one checkpoint.

The question is whether a small teacher-conditioned score says anything about deployment.

**Setting:**
* A two-player zero-sum EFG with perfect recall and public states s, with payoffs in [−U, U].
* A belief-conditioned map f gives each infoset I ∈ s a policy f(I; β(s)). Here
  β(s) = (β_0(s), β_1(s)) are the *normalized* ranges (posteriors over private types) at s,
  under the convention SoG uses (`docs/sog-aligned-objectives.md`). Unnormalized ranges
  r_j(s, t) = Σ_{h∈s, type t} π_c(h)·π_j(h) have mass m_j(s) = ‖r_j(s)‖₁.
* **Teacher-conditioned profile:** π^T(I) := f(I; β^T(s)), where β^T are the frozen teacher's
  ranges. It is a fixed profile.
* **Own-strategy profile:** π^O(I) := f(I; β^{π^O}(s)). This is well defined forward, because the
  ranges at s depend only on the policies at ancestors of s. It is the deployment that is
  actually scored.
* The teacher-conditioned score is NC(π^T); the deployment score is NC(π^O). Here
  NC = NashConv. The repository reports half-NashConv, and every statement below is invariant
  under that factor.

## 1. Strategic weights versus reach weights

**Lemma 1 (strategic Lipschitz bound) — T.** For any two profiles σ, σ′,

  NC(σ′) ≤ NC(σ) + 2U·(Ω_0(σ, σ′) + Ω_1(σ, σ′)),
  Ω_j(σ, σ′) := max_{τ pure plan of player 1−j} Σ_{I∈𝓘_j} π_c(I)·π^τ_{1−j}(I)·π^σ_j(I)·TV(σ_j(I), σ′_j(I)).

*Proof.*
* NC(σ) = max_τ u_0(τ, σ_1) − min_τ u_0(σ_0, τ). So NC(σ′) − NC(σ) ≤ max_τ[u_0(τ, σ′_1) − u_0(τ, σ_1)]
  + max_τ[u_0(σ_0, τ) − u_0(σ′_0, τ)].
* Couple the play of (τ, σ_1) and (τ, σ′_1) maximally at each infoset of player 1. The two paths
  separate at I with probability at most Pr_{τ,σ_1}(reach I)·TV_I, and each path meets an infoset
  at most once. So the terminal distributions differ by at most Σ_I π_c π^τ_0 π^σ_1(I)·TV_I in
  total variation, and the utilities by 2U times that. ∎
* E: the bound holds on 860 random profile pairs (entry, half-street, Kuhn). It is exactly tight
  on the two toy games.

**The weight that matters is ω_j(I) = π_c(I)·π_j(I)·max_τ π^τ_{1−j}(I):**
* chance reach,
* own reach of the policy that changed,
* and the **exploiter's** reach, which can be 1.

A training objective weighted by on-policy (teacher) reach uses π_c·π^T_0·π^T_1 instead.

**Proposition 2 (reach weight versus strategic weight) — T.** The ratio ω_j(I)/(on-policy reach)
= 1/π^T_{1−j}(I) is unbounded. At states the opponent rarely enters it is large, and at states
the teacher never enters it is infinite. Two consequences:
* **Reach-weighted objectives place no mass where deterrence lives.** Any objective of the form
  Σ_I π^T_c π^T_0 π^T_1(I)·loss(I) is invariant to the policy at states with zero opponent teacher
  reach.
* **Local (ranged) saddle gaps are degree-1 homogeneous in the rival's mass.** The counterfactual
  regret of player j at I scales with π_{1−j}(I). A ranged gap ≤ ε therefore certifies nothing for
  rival types of zero or near-zero range. This is the formal content of S4's "zero range is a
  selection, not a limit": a ranged gap of 1.5e‑8 coexisted with a 4.5 BB zero-range selection.

## 2. No transfer in general: two minimal counterexamples

### 2a. Zero teacher reach (entry deterrence) — T, E

**Game D.**
* Chance deals P1 a type H or L with probability ½ each.
* P1 chooses Stay, worth 1.5 (H) or 0 (L), or Enter.
* After Enter, P2 sees only that P1 entered, and chooses Fight (P1 gets +2 if H, −2 if L) or
  Accommodate (P1 gets +1).

**Equilibria.**
* P1 never enters, and P2's Fight probability satisfies φ ∈ [1/3, 1/2]: H needs 2φ + (1−φ) ≤ 1.5,
  and L needs −2φ + (1−φ) ≤ 0.
* The public state E has **zero teacher reach**.
* P2's posterior-optimal local response is Fight iff P(H | E) < 3/4. At every posterior other
  than 3/4 it is pure (φ ∈ {0, 1}), and *neither deters*.

**Construction.**
* f_P1 enters with errors ε_H, ε_L.
* f_P2(I; β) is any map with f_P2(convention for zero range) ∈ [1/3, 1/2]; the teacher-conditioned
  input at E is the zero range.
* Then NC(π^T) = O(ε). In the run, NC(π^T) = 0.75·max(ε) or smaller.

**Deployment.**
* Under π^O the input at E is the posterior ε_H/(ε_H + ε_L). This can be *any* value in [0, 1],
  independently of how small ε is.
* NC(π^O) ≥ 1/4 whenever f_P2 is not deterring at that posterior. Examples are the posterior-optimal
  map and a smooth logistic map (0.49 worst case).

| ε_H | ε_L | posterior | NC(π^T) | NC(π^O) | ratio |
|---|---|---:|---:|---:|---:|
| 1e‑2 | 1e‑2 | 0.50 | 7.5e‑3 | 0.258 | 34 |
| 1e‑6 | 1e‑6 | 0.50 | 7.5e‑7 | 0.250 | 3.3e5 |
| 3e‑8 | 1e‑8 | 0.75 | 2.5e‑9 | 0.250 | 1.0e8 |
| 1e‑9 | 0 | 1.00 | 2.5e‑10 | 0.500 | 2.0e9 |

**Theorem 3 (no transfer at zero reach) — T.** For every ε > 0 there is a map f with NC(π^T) ≤ ε
and NC(π^O) ≥ 1/4 in Game D. This holds even when f_P2 is continuous in β. So small
teacher-conditioned error **can coexist with arbitrarily large relative deployment error**.

The cause is structural:
* The normalized range β = r/‖r‖₁ is **degree-0 homogeneous**, and so discontinuous at r = 0.
  Every neighbourhood of the zero range contains every posterior.
* No regularity of f(·; β) in β can repair a discontinuity of the input map
  r ↦ r/‖r‖₁ at r = 0.

Two necessity statements follow:
* **The bad posteriors carry no teacher-weighted loss.** P2's error at E has zero weight under any
  teacher-reach-weighted loss (Proposition 2), and P1's error is ε. So no bound of the form
  NC(π^O) ≤ NC(π^T) + Φ(teacher-weighted error) can hold with finite Φ when such states exist.
* **Density ratios are unavoidable for belief-accuracy transfer.** Any guarantee based on
  accuracy of f *at teacher beliefs* needs control of the deployed-to-teacher range ratio. That
  ratio is infinite here.

### 2b. Interior reach, Lipschitz maps — T, E

**Game B (half-street bluff).**
* Chance deals P1 a type H or L with probability ½ each.
* P1 checks (H +1, L −1) or bets.
* After a bet, P2 folds (P1 gets +1) or calls (H +2, L −2).
* Equilibrium: H always bets, L bluffs with probability 1/3, P2 calls with probability 2/3, and
  P(H | bet) = 3/4. The teacher mass at the bet state is 2/3.

**Construction.** Take f_L(h) = clip(2/3 − L(h − 3/4)), and let P1 bluff 1/3 + ε.

| L | ε | NC(π^T) | NC(π^O) | ratio |
|---:|---:|---:|---:|---:|
| 1 | 1e‑5 | 5.0e‑6 | 7.8e‑6 | 1.6 |
| 10 | 1e‑5 | 5.0e‑6 | 3.3e‑5 | 6.6 |
| 100 | 1e‑5 | 5.0e‑6 | 2.9e‑4 | 57 |
| 1000 | 1e‑5 | 5.0e‑6 | 2.8e‑3 | 564 |

The ratio grows like 1 + 0.56L, which matches the factor in Theorem 4 below (|∂h/∂ℓ| = 9/16).
So with **positive** teacher mass, the amplification is bounded by sensitivity × density ratio.

## 3. Sufficient conditions for transfer

**Lemma (normalization) — T.** For r, r′ ≥ 0 with ‖r‖₁ > 0:
‖r/‖r‖ − r′/‖r′‖‖₁ ≤ 2‖r − r′‖₁/‖r‖₁.

**Lemma (range drift) — T.** ‖r^O_j(s) − r^T_j(s)‖₁ ≤ Σ_{I ≺ s, I ∈ 𝓘_j} π_c(I)·π^T_j(I)·TV(π^O(I), π^T(I))
summed along the ancestors of s. This is the same coupling argument as Lemma 1, restricted to
player j's own sequence up to s.

**Theorem 4 (transfer with density ratio) — T.** Suppose f is L-Lipschitz from normalized ranges
(ℓ₁) to policies (TV) at every infoset. Then

  NC(π^O) ≤ NC(π^T) + 2U Σ_j Ω_j(π^T, π^O),  with TV_I ≤ 2L·Δ(s)/m^T(s),

where Δ(s) = Σ_j ‖r^O_j(s) − r^T_j(s)‖₁ and m^T(s) is the smaller teacher mass at s.
* By the range-drift lemma, Δ(s) is controlled by the TVs upstream, so the bound is a recursion
  over depth.
* With a_k := the maximal TV at decision depth k: a_k ≤ ε_k + (2L/m_min) Σ_{i<k} a_i. Errors can
  therefore compound like (1 + 2L/m_min)^depth. This is a worst-case **C**; it is not attained in
  the examples above.
* The factor 1/m^T is a *density ratio* (deployed range mass per teacher mass). It is infinite at
  zero-teacher-reach states, and Theorem 3 shows that this is not a proof artefact.

**Theorem 5 (transfer without global density ratios: typed robustness on low-mass states) — T.**
Fix a threshold m₀ > 0 and split public states into S_hi = {m^T(s) ≥ m₀} and S_lo.
* For each s ∈ S_lo and each rival infoset J that enters s, let κ_J ≥ 0 bound the *typed*
  best-response excess of the deployed policy at s:

  BRV_J(π^O restricted to s) ≤ BRV_J(π^T restricted to s) + κ_J,

  with counterfactual best-response values of the type entering s, against the subtree policy.
* Then

  NC(π^O) ≤ NC(π^T) + Σ_j max_τ Σ_{J∈F_lo,j} π^τ(J)·κ_J + 2U Σ_j Ω_j(π^mid, π^O)|_{S_hi},

  where π^mid uses π^O on S_lo and π^T elsewhere, and on S_hi the TV terms satisfy
  TV_I ≤ 2L·Δ(s)/m₀.

*Proof.* Substitute S_lo first. Changing player j's policy changes only the opponent's
best-response term of NC. That term increases by at most the exploiter-weighted typed excess,
because a best response is a maximum over children of sums, and each entering type's subtree
value rises by at most κ_J. Then substitute S_hi with Lemma 1 and Theorem 4, using the density
bound 1/m₀ there. ∎

Points about the result:
* **κ_J is a per-type quantity.** It does not depend on the posterior, and so not on how small the
  deployed or teacher mass is. Zero-reach states are covered exactly when the deployed policy
  deters *each* entering type. In Game D that means φ ∈ [1/3, 1/2] at every posterior.
  (E: the belief-robust map achieves NC(π^O) ≤ 1e‑9 at every posterior.)
* No global bound on the density ratio is required. The ratio is bounded by 1/m₀ only on S_hi,
  by construction.
* The price is a *uniform-in-belief* requirement on S_lo: typed accuracy, not ranged accuracy. A
  scalar ranged-accuracy statement (a range-averaged value or policy error) is degree-1 in mass
  and vanishes on S_lo, so it cannot supply κ_J. This makes the S-series constraint "scalar ranged
  accuracy does not imply typed accuracy" a theorem rather than a guideline.

**Corollary (degree-1 versus degree-0) — T.**
* Counterfactual values are degree-1 homogeneous in the rival range, so errors in them vanish
  continuously as the mass goes to 0.
* Policies and conditional values are degree-0 homogeneous, so they are discontinuous at zero
  mass.

So the quantities that transfer to zero-reach states are typed best-response or CFV *bounds*
(per-type caps, gadget constraints), not belief-conditioned policies.

## 4. Relation to growing-tree CFR, frontier replacement, warm starts and selective re-search

The approximate-feedback machinery of C4 applies with frontier evaluation errors as the δ_t of C4.
The rows above the frontier see ĝ = g + e. The regret-approximation term is
ε_reg = max_z Σ_t w_t⟨z, −e_t⟩, and it is driven by *typed, centred* frontier errors at the
*iterate's* ranges. Four consequences:

1. **Endogenous evaluation ranges — T.** The ranges at which the evaluator is queried are the
   iterate's own β_t, not the teacher's. This is the search-time analogue of π^O. Theorem 3 applies
   within a search: at frontier states with zero or tiny rival mass, the evaluator's *policy-like*
   outputs are unconstrained. Its typed CFV outputs are degree-1 and safe in the sense of the
   corollary.

2. **Warm starts and weighting — T.** Suppose the typed frontier error is η_in while β_t stays in
   a covered set, and η_out before iteration τ. Then ε_reg/W_T ≤ η_in + (W_τ/W_T)(η_out − η_in),
   with W_τ/W_T = (τ/T)^{γ+1}(1 + o(1)). With γ = 5, a cold-start transient of τ = T/4 contributes
   at most 2.4e‑4·(η_out − η_in).
   * A warm start shrinks τ.
   * The averaging weight suppresses early out-of-distribution errors.
   * **Neither removes a persistent shift.** If the converged iterate's own ranges differ from the
     training ranges (the LP3 situation), the floor is the evaluator error *at the own-strategy
     fixed point*.

3. **Frontier replacement — C.** Suppose a frontier state is replaced by an expanded subtree at
   iteration τ.
   * The prefix regrets keep Σ_{t<τ} w_t·e^{old}_t. Its contribution to average NC is at most
     (W_τ/W_T)·η_old. This is provable via the C4 regret split.
   * The new rows' averages start at τ. A deployment that remains a best-response certificate
     needs the values used before τ to be *upper bounds on the typed best-response values* of the
     continuation that is finally deployed. This is CFR-D's consistency requirement.
   * Otherwise only the provisional-value term above is controlled.
   * This explains S4's negative result 1: re-solved deployment breaks the consistency, while the
     accumulated CFR-D deployment preserves it and converges.

4. **Selective re-search triggers — T (corollary of Theorem 3).** Consider any trigger whose
   priority is bounded by a multiple of on-policy reach or of the ranged gap. In Game D it never
   fires at E, so NC(π^O) stays ≥ 1/4.
   * Triggers must use strategic weights ω (exploiter reach × own reach × chance) times *typed*
     excess (best-response or CFV caps).
   * This matches S4's observation that the d5 boundary state lost deterrence at reach ~1e‑3,
     with an apparently converged ranged gap.

**Selective reductions — C.**
* Reducing depth or iterations at a state is safe for exploitability exactly when the reduced
  solve still satisfies the typed caps of Theorem 5 for every entering rival type.
* A reduction rule based on reach (prune states the current iterate rarely reaches) is unsafe for
  the same reason as item 4.

**Local saddle gap versus leaf evaluation error — T.** They enter different terms:
* The *leaf evaluation error* is a feedback error. It enters ε_reg and the budget term (C4).
* The *local saddle gap* of a nested solve is a ranged quantity (Proposition 2). It bounds the
  regret term only for ranged types.
* A complete certificate needs (i) small leaf error in typed, centred, plan-weighted form, and
  (ii) typed caps for low-mass types.

## 5. What the LP3 numbers do and do not show (H)

These are diagnostics, not proofs, and they require no new calibration sweep.
* **No contradiction.** The gap of 4.30 − 0.86 for seed 0 is consistent with either mechanism:
  Lipschitz amplification at moderate teacher mass (§2b), or low-mass or zero-reach states that the
  deployed policy enters (§2a). Seed 42 matching across contexts shows only that its own-strategy
  fixed point stays near teacher beliefs where it matters. It is not evidence of typed robustness.
* **Exact attribution from existing checkpoints (cheap, provable).** Substitute one public state at
  a time. Replace π^O's rows at s by π^T's rows, in topological order, and recompute NC. The
  differences telescope exactly to NC(π^O) − NC(π^T), and each term is bounded by 2U·Ω_s. S4's
  "substitution gain" already implements the per-state step.
* **Mechanism labels per state (H).** For each state, record:
  * the teacher mass m^T(s) and the deployed mass;
  * the posterior shift ‖β^O − β^T‖₁ and TV(π^O, π^T);
  * the strategic weight ω (by one sequence-form DP per player, as in `plan_max`).

  Large gain with m^T ≥ m₀ indicates Lipschitz amplification. Large gain with m^T < m₀ (or 0)
  indicates the deterrence failure of §2a.
* **Typed deterrence check (cheap).** At the flagged low-mass states, compute each entering rival
  type's best-response value against π^O versus π^T (κ_J of Theorem 5). These are subtree best
  responses at a handful of states, not a sweep.

## 6. Status

| Result | Label |
|---|---|
| Lemma 1 (strategic Lipschitz bound, exploiter weights) | T, E (tight on toy games) |
| Prop. 2 (reach versus strategic weight; ranged gaps degree-1) | T |
| Theorem 3 (zero-reach counterexample; arbitrarily large ratio; density ratios unavoidable for belief-accuracy transfer) | T, E |
| §2b interior Lipschitz amplification | T, E |
| Theorem 4 (transfer with density ratio) | T; depth compounding is a worst-case C |
| Theorem 5 (no global density ratio: typed caps on low-mass states) | T |
| Corollary (degree-1 CFVs transfer; degree-0 policies do not) | T |
| Warm-start and weighting bound; trigger impossibility | T |
| Frontier replacement certificate (CFR-D consistency) | C |
| Selective reductions | C |
| LP3 attribution procedure | H (exact telescoping identity; mechanism labels heuristic) |

**Hand-off to C6.** Theorem 5 reduces deployment safety at low-mass states to per-type caps κ_J.
C6's question becomes how to obtain *conservative* κ_J from neural typed CFV outputs and compact
commitments, without exact full-subtree checks.
