<!-- SPDX-License-Identifier: BSL-1.0 -->
# C5 (part 2). S1–S6 proof audit, the high/low-mass transfer theorem, typed continuity, compositional caps, and CFR-D consistency

This is mathematical research stacked on C4 and C5 part 1 (#95). #88 is untouched, no code is
changed, and no calibration is run.

**Labels.**
* **T**: theorem with proof.
* **C**: conditional result, or a proof with a stated gap.
* **J**: conjecture.
* **E**: executed check.
* **I**: implementation or test claim (verified by the S-series tests, not re-proved here).

**Executables** (numpy only, about 2 s each, in `research/c_series/c5/`):
* `c5_shift.py`: part 1.
* `c5_part2.py`: this note.
* `cfrd_alternation.py`: §6.

**Scope split.** ChatGPT owns C6 certificate transport, invalidation, selective repair and
adaptive-search convergence. This note supplies the C5 lemmas they rest on.

## 1. S1–S6 proof audit

Sources: `docs/native-search.md` on `claude/native-search-s6`, and the adversarial branch
`claude/native-adversarial` (3414160).

| # | Claim (section) | Status | Audit note |
|---|---|---|---|
| 1 | Boundary contract: typed evaluators return v = B/M; the engine re-weights by c·x_{1−s}; values are invariant to positive rescaling of either range (S1) | T | Scaling one range scales every continuation payoff uniformly, so the equilibrium set and the conditional typed values are invariant. Invariance holds under **scaling**, not under changes of direction (§3). The contribution M·v is degree-1 and continuous whenever \|v\| ≤ U. |
| 2 | Zero counterfactual mass is ignored; zero own range with M > 0 is used and "prices an off-support deviation" (S1) | T | This is exactly class (c) of §3. The priced value is a best response against a *selected* continuation, so it is not a function of the ranges alone. |
| 3 | "Zero range is a selection, not a limit"; "solver tolerance certifies nothing about zero/near-zero-range types" (S1) | T | Part 1, Proposition 2: ranged gaps are degree-1 in own-type range. §3(c): typed best-response values of the selected equilibrium are discontinuous, and E §3 shows the jump. |
| 4 | Complete-strategy average = behavioural strategy of the average realization plan; zero-weight rows are harmless (S2a) | T | With one clock, A(I,a) = Σ_t W_t x^t(I,a), so σ̄ = x̄(I,a)/x̄(I) (Kuhn's theorem). A row with x̄_i(I) = 0 affects no payoff and no best response against σ̄_i, because best responses depend on σ̄_i only through x̄_i. The exception (per-row clocks) is correctly flagged. |
| 5 | Performance-difference identity BR_i − u_i = Σ_I x_i(I)[max_a Q^BR(I,a) − Σ_a σ(a\|I)Q^BR(I,a)] (S2a) | T | Holds with x_i the *deployed* own reach, Q^BR the counterfactual action values under the best-response continuation, and a best response that is sequentially optimal at every row. It is the standard swap form of the performance-difference lemma. |
| 6 | "Hand-off error is not selection"; re-solving at averaged ranges is unreliable (S2a) | E + T (mechanism) | The mechanism is §6: a re-solve breaks CFR-D consistency (condition C fails), whereas the accumulated deployment preserves it. |
| 7 | Provisional evaluation is "exact for the committed trajectory" (S3c A) | T (bookkeeping) | True as stated: the committed regrets, averages and values are those actually used. It is **not** a quality claim: acceptance by ranged gap ≤ τ leaves typed errors unchecked (row 10). Exploitability *soundness* is unaffected under the conditions of §6 (Theorem 6.1). |
| 8 | Carrying approximate accumulators across a corrected horizon is harmful; transfers are heuristic (S3c B) | E; refined by T | §6.3 gives the exact conditions (R1)–(R3). `cold` and `policy` are fresh runs (trivially consistent). `compatible` and `all` violate (R3), because the new rows' numerators are missing. `average` satisfies (R2)–(R3), and is a **conditional theorem** given (C) before τ, not merely a heuristic. Its poor empirical results reflect a loose bound, not unsoundness. |
| 9 | Substitution gain at obs 50/53; pairs mostly substitutable, rarely super-additive (S3a) | E; clarified by T | §7: cumulative substitutions telescope exactly; independent gains do not, and they can sum to 0 or to twice the total. |
| 10 | The ranged criterion misses typed errors (S4b) | T | Part 1, Proposition 2 (degree-1 in own-type range). The S4b controls are exact instances. |
| 11 | "Zero-range types: no direction exists for them, so a reference-free criterion cannot decide their values" (S4b) | **Qualified** | It is true that their *values* are a selection. False as a *safety* statement: a reference-free typed criterion exists **relative to the trunk**. A zero-range type is safe iff its best-response value stays below its trunk incentive cap (§5.2), which needs one trunk best-response pass and no reference continuation. Counterexample to the stronger reading: E §5 (entry game: the cap 1.5 for H and 0 for L decides deterrence for every selection). |
| 12 | Monotone commitment: d's global best response is non-decreasing in each CFV_b(c), so caps U bound it (S5b) | T | Best-response values are maxima of sums with nonnegative reach coefficients. §4 extends this to nested caps. The test reproduces `best_responses` to 1e‑13. |
| 13 | Running bound ≥ values against the averaged continuation, by convexity (S5b) | T | The typed best-response value is convex (a max of linear functions) in r's realization plan, and CFV is linear in it. Averaging with the oracle's fade and realization weights is Jensen. Equality holds after one round. |
| 14 | Fixed-trunk guarantee BR_d(reconstruction) ≤ BR_d(oracle); running certificate ≥ oracle best response (S5b) | T | Follows from 12 and 13. |
| 15 | "Interior deterrence becomes indifference" (S5b) | E | Consistent with max-margin gadgets: caps are met with equality. Not a theorem. Avoiding it needs strict incentive caps, i.e. a positive margin (§5.2). |
| 16 | Neural mode 4: accept value-head values when within τ of the candidate's exact typed best-response values "with the gap weighting" (S6b) | **C** | Range-weighted closeness inherits row 10: it does not control zero- or low-range types. It is sound only if the values are then used as *upper bounds* in (C) (§6). Otherwise it is a heuristic. |
| 17 | Neural + LP deployment: keep the neural continuation per (state, seat) only if its exact typed values meet the running commitment; the certificate is d's trunk best response with the running bound (S6c) | T | An instance of rows 12–14 with an exact post-check. Sound. |
| 18 | "The network adds nothing over the commitment LP for deployment; uncorrected it is unsafe" (S6c) | E; explained by T | Part 1, Theorem 3: zero-reach deterrence failure under own-strategy ranges. LD6 obs 2 and Leduc obs 53 are instances. |
| 19 | Rescaling defect at subnormal range maxima (adversarial branch) | I (defect) | Numerical, not mathematical. The fix x/top is exact. No proof claim is affected. |
| 20 | Implicit: the accumulated (CFR-D) deployment converges under alternation with own-solve accumulation (S1–S2) | **C / J** | §6.2: an a-priori bound holds up to a measurable mismatch term Δ. Cross accumulation removes the mismatch exactly (T). E: in the half-street cut both converge, with a negligible difference. Unconditional convergence of own-solve accumulation is a **conjecture**. |

No S1–S6 claim labelled as a theorem in the source was found false. The qualifications are rows 11,
16 and 20, and row 8 can be upgraded.

## 2. The high/low-mass transfer theorem (formal)

**Assumptions:**
* **(A1)** Finite two-player zero-sum EFG with perfect recall. Terminal payoffs to player 0 lie in
  [−U, U]. Units are the repository's: Leduc in BB (multiply by 1000 for mBB), toy games in native
  units. Every bound below is homogeneous of degree 1 in U.
* **(A2)** Public states partition the infosets. At public state s, r_k(s) ∈ ℝ^{T_k(s)}_{≥0} is
  seat k's unnormalized range:

  r_k(s,t) = Σ_{h∈s, type_k(h)=t} π_c(h)·π_k(h),

  with mass m_k(s) = ‖r_k(s)‖₁. The normalized range is β_k = r_k/m_k for m_k > 0, and a fixed
  convention c_k(s) otherwise.
* **(A3)** Belief-conditioned deployment: π(I) = f(I; β_0(s), β_1(s)) for I ∈ s.
  * Teacher σ^T has ranges r^T.
  * Teacher-conditioned profile: π^T(I) = f(I; β^T(s)).
  * Own-strategy profile: π^O(I) = f(I; β^{π^O}(s)).
  * Teacher-conditioned policy error: e_I := TV(π^T(I), σ^T(I)).
* **(A4)** For s ∈ S_hi := {s : min_k m^T_k(s) ≥ m₀}, f(I; ·) is L-Lipschitz from Σ_k‖·‖₁ to TV.
  There is no assumption on S_lo := complement.

**Structural fact (T).** Masses are non-increasing along the public tree, so S_lo is downward
closed. Every ancestor of a high state is high, and π^O, π^T differ above a high state only
through high states.

**Lemmas (T):**
* **(L1)** NC(σ′) ≤ NC(σ) + 2U·Σ_j Ω_j(σ, σ′), with
  Ω_j = max_τ Σ_{I∈𝓘_j} π_c π^τ_{1−j} π^σ_j(I)·TV_I (part 1, Lemma 1).
* **(L2)** Normalization: ‖r/‖r‖ − r′/‖r′‖‖₁ ≤ 2‖r − r′‖₁/‖r‖₁.
* **(L3)** Range drift: ‖r^A_k(s) − r^B_k(s)‖₁ ≤ 2Σ_{I≺s, I∈𝓘_k} π_c·π^B_k(I)·TV(A(I), B(I)). Here
  I ≺ s means I lies on a path to s, and the reach is restricted to those paths.
  E: tight (min slack 0) on 300 random Kuhn pairs.
* **(L4)** Typed substitution: changing seat j's policy only inside subtrees rooted at a set of
  public states increases NC by at most Σ over the rival's entering infosets J of the maximum,
  over exploiter plans, of π^τ(J)·[B_J(new) − B_J(old)]_+, in counterfactual units. E: 3000
  random pairs.

**Theorem 2.1 (high/low transfer) — T.** Under (A1)–(A4),

  NC(π^O) ≤ NC(π^T) + K_lo + 2U·Σ_j max_τ Σ_{I∈𝓘_j∩S_hi} π_c(I)·π^τ_{1−j}(I)·π^T_j(I)·a_I,

with:
* **K_lo** := Σ_j max_τ Σ_{J} π^τ(J)·κ_J, where J ranges over the rival infosets entering the
  topmost low states of seat j's subtrees, and
  κ_J := [B_J(π^O on the low subtree) − B_J(π^T on it)]_+ in counterfactual units (chance and
  seat-j reach under π^T above s included);
* **a_I** := TV(π^O(I), π^T(I)) for I in high states, satisfying the recursion

  a_I ≤ (4L/m₀)·Σ_k Σ_{I′≺s(I), I′∈𝓘_k} π_c π^{σ^T}_k(I′)·(a_{I′} + e_{I′}).

  Hence, with D the high-state public depth and E_D := max_s Σ_k Σ_{I′≺s} π_c π^{σ^T}_k(I′)·e_{I′}
  (the **teacher-reach-weighted** cumulative teacher-conditioned error),

  a_I ≤ (4L/m₀)(1 + 4L/m₀)^{D−1}·E_D.

*Proof.*
* Substitute the low states first. By (L4), and because high states lie above low ones, this
  costs at most K_lo.
* Then substitute the high states. Apply (L1) with σ = π^{mid}. Above high states its reach equals
  π^T, by the structural fact.
* For I in a high state s: π^O(I) and π^T(I) differ only through the input. So by (A4) and (L2),
  with m^T ≥ m₀ in the denominator,
  a_I ≤ L·Σ_k‖β^O_k − β^T_k‖₁ ≤ (2L/m₀)·Σ_k‖r^O_k(s) − r^T_k(s)‖₁.
* Apply (L3) with B = σ^T and the triangle inequality TV(π^O, σ^T) ≤ a + e. Only high ancestors
  occur.
* The discrete Grönwall step over public depth gives the closed form. ∎

**Notes:**
* **Constants.** 2U converts TV into utility. The 2 in (L2) and the 2 in (L3) (ℓ₁ = 2·TV) give the
  factor 4. A *half*-NashConv statement halves every term.
* **Which weighting controls which term.** Range drift is controlled by the
  **teacher-reach-weighted** error E_D, so the usual training objective is the right one for drift.
  The exploitability term weighs high-state drift by **strategic** weights (exploiter reach). Low
  states are controlled only by **typed** caps κ_J, independently of any posterior. No density ratio
  appears except 1/m₀, and that factor is bounded by the choice of threshold.
* **Choice of m₀.** It trades the Lipschitz blow-up (1 + 4L/m₀)^D against the number of states that
  need typed caps.
* **Tightness.** The factor 1/m^T is necessary (part 1, Theorem 3, and §2b's 1 + 0.56L). Exponential
  growth in D is a worst case (**J**: attainable by a chain of conditional bluffs; not constructed).

## 3. Which typed quantities are continuous in the ranges

Fix a boundary public state s and seat i's type J; "rival" means seat 1−i.

| Class | Quantity | Dependence on the rival range r_{1−i} | Dependence on own range r_i | Continuity |
|---|---|---|---|---|
| (a) fixed-policy CFV | v_J(σ) = Σ_{h∈J} π_c π^σ_{1−i}(h)·u(h; σ) for a **fixed** continuation σ | linear (degree 1) | none | T: \|Δv_J\| ≤ U·‖Δr_{1−i}‖₁ restricted to J; continuous everywhere, including zero mass |
| (b) typed best-response CFV | B_J(σ_{1−i}) = max over i's continuation plans of the same sum, against a **fixed** rival continuation | max of linear functions: convex, piecewise linear, degree 1 | none | T: Lipschitz with the same constant, continuous at zero mass |
| (b′) ranged equilibrium value | V(r) = min-max over continuations | degree 1 in each range; concave/convex | degree 1 | T: continuous; Lipschitz U per unit of range mass change |
| (c) typed values of a **selected** equilibrium | B_J(σ*(r)), with σ*(r) chosen by a solver or LP at ranges r | discontinuous in direction and at zero mass | discontinuous | T + E: jumps at indifference (entry game: P1(H) value 1.0 → 0.7 → 0.5 across h = 3/4) and at zero range (S1: 4.5 vs 3.5 vs 1.5 BB) |
| (d) normalized conditional values | v_J/M_J, conditional on the type | degree 0 | — | T: undefined at M_J = 0; no limit, since every direction is reachable |
| (e) range-dependent deployed policy | π(I) = f(I; β(s)) | degree 0 (through β) | degree 0 | T: discontinuous at zero mass for every f that is not constant there (part 1, Theorem 3) |

*Proofs.*
* (a) and (b) follow because the rival range enters only as nonnegative weights on histories, and a
  maximum of U-bounded linear forms is U-Lipschitz in ℓ₁.
* (b′) holds because minimax of bilinear forms is continuous.
* (c) holds because the equilibrium correspondence is upper hemicontinuous but not lower, so
  selections jump. The ranged value (b′) stays continuous while the typed components of the selection
  jump (S1's "scalar continuous, deviation vector jumps").
* (d) and (e) hold by degree-0 homogeneity.

E: `c5_part2.py` §3 tabulates (a), (b′), (c) and (d) along r_H ∈ [0, 1] at scales 1 and 1e‑6.

**Consequence for certificates (T).** A cap stated against a *fixed, deployed* continuation (class
(b)) is Lipschitz in the ranges. If the ranges change by Δr while the continuation is held fixed, a
valid cap stays valid up to U‖Δr_{rival}‖₁. This is the transport lemma C6 needs. A cap derived
from a *re-selected* continuation (class (c)) has no such stability. Range-dependent policies
(class (e)) cannot be certified by continuity at all; they need posterior-robust caps (§5.2).

## 4. Compositional per-type caps for nested public subgames

Let s′ be a public state, and let F be a frontier of public states below s′ (an antichain). The
*outer region* R(s′, F) consists of the rows between s′ and F. Fix the defender's policy on R. For
each rival type K entering a frontier state s ∈ F, let κ_K(s) be a cap: an upper bound on K's typed
best-response CFV against the defender's continuation below s.

**Lemma 4.1 (composition) — T.** For each rival type J entering s′, define κ_J(s′) as J's typed
best-response value computed on R(s′, F), with every frontier state s ∈ F replaced by the leaf
values κ_K(s). This is a backward max–sum over the rival's rows in R. Then:
1. κ_J(s′) is a valid cap. The exact typed best-response value is monotone non-decreasing in the
   leaf values (S5b's argument), and the true leaf values are ≤ κ.
2. **Exactness.** If every κ_K(s) is exact, κ_J(s′) is exact.
3. **Error propagation.** If κ_K(s) exceeds the true value by Δ_K ≥ 0, then κ_J(s′) exceeds the
   exact value by at most max_{plans τ in R} Σ_{K} π^τ(K)·Δ_K. This is additive and plan-weighted,
   with no depth multiplier.

E: two-gate nested game, 2000 random instances. The cap-based value is ≥ the exact value, exact caps
give exact values, and the inflation is ≤ the plan-weighted excess (to 4e‑16).

**Corollary 4.2 (local acceptance without full-subtree traversal) — T.** A continuation C below s′
satisfies caps κ_J(s′) for all J if:
1. its restriction to R passes the local check κ_J(s′)[R; κ(F)] ≤ U_J(s′), which costs one
   best-response pass over R only; and
2. each frontier subgame s ∈ F satisfies its own caps κ_K(s).

The checks compose bottom-up or top-down, so a re-solve of one frontier subgame that respects its own
caps leaves every ancestor certificate valid. The total check cost is the sum of region sizes,
spread over time. No single acceptance check traverses a whole subtree. (Transport and invalidation
policy is C6, owned by ChatGPT.)

## 5. Neural value intervals and incentive caps

### 5.1 What a value interval can and cannot certify — T

A value network outputs typed CFV estimates v̂_J(s, β) with a claimed interval
[v̂_J − e_J, v̂_J + e_J]. The interval refers to the **network's notion of the continuation** (its
teacher's). It refers neither to the continuation that will be deployed nor to the typed best
response against it.
* **As a certificate it is invalid** unless the deployed continuation is the one described. That
  requires a reconstruction (S6b), so the certificate rests on exact checks of that
  reconstruction.
* **As a constraint it is valid.** Set caps U_J := v̂_J + e_J and require any re-solve or
  reconstruction to satisfy B_J ≤ U_J (the gadget, S5b). The exact check enforces soundness. The
  interval is needed only for two properties:
  * **Feasibility:** a continuation meeting all caps exists if the equilibrium continuation's typed
    best-response values are ≤ U, i.e. if the upper end covers the error at equilibrium.
  * **Usefulness:** the certificate's excess over equilibrium is at most
    max_τ Σ_J π^τ(J)·(U_J − v*_J) ≤ max_τ Σ_J π^τ(J)·2e_J. This is plan-weighted and additive
    (§4).
* **Units matter.** CFV errors are degree-1 in the **defender's** reach (class (a)/(b)), so intervals
  at states the defender rarely reaches are cheap. They are *not* discounted by the rival type's own
  range. A zero-range rival type needs a full-size interval, and there the target is a selection
  (class (c)). Network intervals are therefore unreliable exactly where caps matter most.

### 5.2 Posterior-robust incentive caps from the trunk — T

Let V_d(U) be the rival d's trunk best-response value with leaf values U (S5b's certificate). V_d is
convex, piecewise linear and non-decreasing in U. Its directional derivative in U_b(c) is the reach
of (b, c) under a best-response plan (0 if no best response enters).

* **Incentive cap.** For a type (b, c) entered by no best-response plan, define its margin μ_b(c)
  as the largest δ ≥ 0 such that V_d(U + δ·e_{b,c}) = V_d(U). This is the gap between the best
  alternative and the entering action along the path, divided by the entry reach.
* **Joint feasibility.** Any cap vector U′ with U′ ≤ U + μ componentwise on non-entered types, and
  U′ = U elsewhere, leaves V_d unchanged *if* it is verified jointly by **one trunk best-response
  pass** V_d(U′). The joint check is needed because margins interact through super-additive pairs
  (§7).
* **Properties.** These caps depend only on the trunk. They need **no continuation traversal and no
  network**, and they are independent of the posterior at b. A continuation meeting them deters
  every non-entering type, whatever its range.
* **The S4b qualification (row 11).** Zero-range types cannot be *valued* reference-free, but they
  can be *made safe* reference-free relative to the trunk.
* **Entry game (E, by hand).** The trunk margins give caps U_H = 1.5 and U_L = 0 for entering. The
  deterring set φ ∈ [1/3, 1/2] is exactly the continuation set meeting both. Strict caps
  (U − η) remove S5b's "deterrence becomes indifference" (row 15) at a certificate cost of at most
  η per type.

**Recommended synthesis (C, for C6).**
* For types entered by the trunk best response: neural caps v̂ + e.
* For non-entered (deterred) types: trunk incentive caps.
* For acceptance: the local compositional check of Corollary 4.2.

This needs no full continuation traversal. Soundness rests on exact local checks, and usefulness on
the interval widths for entering types only.

## 6. CFR-D consistency, alternation and frontier replacement

### 6.1 Exact a-posteriori conditions — T

Setting: a trunk optimizer runs alternating PDCFR+ (any external-regret minimizer works) over rounds
t with weights W_t.
* At boundary b, seat i's update in round t uses leaf values v^t_i(J) for its types J, in
  counterfactual units with the rival prefix used in that update.
* The deployment is the single-clock realization-weighted average of complete profiles
  p^t_i ⊕ ρ̂^t_i, where ρ̂^t_i is the continuation *accumulated* for seat i in round t.

**Conditions:**
* **(A) Accounting.** Seat i's trunk regret R_i is its weighted external regret on the trunk game
  whose leaves at b carry v^t_i. This holds by construction.
* **(B) Pairing.** The rival profile accumulated for round t is the one seat i's update faced, up
  to the alternation shift (handled as in ledger §2 at cost O(U·w_T/W_T)).
* **(C) Domination.** v^t_i(J) ≥ B_J(ρ̂^t_{1−i}) for every type J of seat i at every boundary,
  where the right-hand side is the typed best response against the **accumulated** rival
  continuation.

**Theorem 6.1 — T.** Under (A)–(C),

  NC(σ̄) ≤ (R_0 + R_1)/W_T + (1/W_T)·Σ_t W_t·Γ_t + O(U·w_T/W_T),

where Γ_t = Σ_i (seat i's on-policy trunk value with leaf values v^t_i). Γ_t is computable
exactly from the values actually used.
* With **one shared solve per round** and exact typed best-response values, Γ_t is the
  mass-weighted ranged saddle gap of that solve (the trunk terms cancel). So **ranged gaps suffice
  for soundness when typed best-response values are passed up and consistently accumulated**.
  Typed errors at low-range types affect optimization quality, not this bound.
* Under alternation with two solves per round, Γ_t pairs seat 0's boundary term from its solve
  with seat 1's from the other. It is not a single solve's gap, and it must be computed as
  defined.
* Cross accumulation pairs the seat-0 continuation of round t's seat-1 solve with p_0^{t+1}. That is
  the same one-round shift as X⁺ in ledger §2.

*Proof.*
* NC(σ̄) = Σ_i max_{σ′_i} u_i(σ′_i, σ̄_{1−i}), and u_i is linear in the rival realization, so it
  averages over t.
* Each term is ≤ the trunk value with leaves v^t_i, by (C) and the monotonicity of row 12.
* Add and subtract the on-policy trunk values, then sum over i. ∎

### 6.2 Alternation: own-solve versus cross accumulation — T / C / J

In alternation each round makes two nested solves: one for seat 0's update, and one for seat 1's
update at the updated ranges. S2 accumulates seat i's continuation from **its own** solve, while seat
i's values were computed against the rival continuation **of seat i's solve**. So (C) holds only up
to

  Δ^t_i := Σ_b Σ_J [B_J(ρ̂^t_{1−i}) − v^t_i(J)]_+ (plan-weighted),

and Theorem 6.1 holds with + (1/W_T)Σ_t W_t·Σ_i Δ^t_i.
* **Cross accumulation — T.** Accumulate for seat 1−i its part of *seat i's* solve. Then (C) holds
  with equality and Δ ≡ 0.
* **Own-solve accumulation.** Δ is computable a posteriori. S5b's running bound is exactly the
  a-posteriori certificate that remains sound regardless of Δ (row 13).
* E (`cfrd_alternation.py`, half-street cut after P1's bet, exact continuation equilibria with
  three selection rules): both modes converge (NC 2.85e‑3 own versus 2.75e‑3 cross at T = 10⁴), and
  the selection rule is irrelevant there.
* **J.** Own-solve accumulation converges whenever the nested solves are exact ranged equilibria and
  the per-round range change vanishes. Unproved; Δ can be large at a selection jump (class (c)).

### 6.3 Frontier replacement — exact conditions (T)

At iteration τ the horizon grows: some former continuation rows become trunk rows. The combined
deployed average stays covered by Theorem 6.1, with the regret split
R_i ≤ R_i^{[1,τ)} + R_i^{[τ,T]} (max of sums ≤ sum of maxes), iff:
* **(R1)** (C) held before τ for every boundary used, including the replaced one, for the values
  actually used then.
* **(R2)** Regrets are either carried row by row with exactly the counterfactual values actually
  used, or reset as a new segment. Newly-trunk rows start at zero regret. This is consistent because,
  before τ, their utility was the constant leaf value, by (C).
* **(R3)** Average numerators continue under the same single clock. Newly-trunk rows are initialized
  with their **accumulated continuation numerators**, so that the deployed profile is still the
  average of the complete profiles actually used.

Classification of the S3c(B) and adversarial-branch transfer modes:
* `cold` and `policy` are fresh runs, so they are consistent (the pre-τ average is discarded).
* `compatible` and `all` keep old averages but give the new rows no numerators. That violates
  (R3), so there is no theorem.
* `average` keeps averages and initializes the new rows' numerators from the continuation
  accumulator, with the previous clock and regrets reset. It satisfies (R2)–(R3), so it is covered
  by Theorem 6.1 given (R1).
* With fixed-profile boundaries, (R1) fails, because a fixed-profile value is not ≥ the typed best
  response. That explains the 4–16× failures of every carry in S3c(B).

## 7. Substitution gain: telescoping versus independent gains — T, E

For an ordering s_1, …, s_n of public states, let σ^(k) take π^O on {s_1..s_k} and π^T elsewhere.
* **Cumulative substitution telescopes exactly:**
  NC(π^O) − NC(π^T) = Σ_k [NC(σ^(k)) − NC(σ^(k−1))]. Each term is bounded by L1/L4 for state s_k.
* **Independent gains do not telescope.** These are g_k := NC(π^O) − NC(π^O with s_k replaced by
  π^T), the S4 "substitution gain". NC is a maximum over exploiter plans, so errors interact.
* **Sub-additive (either gate).** Two parallel failures give total 1/4 and independent gains (0, 0).
  The cumulative attributions are (0, 1/4) or (1/4, 0), depending on order.
* **Super-additive (both gates).** Two failures in series give total 1/4 and independent gains
  (1/4, 1/4), summing to twice the total. The cumulative attributions again depend on order.
* **Quantification.** For two states with total G and independent gains g_1, g_2:
  * the two orders attribute (G − g_2, g_2) and (g_1, G − g_1);
  * the order dependence is |G − g_1 − g_2|;
  * the Shapley attribution (G + g_1 − g_2)/2 is order-free.

  For n states, the order spread of state k's attribution lies between its smallest and largest
  marginal contribution. Report the Shapley value (2^n evaluations, feasible for the handful of
  flagged states), or a fixed documented order. Never sum independent gains.

## 8. Counterexample and test specifications for `claude/native-adversarial`

Each item names the oracle to use and the expected outcome. All are minimal and deterministic.
1. **Zero-reach deterrence (part 1, Game D).**
   * Exact oracle: deployed NC with P2's row given by any non-deterring map at the deployed
     posterior.
   * Expect NC(π^O) ≥ 1/4 while NC(π^T) ≤ 0.75·max ε.
   * As a native fixture: a horizon cut at P1's entry, `ExactContinuation`.
2. **Ranged-gap certification of a selection (S1/S4b).** At a boundary with one rival type at range
   ε:
   * Expect `Local.check` gap ≤ cε.
   * Expect `ExactContinuation` typed best-response values for that type to deviate from the
     positive-range limit by O(1).
   * Expect the trunk incentive-cap check (§5.2) to flag it whenever the deviation exceeds the
     margin.
3. **Cross versus own accumulation (§6.2).**
   * Record Δ^t_i (typed best response against the accumulated rival continuation minus the values
     used), with the same oracle as the S5b running bound.
   * Assert NC(σ̄) ≤ the Theorem 6.1 bound plus the Δ term, at every sampled round.
4. **Transfer modes (§6.3).**
   * Assert that, after `average`, the deployed σ̄ equals a brute-force average of the complete
     profiles actually used, bitwise.
   * Assert this identity fails for `all` and `compatible` on any expansion that turns continuation
     rows into trunk rows. That failure is expected, so it should be pinned as such.
5. **Substitution order (§7).** On any two flagged states, assert that cumulative attributions sum to
   the total in both orders, and report |G − g_1 − g_2|.
6. **Compositional caps (§4).** On a nested horizon with frontier F under s′:
   * Assert that the cap-composed value is ≥ the exact `ExactContinuation` typed best response.
   * Assert equality with exact inner values.

## 9. Status summary

| Result | Label |
|---|---|
| §1 audit: rows 1–5, 7, 10, 12–14, 17 | T |
| §1 audit: row 11 qualified; row 16 conditional; row 20 conditional or conjecture; row 8 upgraded | T/C/J as stated |
| Theorem 2.1 (high/low transfer with explicit constants) | T; worst-case depth growth J |
| §3 continuity classes (a)–(e) and the transport consequence | T, E |
| Lemma 4.1 and Corollary 4.2 (composition, local acceptance) | T, E |
| §5.1 intervals as constraints, not certificates; §5.2 trunk incentive caps | T |
| §5 synthesis for C6 | C |
| Theorem 6.1 (CFR-D consistency, exact conditions) | T |
| Cross accumulation exactly consistent | T |
| Own-solve accumulation converges | J (E: converges in the minimal cut) |
| §6.3 frontier replacement conditions (R1)–(R3) | T |
| §7 telescoping and order dependence | T, E |
