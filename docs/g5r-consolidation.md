# G5-R — mathematical consolidation of the S1 depth-limited solver

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #137. #137 and all earlier controls are unchanged:
`g5r` is imported, not edited.

* **Part A** is the convergence theory for S1: simultaneous predictive discounted CFR+ over exact, completed
  continuation equilibria.
* **Part B** is a numerical replication: LP3 with seed 42, and an extension to LD4 using Codex's pinned
  implementation read-only.

There is no optimizer tuning, neural training or selective schedule. Policy: AGENTS.md / CLAUDE.md at #132
`8c754ce`.

**Labels.**
* T proved here (assumptions stated);
* A audit;
* E exact measurement (one configuration);
* S empirical log-log slope, not a rate;
* O open obligation.

---

## Part A — convergence theory

### A.0 Setting

* Two-player zero-sum extensive-form game with perfect recall and chance.
* A **trunk** is a set of information sets for each seat that is closed under ancestors. Every remaining information
  set belongs to the **continuation**.
* A **boundary type** J of seat p is a continuation information set of p whose parent sequence is the empty sequence
  or a trunk sequence.
* Counterfactual values are taken with respect to chance × rival reach. Their magnitude is bounded by
  u_max · m(I) ≤ u_max, where m(I) ≤ 1 is the counterfactual mass of I.

**S1, per round t.**
1. Freeze the trunk policies (π_t^0, π_t^1).
2. Choose any continuation pair c^t = (c^t_0, c^t_1). In the reference algorithm, c^t is the exact LP equilibrium
   plus completion.
3. Form the complete behaviour profile (π_t^p ⊕ c^t_p) for p = 0, 1, and its realizations x_t, y_t.
4. For every trunk information set I of each seat, compute the counterfactual action values q_t with on-policy
   learning leaves ℓ^t_J at the boundary. The instantaneous regret is g_t = q_t − ⟨π_t, q_t⟩·1.
5. Update both seats simultaneously:
   * Q_t = [d_{t−1} Q_{t−1} + g_t]⁺;
   * Z_t = [d_t Q_t + g_t]⁺;
   * π_{t+1} ∝ Z_t, or uniform if Z_t = 0;
   * with Q_0 = Z_0 = 0, d_t = t^α / (t^α + 1), α = 2.3, d_0 = 0.
6. Average with w_t = t⁵ and W_T = Σ_{t ≤ T} w_t:
   * x̄ = Σ w_t x_t / W_T and ȳ = Σ w_t y_t / W_T (plain averages; there is no seat-facing under simultaneous
     updates);
   * the ledger is L_I = Σ_t w_t g_t (signed, unclipped).

This is the recurrence implemented in `g5r_reference.Sim(kind='S1')` (#137). It is not #88: #88 alternates.

### A.1 Audit of the completion proof (A, T)

The audit is of #137 Proposition C1 and of Lemma R1 from #136.

**Conventions made explicit.**
* *Own reach* of a continuation information set I of p means r_p(parent(I)) under π^p ⊕ c_p. This is p's own
  realization only, independent of chance and the rival.
* *Zero reach* means exactly zero.
* *Counterfactual best response (CBR) at I*: every action with positive probability maximizes counterfactual value,
  where values below I are computed with p's own (completed) continuation.
  * This is the one-directional ("only if") form.
  * The AAAI 2014 definition is stated with "if and only if" (positive probability exactly on the maximizers).
  * CFR-D's Theorem 2 condition (root counterfactual regret ≤ ε_S) needs only the one-directional form.
  * The completion picks a single maximizer, and the LP may not spread mass over every maximizer. So the construction
    satisfies the weaker form, **which is sufficient for ε_S = 0**, but not the "iff" form.

**Claims and quantifiers.** Fix the trunks, and let (c_0, c_1) be any exact equilibrium of the continuation game.

* **C1a (realization invariance).** For each p, completion changes c_p only at information sets with own reach zero.
  All descendants of such a set also have own reach zero.
  * *Consequence:* r_p is unchanged, as an exact identity of vectors.
* **C1b (independence).** The rival's counterfactual values are linear in r_p, so by C1a they are unchanged.
  * *Consequences:* the rival's completion is the same whether it is computed before or after p's. A second pass is
    the identity. The equilibrium value and feasibility are preserved.
* **C1c (CBR everywhere).** For every p and every continuation set I of p, after completion:
  * **Zero rival mass:** every counterfactual value is 0, so every action is a maximizer.
  * **Zero own reach:** the set is processed bottom-up, so its children are already completed, and it is assigned an
    argmax. Nested zero-reach sets are covered by the bottom-up induction.
  * **Positive own reach and positive rival mass:** suppose an action b had a best-response value exceeding the
    policy value V(I).
    * V(I) depends only on positive-probability actions and on their positively reached descendants. Completion does
      not change those, so V(I) is unchanged.
    * The plan that deviates at I to b and best-responds below is feasible. It changes the sequence-form objective by
      r_p(parent(I)) · (BR(b) − V(I)) > 0.
    * That contradicts the optimality of the maximin r_p against the rival's minimax continuation, which holds by
      interchangeability of zero-sum equilibria.
    * Hence positive-probability actions attain max_b BR(b). For the actions completion did touch (zero-probability
      branches), the completed counterfactual value equals their best-response value.
* **Lemma R1.** At every boundary type J of each seat, ℓ_J (on-policy) equals B_J (best-response value). This is C1c
  at J.

**Audit findings.**
1. The proof is correct in exact arithmetic with exactly-zero reach.
2. *Floating-point caveat (O-1).* An LP solution may give 0 < r_p(parent(I)) ≲ LP tolerance at a set whose behaviour
   is then only optimal up to O(tol / r_p(parent(I))). Such a set is not completed under the exact-zero convention.
   * This was not observed: the worst counterfactual regret after completion was ≤ 1.4e-16 in the #137 tests, and the
     per-round D/W ≤ 6e-16 in every Stage 2 round.
   * A robust implementation should complete every set with own reach ≤ τ. That perturbs r_p by at most τ, with a
     matching O(τ · u_max) error term.
3. *Equilibrium, not merely feasible.* C1c relies on c_p being a best response to c_{1−p}. A best response to an
   *arbitrary* rival continuation would also do. Equilibrium matters only for making both seats' completions valid
   simultaneously.

### A.2 Weighted trunk regret bound for the actual S1 recurrence (T)

The three lemmas below hold per trunk information set I with n = |A(I)| actions, for **any** real sequence of action
values q_t. That sequence may be chosen after π_t is fixed and may depend on everything before it.

**Lemma W1 (orthogonality).** ⟨Z_{t−1}, g_t⟩ = 0 and ⟨π_t, g_t⟩ = 0 for every t and every q_t.

*Proof.* π_t = Z_{t−1} / ‖Z_{t−1}‖₁ whenever Z_{t−1} ≠ 0, and ⟨π_t, g_t⟩ = ⟨π_t, q_t⟩ − ⟨π_t, q_t⟩ = 0. If
Z_{t−1} = 0, the first identity is trivial. ∎

**Lemma W2 (ledger ≤ weighted state).** With w_t = t⁵ and α = 2.3, for every action a:
L_T(a) = Σ_{t ≤ T} w_t g_t(a) ≤ w_T Q_T(a).

*Proof.*
1. Since [x]⁺ ≥ x, g_t ≤ Q_t − d_{t−1} Q_{t−1} componentwise.
2. Multiply by w_t ≥ 0 and sum, using Q_0 = 0:
   L_T ≤ w_T Q_T + Σ_{t=1}^{T−1} (w_t − w_{t+1} d_t) Q_t.
3. The coefficients are nonpositive: w_{t+1} d_t ≥ w_t ⇔ (1 + 1/t)⁵ ≥ 1 + t^{−α}. This holds because
   (1 + 1/t)⁵ ≥ 1 + 5/t ≥ 1 + t^{−α} for t ≥ 1 whenever α ≥ 1.
4. Q_t ≥ 0, so the sum is ≤ 0. ∎

The weight condition was also checked numerically for t ≤ 10⁶ (`g5rr_constants.py`). This re-derives C5 Lemma A1
independently, for this weight and discount.

**Lemma W3 (potential with prediction).**
* ‖Q_1‖² ≤ ‖g_1‖².
* For t ≥ 2: ‖Q_t‖² ≤ d_{t−1}² ‖Q_{t−1}‖² + ‖g_t‖² + ‖g_t − g_{t−1}‖².
* Hence ‖Q_T‖² ≤ P_T := Σ_{t ≤ T} (‖g_t‖² + ‖g_t − g_{t−1}‖²), with g_0 := 0.

*Proof.*
1. Projection onto the nonnegative orthant is nonexpansive, so
   ‖Q_t‖² ≤ d_{t−1}² ‖Q_{t−1}‖² + 2 d_{t−1} ⟨Q_{t−1}, g_t⟩ + ‖g_t‖².
2. Let x = d_{t−1} Q_{t−1} + g_{t−1}, so Z_{t−1} = x⁺, and write x = x⁺ − x⁻. Then
   d_{t−1} ⟨Q_{t−1}, g_t⟩ = ⟨x⁺, g_t⟩ − ⟨x⁻, g_t⟩ − ⟨g_{t−1}, g_t⟩, and the first term is 0 by W1.
3. On the support of x⁻, 0 < x⁻(a) = −d_{t−1} Q_{t−1}(a) − g_{t−1}(a) ≤ |g_{t−1}(a)|. So
   |⟨x⁻, g_t⟩| ≤ Σ |g_{t−1}(a)| |g_t(a)| ≤ ½ ‖g_{t−1}‖² + ½ ‖g_t‖².
4. Use −2⟨g_{t−1}, g_t⟩ = ‖g_t − g_{t−1}‖² − ‖g_t‖² − ‖g_{t−1}‖². Collecting terms leaves
   d_{t−1}² ‖Q_{t−1}‖² + ‖g_t‖² + ‖g_t − g_{t−1}‖².
5. Unroll using d ≤ 1. ∎

**Theorem S1-R (weighted trunk regret).** For every trunk information set I,

  [max_a L_{T,I}(a)]⁺ ≤ w_T ‖Q_{T,I}‖_∞ ≤ T⁵ √P_{T,I} ≤ T⁵ · 2 Δ_I √(5 n_I T),

where Δ_I ≥ |q_t(a)|. The last step uses |g_t(a)| ≤ 2Δ_I, so ‖g_t‖² ≤ 4 n Δ² and ‖g_t − g_{t−1}‖² ≤ 16 n Δ²,
which gives P_T ≤ 20 n Δ² T.

* *Discounting* only helps: the bound used d ≤ 1.
* *Prediction* enters through the ‖g_t − g_{t−1}‖² term. This analysis gets no rate gain from it, because ‖g_t‖²
  is not cancelled (see O-2).

### A.3 Admissibility of round-dependent continuation equilibria (T)

Lemmas W1–W3 and Theorem S1-R use only two facts:
1. π_t is a function of Z_{t−1}, i.e. of the past;
2. |q_t| ≤ Δ.

They hold pointwise for every realized sequence, including adaptive ones. **Any** continuation pair c^t is therefore
admissible as a loss generator: exact equilibria, approximate ones, non-unique selections, adversarial selections, or
selections that depend on π_t of the same round. Nothing needs to be stationary or continuous across rounds.

Whether the continuation is an equilibrium matters only for converting regret into NashConv (A.4), through Γ and D:
* With simultaneous updates and on-policy learning leaves, r^t_0 = u_0(x_t, y_t) = −r^t_1, so **Γ_t ≡ 0 for every
  continuation**.
* D_t = Σ_p max_{π_T} Σ_J π_T(J) [B^t_J − ℓ^t_J]⁺. This is 0 iff each seat's continuation is a counterfactual best
  response to the other's on every boundary type a trunk plan can reach, i.e. **iff c^t is a mutual CBR pair on the
  boundary**.
* With approximate solutions satisfying root counterfactual regret ≤ ε_S, D_t ≤ Σ_p N_{S,p} ε_S, where N_{S,p} is
  the number of p's boundary types.

### A.4 Weighted CFR-D convergence guarantee (T)

**Theorem S1-W.** Run S1 with any continuation pairs c^t. Then for every T:

  NC(x̄, ȳ) ≤ [Σ_p Σ_{I ∈ trunk_p} T⁵ √P_{T,I} + Σ_t w_t D_t] / W_T
          ≤ 12√5 · Σ_p Σ_{I ∈ trunk_p} Δ_I √n_I / √T + Σ_t w_t D_t / W_T.

With exact equilibria plus completion (Lemma R1), D_t = 0, and

  **NC(x̄, ȳ) ≤ C / √T**, with C = 12√5 · Σ_I Δ_I √n_I ≤ 12√5 · u_max · Σ_I √n_I.

*Proof.*
1. G5-D (#134 §1) with simultaneous profiles: W_T · NC ≤ Σ_p Σ_I [max L_I]⁺ + Σ w Γ + D_cum. Here Γ ≡ 0 (A.3) and
   D_cum ≤ Σ w D_t.
2. Apply Theorem S1-R to each I.
3. Use W_T ≥ ∫_0^T s⁵ ds = T⁶/6, so T⁵ · 2Δ√(5nT) · 6 / T⁶ = 12√5 · Δ√n / √T. ∎

**Relation to CFR-D (A, T).**
* The original CFR-D Theorem 2 (Burch, Johanson and Bowling, AAAI 2014, pp. 602–608) covers a regret-matching trunk
  (CFR) with uniform averaging. It bounds regret by a trunk term growing like √T plus T · N_S · ε_S.
* Theorem S1-W is the analogue for a different recurrence: discounted, predictive, clipped, t⁵-weighted. It does
  **not** follow from CFR-D, CFR+ or DCFR theorems.
  * It needs Lemma W2 (the weight–discount compatibility w_{t+1} d_t ≥ w_t).
  * It needs Lemma W3 (the predictive potential, with the clipping term x⁻ controlled by |g_{t−1}|).
* Its order, O(T^{−1/2}) plus an ε_S term, matches CFR-D's.

### A.5 The two deployments (T)

**(a) Explicitly accumulated full realization plans.**
* Store x̄ and ȳ over all sequences, trunk and continuation, of both seats. Memory is O(|Σ_0| + |Σ_1|).
* Theorem S1-W applies to (x̄, ȳ) directly.
* This is what #137 and Part B certify every round.

**(b) Memory-efficient deployment by re-solving — Theorem S1-RS (T).**

*Storage.*
* Store only the trunk parts of x̄, ȳ.
* For every boundary type J of each seat o, store the scalar V̄_J = Σ_t w_t ℓ^t_{o,J} / W_T, the weighted average of
  o's learning leaf. Memory is O(trunk + boundary types).

*Deployment.* For seat p, deploy p's average trunk plus, in each continuation subgame, any continuation of p (with
entry reach given by p's average trunk) whose rival counterfactual best-response values satisfy
BR_{o,J} ≤ V̄_J at every rival boundary type J of that subgame.

*Claims.*
1. Such a continuation exists whenever every c^t was a mutual CBR pair (D ≡ 0).
2. The deployed profile satisfies NC ≤ Σ_p Σ_I [max L_I]⁺ / W_T. That is the same bound as (a), and hence the same
   C/√T.

*Proof.*
1. *Linearity.* o's counterfactual values at J are linear in p's realization, and p's average realization is the
   w-average of the x_t.
2. *Convexity.* So o's counterfactual best-response value at J against p's averaged continuation is at most
   Σ_t w_t B^t_{o,J} / W_T. By Lemma R1 this equals V̄_J. The averaged continuation is therefore feasible: the
   gadget is non-empty.
3. *Bound for any feasible continuation.*
   BR_o ≤ max_{π_o} [trunk payoff against p's average trunk + Σ_J π_o(J) V̄_J] = (1/W_T) max_π Σ_t w_t Ũ^t_o(π).
   Here Ũ^t uses o's round-t learning leaves, and both pieces are linear in the averaged quantities.
4. By the regret decomposition in G5-D, this is ≤ (Σ_{I ∈ trunk_o} [max L_I]⁺ + Σ_t w_t r^t_o) / W_T.
5. Sum over the seats. Σ_t w_t (r^t_0 + r^t_1) = Σ w Γ = 0. ∎

*Remarks.*
* This is a weighted analogue of CFR-D's re-solving guarantee (its Theorem 3), derived here, not quoted. It needs no
  ε_S term, because the stored values are the run's own exact weighted leaves.
* If the run's continuations are not mutual CBR, store the weighted best-response leaves instead. The bound then
  gains the D_cum term.
* With a re-solve that satisfies the constraints only up to ε_R per rival boundary type, add Σ_o N_{S,o} ε_R.
* The re-solving gadget is **not implemented** (O-4).

### A.6 Finite-time bound and rate (T)

**Proved.** For S1 with exact completed continuation equilibria, in exact arithmetic, for every T ≥ 1:

  NC(x̄_T, ȳ_T) ≤ 12√5 · u_max · Σ_p Σ_{I ∈ trunk_p} √n_I · T^{−1/2}.

* This holds for deployment (a), and for deployment (b) with an exact re-solve.
* Asymptotic rate: O(T^{−1/2}).

**The constants are loose** (`g5rr_constants_out.txt`). The a-priori bound evaluates to:
* 675 on LP3 at T = 200, against a measured certificate of 0.055;
* 162 on LD4 at T = 160.

The a-posteriori certificate (G5-D), checked every round, is the operative guarantee. The a-priori theorem
establishes convergence and its order.

**Not proved.** Any rate faster than T^{−1/2}. The empirical slopes are steeper: S1's bound slope is −0.90 on LP3
(S). See O-2.

### A.7 Secondary: A1 and the signed reduced-game alternation term (O)

For A1 (alternating #88 with fresh completed solves), G5-D gives W · NC(x̄^f, ȳ) ≤ ledger + Σ w R_t, where
R_t = V(x_t, y_t) − V(x^f_t, y_t) and V is the continuation-equilibrium value.

* The A1 ledger is bounded exactly as in A.2, because Lemmas W1–W3 hold per seat for an alternating schedule too.
  The loss sequence just differs.
* **Σ w R_t is not bounded.** V is a max–min of the continuation game. It is positively homogeneous in each seat's
  own types but not bilinear in the trunk, so the bilinear alternation argument of #88's analysis does not transfer.
* Measured values: Σ w R / W = +1.0e-4 (KP13), +5.7e-4 and −2.5e-3 (LP3, #136/#137). These are small and
  sign-indefinite.
* A proof would need a one-sided bound such as V(x, y) − V(x^f, y) ≤ ⟨∇V-type subgradient, x − x^f⟩ with a
  telescoping argument. That is not established.

### A.8 Open obligations

| id | obligation | status |
|---|---|---|
| O-1 | a floating-point completion threshold τ with an O(τ u_max) error term | not implemented; not observed to matter (≤ 1e-16) |
| O-2 | a rate faster than T^{−1/2} for S1 (RVU-type bound) | open. The losses are non-smooth in the trunk policies, because equilibrium selection can jump, so standard predictive-rate arguments do not apply as they stand |
| O-3 | Σ w R_t for A1 (A.7) | open, secondary |
| O-4 | implementation and test of the S1-RS re-solving gadget | not implemented |
| O-5 | constants: replace u_max and Σ √n with counterfactual-mass-weighted quantities, to tighten C | open |
| O-6 | robustness to initialization: the pipeline is deterministic (Part B), so a non-degenerate replication needs a randomized-initialization protocol | needs authorization |

---

## Part B — numerical generalization

**Executables** (in `research/c_series/g5rr/`):
* `g5rr_numerics.py LP3`, then `g5rr_numerics.py LD4`;
* outputs `g5rr_<GAME>_out.txt` and `.json`; about 20 s for LP3 and 75 s for LD4, at nice 19.

**Controls.**
* The G5 depth-limited K8 control (#133 traces).
* Full-depth #88: a plain, unchanged `DL` run on the full trunk. It was new for LD4; G5's deepest LD4 cut was still
  depth-limited.

**Frontiers.** LP3 uses preflop (9 / 9 trunk information sets). LD4 uses fewer than 2 bids (4 / 32). Both put trunk
rows on both seats. KP13 is omitted: its shallow cut is one-sided (#137).

**Certificates.** Every round asserts NC ≤ bound(D_cum) ≤ bound(per-round D), with 0 failures.

### B.1 LP3 replication with seed 42 (E)

S0, S1 and A1 with seed 42 reproduce #137 (seed 1) **bit for bit** in all 200 rounds: NC, both bounds, and the
accepted bound.

**This is not an independent replication.**
* S0 and S1 use no random numbers at all.
* In A1 the seed reaches only `eq_rho` with zero perturbation, and `DL`'s error RNG in exact mode. Both are unused.
* The LP solver (HiGHS) is deterministic.

So the result shows determinism, not robustness to the seed. A non-degenerate replication needs a protocol with
randomized initialization (O-6), which has not been authorized.

### B.2 LD4 extension (E)

**Codex reference, read-only.** #128 `research/ld4-calibration` at `970bc35`, `training/ld4_reference.py`.
* Its `enumerate_reference` is executed verbatim, extracted by AST from a read-only `git archive`, using
  `ld6_reference` primitives at the same commit.
* `codex_ld4.py` maps engine sequences to Codex sequences. Under that map the payoff matrices are **identical**: 4,080
  nonzeros each, maximum difference 0. Node counts: 4,096 decisions, 4,080 terminals.
* Every LD4 NC was also recomputed independently, by LP on Codex's sequence form at Codex's pinned tolerance, at
  t = 40, 80, 120 and 160. The maximum |engine − Codex| is 3.6e-9.
* The first attempt used HiGHS defaults and failed a 1e-8 check by 2.7e-7. That was LP tolerance, not a model
  discrepancy. It was fixed by using Codex's pinned tolerance; the check limit is 1e-6, and the maximum is reported.

**Results** (T = 160, thresholds 0.3 / 0.2 / 0.1 / 0.05):

| run | NC | certified bound | accepted | ledger/W | Γ/W (R/W) | D/W | slope NC / bound (S) | pred. err. | target motion | LPs (s) | sets completed (s) | work to thresholds: actual | CF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full-depth #88 | 1.06e-4 | 2.65e-3 | 2.65e-3 | 2.67e-3 | −1.6e-5 | 0 | −5.4 / −3.7 | — | — | — | — | 196k / 282k / 539k / 722k | same |
| K8 control (#133) | 1.59e-2 | 4.00e-2 | 4.00e-2 | — | — | 0 | −0.93 / −0.74 | — | — | — | — | 891k / 1,560k / 4,605k / 8,468k | 27k / 48k / 142k / 261k |
| S0 | 5.92e-2 | 7.74e-2 | 7.74e-2 | 7.74e-2 | 2e-18 | 3e-17 | −0.63 / −0.60 | 1.67 | 2.09 | 320 (13.9) | 107,497 (0.9) | 483k / 940k / 2,766k / – | 53k / 104k / 305k / – |
| S1 | 7.51e-2 | 8.26e-2 | 8.22e-2 | 8.26e-2 | −2e-18 | 3e-17 | −0.31 / −0.42 | 1.83 | 3.13 | 320 (12.5) | 102,029 (0.8) | 510k / 779k / 2,713k / – | 56k / 86k / 299k / – |
| A1 | 6.47e-2 | 8.06e-2 | 7.72e-2 | 8.55e-2 | −4.9e-3 | 3e-17 | −0.50 / −0.42 | 0.95 | 1.56 | 640 (28.3) | 206,395 (2.0) | 556k / 834k / 3,094k / – | 58k / 87k / 323k / – |

**Matched work** (accepted bound / NC). Budgets are 0.25 / 0.5 / 1.0 × the smallest total among the runs.

| run | actual work (× 1,959k) | idealized CF work (× 366k) |
|---|---|---|
| full-depth #88 | 0.121 / 4.2e-2 · 0.029 / 3.4e-3 · **2.7e-3 / 1.1e-4** | 0.93 / 0.34 · 0.36 / 0.15 · 0.165 / 0.068 |
| K8 control | 0.52 / 0.41 · 0.26 / 0.19 · 0.200 / 0.099 | 0.181 / 0.088 · **0.067 / 0.030 · 0.040 / 0.016** |
| S0 | 0.30 / 0.23 · 0.20 / 0.15 · 0.124 / 0.095 | 0.21 / 0.18 · 0.14 / 0.12 · 0.090 / 0.068 |
| S1 | 0.35 / 0.30 · 0.18 / 0.16 · 0.118 / 0.108 | 0.19 / 0.17 · 0.12 / 0.11 · 0.090 / 0.082 |
| A1 | 0.35 / 0.28 · 0.17 / 0.13 · 0.121 / 0.101 | 0.20 / 0.17 · 0.12 / 0.11 · 0.097 / 0.082 |

**Continuation cost.**
* One completed LP per round costs 0.04 s on LD4, against 0.007 s on LP3. Each LD4 LP has 1,533 variables per seat.
* About 640 sets are completed per solve on LD4, against about 35 on LP3.
* LP time is reported as wall time, not node visits.

### B.3 Findings (E)

1. **The S1 result does not generalize to LD4.**
   * On LP3, S1 cut the certified bound from 0.209 to 0.055 against the K8 control (#137).
   * On LD4, all three reference arms end **worse** than the K8 control: bounds 0.077–0.083 against 0.040, and NC
     0.059–0.075 against 0.016.
   * S1 has the weakest empirical slopes (NC −0.31, bound −0.42).
   * Under actual costs the reference arms do beat the K8 control at matched budgets (0.12 vs 0.20 at 1,959k). That
     is only because the K8 re-solve is expensive in node visits. Under idealized costs the K8 control is best at
     every budget.
2. **Full-depth #88 dominates LD4 under actual costs.** It reaches 0.05 at 722k, where no depth-limited arm gets
   below 0.077 at T = 160. LD4's full game is small enough that the trunk is not a bottleneck.
3. **Γ and D are zero to round-off in every reference arm** (|Γ| ≤ 2e-18, D ≤ 3e-17, plus A1's R/W = −4.9e-3). So
   **the LD4 gap is entirely the trunk ledger**: 0.077–0.086, against a K8 control bound of 0.040. Theorem S1-W
   bounds this ledger only at O(T^{−1/2}), with a constant of about 2,054.
4. **Exact-equilibrium continuations make the trunk losses move.** LD4 target motion is 1.6–3.1 and prediction error
   is 0.95–1.83. The trunk faces a fast-changing loss sequence.
   * *Hypothesis H-R1, untested:* on LD4's large continuation (1,021 sequences per seat), the exact LP equilibrium is
     typically non-unique, and its selection jumps between rounds. That makes the trunk losses non-smooth, which is
     exactly the obstacle in O-2.
   * The K8 continuation's warm-started average moves smoothly, and its learning signal (best-response leaves against
     it) evidently suits the trunk better here, despite its Γ term.
   * *Diagnostics not run* (they need authorization): a tie-breaking or regularized (e.g. least-norm or
     max-entropy) equilibrium selection, and measurement of equilibrium-selection jumps.

### B.4 Status

**Part A.**
* Proved: the completion audit, Theorem S1-R (weighted predictive discounted regret for arbitrary adaptive losses),
  admissibility of round-dependent continuations, Theorem S1-W (O(T^{−1/2}) finite-time NC bound), and Theorem S1-RS
  (re-solving deployment with the same bound).
* Open: O-1 to O-6.

**Part B.**
* LP3 seed 42 is identical by determinism.
* On LD4 the reference arms do not beat the depth-limited K8 control, and full-depth #88 wins.
* S1's LP3 advantage is therefore **not** established as general. It is recorded as game-dependent.

Stopping here.
