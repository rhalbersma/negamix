<!-- SPDX-License-Identifier: BSL-1.0 -->
# Alternating PDCFR+ with Played insertions and shared-cross accumulation

This note continues the convergence investigation on #95.
* It uses #88's recurrence, notation and collapse-cost theorem (`docs/pdcfr-proof-ledger.md` §1
  and §3a) unchanged. #88 itself is not modified.
* No production code is changed and no calibration is run.

**Labels.**
* **T**: theorem with proof.
* **T|L1**: theorem given #88 §3a Lemma 1, which was audited in B1 and is not re-proved here.
* **C**: conditional result.
* **J**: conjecture.
* **E**: executed check.
* **R**: recommendation.

**Executable:** `research/c_series/c5/c5_alternation.py` (about 11 s). Output is in
`c5_alternation_out.txt`.

## 0. What is proved, what remains open

| Statement | Status |
|---|---|
| Played insertions keep #88's accumulator bound, with an explicit per-insertion term | **T** |
| The alternation term with Played insertions: collapse-cost bound with explicit insertion terms | **T\|L1**, E |
| B-guarded Played PDCFR+ converges if insertion angles are Cesàro-small | **T** (given B's Phase C budget property) |
| Subgame trunk (cross, shared-cross): Ω ≤ −Σ w(J0 − κ) + O(U w_T), with J0 = #88's lookahead and κ ≥ 0 a curvature term | **T**, E |
| Simultaneous updates with one shared exact solve: Ω ≡ 0, so the CFR-D average converges for any no-regret trunk | **T** |
| Unrestricted alternating PDCFR+ (Γ = o(W)) | open (#88), not reopened |
| Σ w κ = o(W) for exact equilibrium selections | **J** (sufficient: Lipschitz selection plus vanishing weighted squared steps) |

## 1. The Played mechanism in #88's recurrence

The implementation, as classified by Codex's audit at `abeadc66`:
* At an insertion round s, row I's played policy is replaced by x̃_s(I).
* The cumulative regret R and the innovation are untouched.
* Values are computed against the played profile, and centering uses the played row:
  g_s = Q_s − ⟨x̃_s, Q_s⟩·1.
* The accumulator then updates by #88's recurrence, R_s = [b_s + g_s]_+, and the next iterate is
  reconstructed normally.
* There is one insertion per seat per 17-round batch. S denotes the set of insertion rounds.

**Played prediction.** Because ⟨x̃_s, g_s⟩ = 0, the vector Ẑ_s := λ x̃_s satisfies ⟨Ẑ_s, g_s⟩ = 0
for every λ ≥ 0. Choose λ* = ⟨x̃_s, b_s⟩ / ‖x̃_s‖². Then

  V̂_s := Ẑ_s − b_s,   δ_s := ‖V̂_s‖ = dist(b_s, ray(x̃_s)) ≤ ‖b_s‖·sin φ_s,

where φ_s(I) is the angle between x̃_s(I) and the accumulator direction b_s(I). This is Proposition
3.2 of `c5-proposal-replacement.md`, made concrete for #88's recurrence.

**Theorem 1.1 (accumulator growth) — T.** Per row, with ‖g_t‖ ≤ G:
* ‖R_t‖² ≤ ‖R_{t−1}‖² + 3G² for t ∉ S;
* ‖R_t‖² ≤ ‖R_{t−1}‖² + G² + 2G·δ_t for t ∈ S.

Hence

  ‖R_T‖ ≤ G√(3T) + G · Σ_{s∈S, s≤T} sin φ_s .

*Proof.*
1. #88 §1 projection: ‖R_t‖² ≤ ‖b_t‖² + 2⟨b_t − Ẑ_t, g_t⟩ + ‖g_t‖². This uses only the centering
   ⟨Ẑ_t, g_t⟩ = 0.
2. The middle term is ≤ 2G‖V_t‖: that is ≤ 2G² off S (‖V_t‖ ≤ G), and 2Gδ_t on S.
3. Use ‖b_t‖ ≤ ‖R_{t−1}‖ and δ_t ≤ ‖R_{t−1}‖ sin φ_t. If ρ_{t−1} ≤ A_{t−1} + B_{t−1}, then
   ρ_t ≤ √((ρ_{t−1} + G sin φ_t)² + 3G²) ≤ √(A_{t−1}² + 3G²) + B_{t−1} + G sin φ_t. Induct. ∎

*E.* No violation of the per-step inequality in 10 runs of the bilinear fixture.

**Corollary 1.2 (regret side) — T.** By #88's exact signed ledger, each coordinate satisfies
Σ_t w_t g_t ≤ w_T R_T. So the external regret of the played sequence obeys

  R_i^ext ≤ w_T · max_z Σ_I z(I) · (G_I √(3T) + G_I Σ_{s∈S} sin φ_s(I)) ,

where G_I is the bound on the row's counterfactual gains (chance and rival reach, **not** own
reach).
* The penalty is **counterfactual-weighted** and comparator-maximized. Played insertions at rows
  of tiny own reach are therefore **not** discounted in this bound.
* This is conservative. The exact regret identity of the played sequence changes by only an
  own-reach-weighted amount in the insertion round.
* The bound is attained when such a row's own reach later grows: a dormant accumulator direction
  then becomes live. This is #88's activation debt (§4) in a new guise.

**Theorem 1.3 (alternation term with insertions) — T|L1, E.** Use #88 §3a's notation:
a_t = (1 + d_t)/2, β_t = d_t²/(2(1 + d_t)), ω_t = w_t r_{t+1}/s_{t+1}. For s ∈ S:
* masses and reaches at step s−1 are those of the recurrence's would-be iterate p^rec_s;
* V_s^rec = Z_s^rec − b_s.

Then Σ_t w_t J_t ≥ −Γ̂_T, where

  Γ̂_T = Σ_{t≥2, t∉S} Σ_I [β_t ω_t − a_{t−1} ω_{t−1}]_+ ‖V_t‖²
       + Σ_{s∈S} Σ_I [β_s ω_s ‖V̂_s‖² − a_{s−1} ω_{s−1} ‖V_s^rec‖²]_+
       + Σ_{s∈S} w_{s−1} [u(x_s^rec, y_{s−1}) − u(x̃_s, y_{s−1})]_+ .

*Proof.*
1. Lemma 1 at step t uses only ⟨g_t, Ẑ_t⟩ = 0 and the recurrence from (b_t, g_t) to Z_{t+1}. It
   therefore holds at insertion steps with the played Ẑ_s.
2. At step s−1, apply it to the recurrence's Z_s^rec. The played J_{s−1} differs from the
   recurrence's by u(x̃_s, y_{s−1}) − u(x_s^rec, y_{s−1}).
3. Telescope as in §3a, splitting the coefficient of index s between the played and recurrence
   versions of V_s. ∎

*Audit addendum (zero mass, `c5-theorem-ledger.md` §3.2).* An insertion round can violate #88
Lemma 2's premise b ≥ κZ, so s_{s+1} = 0 with g_s ≠ 0 is possible. The convention ω = 0 would then
drop a negative J_s. Add Σ_{s∈S, s_{s+1}=0} w_s[−J_s]_+ to Γ̂. (It did not occur in the E runs.)

*Size of the insertion terms.*
* The third term is the shadow penalty: it is ≤ 2U·Ω_s (own-reach-weighted TV, Lemma 1.1 of the
  proposal note).
* Without mass collapse (s_{s+1}(I) ≳ ‖b_s(I)‖), the second term is ≲ w_s r_{s+1}(I) ‖b_s(I)‖ sin² φ_s.
  It is **own-reach weighted** and quadratic in the angle, but grows like √s.

*E.* 6×6 fixture, alternating PDCFR+ per #88, a played random-vertex insertion every 17 rounds:
* The bound holds in all 10 runs, and W·NC = R_x + R_y − Σ wJ holds to 5·10⁻¹⁶.
* With constant D = 0.9, NC falls (2.2e‑2 → 9.2e‑3) and Σ wJ > 0. The certificate's insertion
  term nevertheless *grows* (0.08 → 0.43 of W): the bound is sufficient, not tight, under
  persistent insertion error.
* With D ∝ t^{−1/2} every term decays: NC 4.2e‑5, insertion terms ≤ 3.4e‑5 of W, at T = 4000.

**Corollary 1.4 (convergence conditions) — T|L1.** NC(X⁺, Ȳ) ≤ (R_x + R_y + Γ̂_T)/W_T. Hence the
played-insertion run converges if all of the following hold:
1. Γ = o(W) for the non-insertion terms (#88's open condition; negligible in every audited game);
2. Σ_{s∈S, s≤T} sin φ_s(I) = o(T) on comparator-reachable rows (regret side);
3. Σ_{s∈S} w_s r_{s+1} ‖b_s‖ sin² φ_s = o(W), for example φ_s = o(s^{−1/4}) on own-reached rows;
4. Σ_{s∈S} w_s Ω_s = o(W).

A **finite** set S satisfies (2)–(4) automatically. Every 17th round with angles that do not decay
violates (2)–(3) as *sufficient* conditions only; E shows convergence regardless in the
random-direction case.

**Theorem 1.5 (B-guarded insertion) — T, given Phase C's B budget property.**

*Setting.*
* At an insertion round, the quantity J̃_{s−1} = u(x̃_s, y_{s−1}) − u(x_{s−1}, y_{s−1}) is
  computable **before** admission, because y_{s−1} and g_{s−1} are known.
* Admit x̃_s only if the running budget stays non-negative:
  Σ_{t<s−1} w_t J_t + w_{s−1} J̃_{s−1} ≥ 0.
* Otherwise admit the recurrence iterate (or B's H/M fallback).

*Claim.* Σ w J ≥ 0 at every round, so NC ≤ (R_x + R_y)/W, and only condition (2) remains. In
particular, admitted insertions with Cesàro-vanishing angles preserve convergence.

*Proof.* B's guard (Phase C) maintains the budget. The admission test extends it to insertion
rounds, and Theorem 1.1 bounds the regrets. ∎

This is the exact a-priori strategic guard for played insertions. It complements the a-posteriori
ledger of the proposal note: J̃ is known at admission, while ε needs the next rival iterate.

## 2. Subgame trunk: cross and shared-cross accumulation under alternation

Setting and notation are those of `c5-followups.md` §1 (boundaries b, exact solves, typed
best-response CFVs, fixture G2).

**Lemma 2.1 (concavity and supergradients) — T.**
1. For fixed x_1, the equilibrium value v_b(x_0, x_1) is concave in seat 0's entry realization
   x_0, and convex in x_1 for fixed x_0.
2. Typed best-response CFVs against an equilibrium continuation solved at (x_0, x_1) are a
   supergradient (respectively a subgradient) there.

*Proof.*
* Write seat 0's continuation as a realization μ with Σ_c μ(X, c) = x_0(X).
* v_b(x_0) = max_{μ∈M(x_0)} min_z L(μ, z). The function min_z L is concave in μ, and the graph
  {(x_0, μ)} is convex, so the partial maximum is concave.
* For any x_0, v_b(x_0) ≤ max_{μ∈M(x_0)} L(μ, z^A) = Σ_X x_0(X)·B_0(X; z^A), with equality at the
  solve's x_0. ∎

**Definitions.**
* J0_t := ⟨p_0^{t+1} − p_0^t, Q_0^t⟩, the trunk lookahead of seat 0's PDCFR+ step with the values
  it used. This is exactly #88's J-term on seat 0's trunk rows.
* **cross:** κ_t := ⟨Q_0^t − Q̂_0^t, p_0^{t+1} − p_0^t⟩. Here Q̂_0^t are seat 0's typed
  best-response CFVs against z^{B_t}, the second solve, at x_1^t.
* **shared-cross:** κ_t := ⟨Q_0^t − F_0^t, Δp_0⟩. Here F_0^t are the fixed-policy CFVs of y^{A_t}
  against seat 1's best response z′_t at x_0^{t+1}, which is computed anyway for seat 1's values.

**Theorem 2.2 (alternation decomposition) — T, E.** In both modes, κ_t ≥ 0 and

  Ω ≤ −Σ_{t<T} w_{t+1}·(J0_t − κ_t) + 2U·w_T,

with Ω the alternation residual of `c5-followups.md` Theorem 1.1. Hence

  W·NC(σ̄) ≤ R̃_0 + R̃_1 − Σ_{t<T} w_{t+1} J0_t + Σ_{t<T} w_{t+1} κ_t + 2U w_T + U w_1 .

*Proof.*
1. Ω = Σ_t w_t a_t − Σ_{t<T} w_{t+1} b_t, where:
   * a_t = v(A_t) = Φ_t(x_0^t);
   * b_t = v(B_t) in cross, or Φ_t(x_0^{t+1}) := min_z L(x_0^{t+1} ⊗ y^{A_t}, z) in shared-cross.
2. Summation by parts gives Ω = −Σ w_{t+1}(b_t − a_t) + (boundary terms ≤ 2U w_T).
3. Cross: v_b(·, x_1^t) is concave (Lemma 2.1), with supergradient Q̂ at the endpoint, so
   b_t − a_t ≥ ⟨Q̂, Δp_0⟩ = J0 − κ. Monotonicity of supergradients gives κ ≥ 0.
4. Shared-cross: Φ_t is concave (a minimum of linear functions), with supergradient F at
   x_0^{t+1}, so b_t − a_t ≥ ⟨F, Δp_0⟩. For κ ≥ 0, split Q − F = (Q − G) + (G − F), where G is the
   supergradient of Φ_t at x_0^t:
   * ⟨G − F, Δp_0⟩ ≥ 0 by monotonicity;
   * Q − G ≥ 0, with equality on types of positive range (an equilibrium y is a best response
     there). Where the range is 0, Δx_0 ≥ 0.
5. Insert into Theorem 1.1 of `c5-followups.md`. ∎

*E (G2).*

| mode | T | Ω/W | Σ wJ0/W | Σ wκ/W | min κ | min slack |
|---|---|---|---|---|---|---|
| cross | 50 | +1.0e‑3 | +4.6e‑3 | 3.7e‑3 | −2e‑18 | −2e‑16 |
| cross | 200 | −4.9e‑4 | +2.0e‑2 | 2.0e‑2 | −4e‑17 | −3e‑16 |
| shared-cross | 50 | −2.8e‑4 | +4.8e‑3 | 5.1e‑3 | −1e‑17 | −2e‑16 |
| shared-cross | 200 | +6.0e‑3 | +1.6e‑2 | 2.2e‑2 | −1e‑17 | −3e‑16 |

The curvature is **not** negligible: it nearly cancels the linearized lookahead. Ω is small
because the *realized* gains are small.

**Consequences.**
1. **What remains open.** For cross and shared-cross with alternating PDCFR+, convergence reduces
   to two conditions:
   * #88's bilinear question (Σ w J0 ≥ −o(W), here on trunk rows, via the collapse-cost theorem
     with weights w_{t+1});
   * a curvature budget Σ w κ = o(W).
   With B's guard on seat 0's trunk rows, the first is enforced.
2. **Curvature.** κ_t ≤ 2U·‖Δx_0^t‖_1 (counterfactual units), so Σ w κ = o(W) if the w-mean of
   ‖Δx_0‖_1 → 0. If equilibrium selection is L-Lipschitz in x_0, then κ_t ≤ L‖Δx_0‖², and the
   w-mean of squared steps suffices.
   * LP vertex selection is not Lipschitz (parent §3 class (c)). In shared-cross, the zero-range
     part of κ is exactly the stale-selection term.
   * Hence **J** for exact LP solvers.
3. **Simultaneous updates — T.** Use one shared exact solve A_t per round. Both seats' values are
   computed against A_t at (x_0^t, x_1^t), and each seat accumulates its own part.
   * Then Σ x_0 B_0 + Σ x_1 B_1 = v(A_t) − v(A_t) = 0, so Ω ≡ 0 exactly.
   * Accumulation is exactly consistent, so NC(σ̄) ≤ (R̃_0 + R̃_1)/W, plus the solve's ranged gap if
     inexact.
   * Simultaneous CFR-D with PDCFR+ in the trunk therefore converges **as a theorem**, with no J or
     κ term. Played insertions add only Corollary 1.2's regret penalty.
   * Alternation buys speed at the price of this certificate (R: use simultaneous updates where a
     certificate is required).

## 3. Status

| Result | Label |
|---|---|
| Theorem 1.1, Corollary 1.2 (accumulator and regret under played insertion) | T, E |
| Theorem 1.3 (alternation term with insertions) | T\|L1, E |
| Corollary 1.4 (convergence conditions) | T\|L1 |
| Theorem 1.5 (B-guarded insertion) | T, given Phase C's B property |
| Lemma 2.1; Theorem 2.2 (cross and shared-cross decomposition) | T, E |
| Simultaneous shared solve: Ω ≡ 0 | T |
| Γ = o(W) unrestricted | open (#88) |
| Σ w κ = o(W) for exact LP selection | J |
| Convergence under persistent non-decaying insertion angles | E only (fixture converges; certificate does not) |
