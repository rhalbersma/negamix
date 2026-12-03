<!-- SPDX-License-Identifier: BSL-1.0 -->
# C4. Guarded PDCFR+ under approximate counterfactual feedback

This PR is stacked on #88 (88f0697) and is mathematical research only: no production code is
changed. Labels: **T** theorem (proof given and audited), **C** conditional or candidate,
**E** empirical diagnostic. The audit harness is `research/c_series/c4/c4_verify.py`; its
results are in `research/c_series/c4/sweep.jsonl`.

## 0. Setting

The setting is ledger §1 and Phase C (C0):
* alternating PDCFR+ schedule, α = 2.3, γ = 5, w_t = t^γ;
* exact accumulator algebra, finite perfect-recall zero-sum EFG;
* a seat-0 guard G ∈ {B, BH, DB, CB}, and seat 1 playing raw or H (as in #91's BH).

**What is exact and what is approximate.** The algorithm observes approximate counterfactual
values Q̂_t(I,a) = Q_t(I,a) + δ_t(I,a), and centres them against the played policy:

  ĝ_t(I) = Q̂_t(I) − ⟨p_t(I), Q̂_t(I)⟩𝟙 = g_t(I) + e_t(I),  e_t(I) = δ_t(I) − ⟨p_t(I), δ_t(I)⟩𝟙.

Policies, own reaches r_t(I), accumulators, predictions and every quantity computed from ĝ are
exact functions of the observed data. Only g, and quantities built from it, are unobserved.

Every Phase C argument that uses only the observed feedback carries over with g replaced by ĝ
and G by Ĝ = sup‖ĝ‖. In particular:
* the switching invariant E_t ≤ Ĝ (C1.2);
* ‖R̂_t‖ ≤ Ĝ√(3t);
* the signed ledger Σ w_t ĝ_t = w_T R̂_T − D̂_T.

The accumulators R̂ are the ones the algorithm actually maintains.

Two structural facts are used throughout:
* **(F1) Row-constant errors are invisible.** If δ_t(I,a) = c_t(I) for all a, then e_t(I) = 0.
  Only action-dependent (advantage) errors matter. The value bias of a state-value network at a
  row is harmless; its *relative* action-value errors are not.
* **(F2) Errors are already reach-weighted.** Counterfactual values carry the opponent and chance
  reach. If leaf or subtree values at the histories h ∈ I have errors ε_h, then
  δ_t(I,a) = Σ_{h∈I} π_{−i}(h)·ε_{h,a}. So
  |δ_t(I,a) − δ_t(I,a′)| ≤ ρ_t(I)·osc_{h,a}(ε), with counterfactual mass
  ρ_t(I) = Σ_{h∈I} π_{−i}(h). Rare rows carry small errors automatically. Zero-range rows
  (ρ = 0) carry none.

## 1. Weighted external regret — T

Let ε^i_reg(T) := max_{z∈X_i} Σ_{t≤T} w_t⟨z, −e^i_t⟩, the *regret approximation*. Then

  R^i_true(T) := max_z Σ_t w_t⟨z, g^i_t⟩ ≤ max_z Σ_t w_t⟨z, ĝ^i_t⟩ + ε^i_reg(T)
                ≤ w_T max_z⟨z, R̂^i_T⟩ − m̂^i_T + ε^i_reg(T),

where m̂^i_T = min_z⟨z, D̂^i_T⟩ ≥ 0 is the estimated unavoidable debt (C0). The first inequality
is max(a+b) ≤ max a + max b. The second is the estimated ledger.

**Error functionals for ε_reg**, from tight to loose:

| Name | Definition | Notes |
|---|---|---|
| cumulative | max_z⟨z, −Σ_t w_t e_t⟩ (DP over own sequences) | Exact. Allows cancellation over time. Computable only post hoc, or online if errors are known. |
| plan-weighted, action-dependent | Σ_t w_t η_t, with η_t := max_z Σ_I z(σ_I)·osc(δ_t(I)) | Uses ⟨z, e_t⟩ = Σ_I z(σ_I)⟨π_z(I) − p_t(I), δ_t(I)⟩ and \|⟨q − p, δ⟩\| ≤ osc(δ) for distributions q, p. One DP per iteration. With (F2), osc(δ_t(I)) ≤ ρ_t(I)·osc(ε). |
| box | η_t with osc replaced by sup_{δ∈B_t(I)}⟨π − p_t, δ⟩ | For per-action intervals δ(I,a) ∈ [l_a, u_a]. Uses action-dependent widths and the shift-invariance from (F1). |
| uniform | Σ_t w_t Σ_I max_a\|e_t(I,a)\| | Loosest. Ignores both that plans visit one action per row and reach. |

**Stochastic errors — T.** Let 𝔽_t be the information before the evaluation at the half-round of
round t. Assume that the conditional mean of δ_t(I,·) given 𝔽_t is row-constant (this includes
zero), and that |⟨z, e_t⟩| ≤ η̄_t almost surely.
* For each fixed pure plan z, Σ_t w_t⟨z, −e_t⟩ is a martingale, because p_t is 𝔽_t-measurable
  and (F1) applies.
* Azuma's inequality and a union bound over the pure plans Π_i (the maximum of a linear form over
  X_i is attained at a pure plan) give, with probability ≥ 1 − δ,

  ε^i_reg(T) ≤ √(2 log(|Π_i|/δ) Σ_t w_t² η̄_t²),

  hence ε^i_reg/W_T = O(η̄ √(log|Π_i|/T)), since Σw² ≍ T^{2γ+1} and W ≍ T^{γ+1}.
* log|Π_i| ≤ (#own rows)·log(max actions).

So unbiased action-dependent noise costs only O(T^{−1/2}) in the regret term. Systematic
action-dependent bias costs its plan-weighted size.

**Freezes (needed for §4) — T.**
* A frozen row keeps its policy, and its proof vector becomes Ẑ_{t+1} := d_tẐ_t (same
  direction, so centering at t+1 is unchanged).
* Then E_{t+1} = d_t‖Ẑ_t − R̂_t‖ ≤ d_t(E_t + ‖ĝ_t‖), because |R̂_t − b_t| ≤ |ĝ_t| coordinatewise.
* With raw or H moves (E ≤ Ĝ), M moves (E_{t+1} ≤ d_tE_t; the comparator needs only
  ⟨Ẑ_t, ĝ_t⟩ = 0) and freezes, we get E_t ≤ (1 + L_{t−1})Ĝ, where L is the current freeze-run
  length of the row.
* The regret step gives ‖R̂_t‖² ≤ ‖R̂_{t−1}‖² + Ĝ² + 2E_tĜ, so
  ‖R̂_T(I)‖ ≤ Ĝ√(3T + 2Σ_t L_t(I)).

## 2. Estimated versus true seat-level improvement — T

Let Ĵ_t := Σ_I r_{t+1}(I)⟨p_{t+1}(I), ĝ_t(I)⟩ (computable) and J_t := u(x_{t+1}, y_t) − u(x_t, y_t)
(true). By the PD identity, and because ⟨x_t, e_t⟩ = Σ_I r_t(I)⟨p_t(I), e_t(I)⟩ = 0 (centering),

  **Ĵ_t − J_t = ⟨x_{t+1} − x_t, e_t⟩ = Σ_I r_{t+1}(I)⟨p_{t+1}(I) − p_t(I), δ_t(I)⟩.**

The last equality uses Σ_a Δp = 0 at every row, which makes the row-constant part of e vanish.
* Only moved rows contribute; frozen rows contribute exactly 0. Own reach is exact.
* So the discrepancy is "policy movement × action-dependent value error", reach-weighted by the
  *new* own reach:

  |Ĵ_t − J_t| ≤ β_t := Σ_I r_{t+1}(I) β_t(I),  β_t(I) := sup_{δ∈B_t(I)}⟨Δp_t(I), δ⟩

  For a symmetric box this is Σ_a |Δp_a| u_a, and in general it is ≤ ½‖Δp‖₁ osc.
* Also |Ĵ_t − J_t| = |⟨x_{t+1}, e_t⟩| ≤ η_t, so the plan-weighted error bounds the budget error too.
* **Not a martingale.** p_{t+1} is chosen after seeing ĝ_t. For prediction rules the move is
  positively correlated with e_t, so 𝔼[Ĵ_t − J_t] ≳ 0 for unbiased noise: *the estimated account
  is optimistic*. (E: est − true > 0 for iid and biased errors in all 20 such sweep configurations.)

## 3. Convergence bound — T

The identity W_T·NC(X⁺, Ȳ) = R^x_true + R^y_true − Σ_t w_tJ_t (ledger §2) holds exactly for any
policy sequence. Combining §1 and §2:

  W_T·NC(X⁺, Ȳ) ≤ Σ_i [w_T max_z⟨z, R̂^i_T⟩ − m̂^i_T]   (optimization)
                 + ε^x_reg(T) + ε^y_reg(T)               (regret approximation)
                 + Δ_T − Σ_t w_tĴ_t                       (budget approximation and account)

with Δ_T := Σ_t w_t(Ĵ_t − J_t).
* **B or BH** (estimated account Σ wĴ ≥ 0): the last line is ≤ Δ_T.
* **DB with estimated debt** (Σ wĴ + m̂^x + m̂^y ≥ 0): the m̂ terms cancel, giving the same form.
* **CB** (§4): Σ wJ ≥ Σ w(Ĵ − β) ≥ 0, so the last line is ≤ 0 and Δ_T disappears.
* The code's pre-update average differs by O(1/T).

Hence

  NC ≤ Ĝ·O(√((T + ΣL)/T²)) + (ε^x_reg + ε^y_reg)/W_T + [Δ_T]_+/W_T.

**Sufficient conditions for NC → 0 — T:**
1. Ĝ bounded (bounded estimated feedback).
2. ε^i_reg(T)/W_T → 0. This holds if avg_w η_t → 0, or if the errors are conditionally
   action-unbiased (§1) with η̄ bounded.
3. [Δ_T]_+/W_T → 0, or the conservative test is used. Since |Ĵ − J| ≤ η_t, avg_w η_t → 0 implies
   2 and 3. Unbiased noise alone does **not** imply 3: the optimism bias stays positive unless the
   movement or the error vanishes.
4. Σ_t L_t = o(T²) for convergence, or O(T) for the O(T^{−1/2}) rate. This is trivial without
   freezes.

The approximation floor is therefore avg_w(η^x + η^y + |Ĵ − J|) ≤ 3·avg_w η.

## 4. Conservative safeguard and the guaranteed fallback — T

**CB-PDCFR+** (seat 0):
* Candidates raw, H, M are accepted iff A^c_{t−1} + w_t(Ĵ_t − β_t) ≥ 0, where
  A^c_t := Σ_{τ≤t} w_τ(Ĵ_τ − β_τ).
* The fallback is a **row-selective freeze**: rows with ĵ_t(I) < β_t(I) keep p_t(I); the other
  rows take the raw move.

*Guarantee.*
* Frozen rows have Δp = 0. Their true improvement is r_{t+1}(I)⟨p_t(I), g_t(I)⟩ = 0 exactly
  (true g is centred against p_t), whatever the error and whatever the change in reach.
* Moved rows satisfy r_{t+1}(ĵ − β) ≥ 0, so the fallback always passes.
* Since J_t ≥ Ĵ_t − β_t, we get Σ_τ w_τJ_τ ≥ A^c_t ≥ 0 for all t, *with the true improvement*.
* Moves are binary per row: a partial move θΔp scales both ĵ and β by θ, so it can't rescue a
  failing row.

**M is not a guaranteed fallback under uncertainty.** M enforces ĵ ≥ 0 with respect to ĝ, but
the true j = ĵ − ⟨Δp, δ⟩. Two-action counterexample:
* take p_t = (½, ½), g = (ε, −ε) and δ = (−2ε, 2ε), so ĝ = (−ε, ε);
* M (and raw) move toward action 2: ĵ > 0 but j = −(p_{t+1,2} − ½)·2ε < 0.

(E: M's true seat improvement was negative on 42–745 of 1500 iterations across the Kuhn sweep.)

**Cost of the freeze.** It breaks prediction tracking at frozen rows (E grows linearly in the run
length) and stalls learning there. A guaranteed fallback exists, but it trades the budget
guarantee for the slack term ΣL in the optimization bound.

**Information requirement.** β needs *per-row, per-action* error bounds B_t(I). A scalar
accuracy statement about a ranged value — for example the error of the root value, or of the
value under the current range — does not bound ⟨Δp(I), δ(I)⟩ at individual rows: typed errors
can cancel in the aggregate. Without typed bounds the conservative test must use worst-case
widths u(I,a) = ρ_t(I)·ū, where ū bounds the leaf or subtree error. That is valid but loose.

**Numerical hazard (E, implementation note).**
* Near convergence, ĝ is the cancellation residue of O(1) values. Here ‖ĝ‖ ≈ 1e‑12, and
  centering holds only to about 1e‑17 absolute.
* M's root λ* ≈ |⟨ĝ, b⟩|/‖ĝ‖² then amplifies rounding noise: λ* ≈ 9·10⁶ and a 1.4e‑5 policy move
  were observed, where exact arithmetic gives ≤ 7e‑10 (Kuhn, reverse model).
* A native M fallback should treat f(1) ≥ −τ (τ of the order of the centering rounding error) as
  monotone, i.e. skip the correction. This affects #91's guards only when they fall back to M.

## 5. Adversarial audit (E)

Harness: `c4_verify.py`, on the repository trees with exact reach and true feedback computed
alongside.
* Error boxes: |δ(I,a)| ≤ ε·ρ(I)·s(I,a), with s ∈ [0.2, 1] fixed per action.
* Models: iid uniform; biased (systematic, in [0, u]); adversarial (u·sign g); targeted (raise
  every action the raw candidate moves toward); reverse (−u·sign g, which flips small true
  feedback).

Checked at every iteration of every run:
* the NC identity;
* the identity Ĵ − J = Σ r_{t+1}⟨Δp, δ⟩;
* β ≥ Ĵ − J;
* the switching-plus-freeze invariant;
* the regret split R_true ≤ R̂ + ε_reg;
* the final bound.

Across 30 sweep configurations and 10 exploratory runs:
* All identities held to ≤ 4e‑16, and **there were no bound violations**.
* The only invariant excess was the floating-point M artefact above (≤ 1e‑5 absolute, reverse
  model only).

Selected rows (full table in `sweep_table.md`; NC in game units, T = 1500 for Kuhn and 600 for
Leduc):

| Game | model | ε | guard | NC | bound | min true acct | est − true acct (/W) | ε^x_reg/W | Σwη/W (plan) | uniform/W | M true J<0 | freeze iters (max run) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Kuhn | iid | 0.05 | B | 5.0e‑4 | 1.3e‑3 | 0 | +2.4e‑4 | 3.8e‑4 | 4.2e‑2 | 4.2e‑2 | – | 0 |
| Kuhn | iid | 0.05 | CB | 5.5e‑4 | 1.6e‑3 | 0 | +1.6e‑4 | 4.0e‑4 | 4.2e‑2 | 4.2e‑2 | 60/695 | 608 (17) |
| Kuhn | biased | 0.05 | B | 4.6e‑3 | 1.3e‑2 | 0 | +7.1e‑5 | 7.7e‑3 | 2.6e‑2 | 2.6e‑2 | – | 0 |
| Kuhn | reverse | 0.01 | M | 6.9e‑3 | 6.9e‑3 | 0 | +6e‑12 | 3.5e‑3 | 1.5e‑2 | 1.5e‑2 | 745/1500 | 0 |
| Kuhn | reverse | 0.05 | CB | 2.6e‑2 | 2.6e‑2 | 0 | −2e‑8 | 1.7e‑2 | 7.4e‑2 | 7.4e‑2 | 57/194 | 184 (100) |
| Leduc | iid | 0.02 | B | 2.3e‑3 | 4.1e‑3 | 0 | +1.2e‑4 | 9.0e‑4 | 4.8e‑2 | 7.7e‑2 | – | 0 |
| Leduc | biased | 0.02 | B | 4.8e‑3 | 9.4e‑3 | 0 | +2.9e‑5 | 4.7e‑3 | 2.8e‑2 | 4.5e‑2 | – | 0 |
| Leduc | reverse | 0.02 | CB | 2.6e‑2 | 2.7e‑2 | 0 | −1.4e‑4 | 1.1e‑2 | 9.5e‑2 | 1.5e‑1 | – | 0 |

Observations (E):
1. The NC floor tracks the regret-approximation term, not the budget term. Unconservative B's
   *true* account never went negative in any configuration, including the targeted and reverse
   adversaries.
2. Cancellation matters. For iid errors the cumulative ε_reg is 50–110× below the per-step
   plan-weighted sum. For biased errors it is only 3–6× below, as §1 predicts.
3. Reach-weighted plan bounds are 0.62× the uniform bound on Leduc. They are equal on Kuhn, whose
   small trees give one row per plan branch.
4. The estimated account is optimistic for iid and biased noise and pessimistic for the reverse
   model, matching the sign analysis of §2.
5. CB is invasive on Kuhn (freezes on up to 51% of iterations, runs up to 100) without improving
   NC, and never freezes on Leduc. Its value is the *guarantee*, not the performance.

## 6. Status summary

* **T:**
  * regret under approximate feedback;
  * the estimated-versus-true improvement identity and reach-weighted, action-dependent bounds;
  * the convergence bound separating optimization, regret approximation and budget approximation;
  * sufficient conditions;
  * the martingale bound for action-unbiased noise;
  * the conservative safeguard with its guaranteed row-freeze fallback;
  * the M-is-not-guaranteed counterexample;
  * the freeze-aware invariant.
* **C:**
  * whether [Δ_T]_+ = o(W_T) holds for unconservative B/BH under unbiased noise without vanishing
    error. It is not implied, and it was not observed to fail;
  * practical tightness of the box bounds for neural evaluators (needs typed error models: C5/C6).
* **E:** the sweep above. It uses synthetic error models, not a neural evaluator.

**Inputs to C5/C6:**
* (F1) and (F2) say the relevant accuracy notion is *typed, reach-weighted advantage error*.
* The conservative test needs per-row action intervals. Scalar ranged accuracy is insufficient.
