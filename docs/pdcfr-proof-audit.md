<!-- SPDX-License-Identifier: BSL-1.0 -->
# Audit of `docs/pdcfr-proof-ledger.md` (PR #88, head 31072a8)

Scope: Phase A. Every claim in §1–9 was checked by hand against `optimizer.hpp` /
`cfr_optimizer.py` (`apply_seat`, Kind 3, `pdcfr+` = α 2.3, γ 5, damping 1). Each
identity and inequality was also checked numerically on the exact recurrence. The
scripts are in `audit/`. Status labels: **T** theorem (proof checked), **C**
conditional theorem, **O** obstruction to a proof technique (not a counterexample),
**F** framework/sketch, **✗** error.

Bottom line: no error that changes a conclusion. The ledger's labelling is honest.
Unrestricted convergence remains **open**. No counterexample was found: random and
structured matrix games up to 60×63, plus Kuhn poker, all have NashConv decaying
much faster than T^{-1/2}.

## §1 Recurrence and ordinary regret — T

* The code matches the ledger. Seat 0 updates against frozen `y_t`, then seat 1
  against `x_{t+1}`. `previous_positive = d_{rt-1}` and `predicted_fade = d_{rt}`.
  The baseline uses the pre-update `p_t`. The average fade `((t-1)/t)^γ` gives
  weight ∝ t^γ on the *pre-update* realization plans x_t and y_t. Zero mass falls
  back to `1/counts[i]`.
* Initialization is irrelevant at `rt = 1` because `d_0 = 0`. The Python
  `state_from(regret_mass=.1)` default is therefore harmless. It matters only with
  a nonzero `regret_clock` offset (resume), which the ledger excludes.
* Checked:
  * `Z_{t+1} = [d b + (1+d)g]_+ = [(1+d)R_t − b_t]_+`.
  * `‖Z_t − b_t‖ ≤ ‖g_{t−1}‖` (projection is nonexpansive and b ≥ 0).
  * `<Z_t, g_t> = 0`, including at zero mass.
  * `‖R_t‖ ≤ G√(3t)`.
  * The signed ledger.
  * `w_{t+1} d_t ≥ w_t`, since (1+1/t)^γ ≥ 1+1/t ≥ 1+t^{−α} for α, γ ≥ 1.
  * The PD identities. They hold for every realization plan, with no division,
    because Σ_a z(I,a) = z(σ_I).
  * The upper bound on external regret. The recursive maximization is not needed:
    `<z, L> ≤ w_T Σ_I ‖R_T(I)‖_1` directly.

## §2 Alternating identity — T

`W·NC(X⁺, Ȳ) = R_x + R_y − Σ w J^x` is exact. Numerically it holds to 1e‑16·W.
`J^x − J^y` telescopes, and the shift from X⁺ to the code's X̄ is O(1/T).

**Addition.** §7 gives `avg_w J^x = −Σ_i C_i(z̄_i) + O(T^{−1/2})`, with C_i ≥ 0.
So avg J^x is asymptotically **non-positive**. The sufficient condition
"liminf avg J ≥ 0" is therefore *equivalent* to the averaged clipping exposure
Σ_i C_i(z̄_i) → 0. This is worth stating in §2.

## §3 Local potential and the nine-action theorem — T (matrix games; EFGs with unit own reach)

Every step checks, both by hand and numerically (40 random games, every step,
violations at most 1e‑14):
* The projection inequality, using w = d Z_t in the variational inequality and
  then polarization.
* The coordinatewise bound `|Z_{t+1} − d b| ≥ (1+d)|V_{t+1}|`. There are three
  cases; the unclipped case is an equality.
* `b_t ≥ κ_t Z_t`.
* `<Z_t, Z_{t+1}> ≥ dκ‖Z_t‖²`.
* The constant 2/(1+√n). The Cauchy minimizer is S = √n − 1.
* The limit (1+√n)/4.
* The bounded-Ψ unrolling. b_t ≤ (b_{t−1}+Z_t)/2 because d/(1+d) ≤ ½. Growth 2^k
  is balanced against decay 2^{−k}, which gives the log factor.
* Positive mass never collapses.
* The activation step. Before activation g ≡ 0, since centering against uniform
  together with g ≤ 0 forces g = 0.

Corrections and precisions:
1. **Telescoping error.** The O(w_T) remainder comes mainly from the weight ratio
   w_{t−1}/w_t = 1 − γ/t, not from "summable discount error":
   Σ γ w_t Ψ_t / t = O(T^γ) = O(w_T). The result is unchanged, because bounded Ψ
   is needed.
2. In the ratio bound, n should be the support size of Z_t. That is sharper, and
   it is what the proof uses.
3. **Activation endpoint.** The inequality divides by s_t = 0 there. Handle this
   step directly: `j_t = ‖R_t‖²/‖R_t‖_1 ≥ (1+d)/2·Ψ_{t+1}`, and Ψ_{t+1} ≤ G.
4. **Feedback-variation corollary.** This one is dimension-free. All norms used
   are 2-norms, and s_{t+1} ≥ ‖Z_{t+1}‖_2 ≥ dκ‖Z_t‖_2.

## §4 EFG activation debt — identities T; convergence C / open

Checked:
* J = Σ r_new j (numerically on Kuhn poker, to 4e‑16).
* The product-difference factorization.
* `Δp·D = h·D̃/s_new`, which uses p_old·D̃ = 0.
* The completed square c‖D̃‖²/(2 s_new).
* The non-witness (cε against ε²).

Correction: `‖Z_new − Z‖ ≤ 3G + (1−d_t)‖b_t‖`. So the bound is
`‖Δp‖_1 ≤ 6√n G/s_new + o(1)`, not exactly 6√n G/s_new. The extra term is at most
t^{−α}G√(3t) → 0.

The square-index block switching argument is unproved, as the ledger says.

## §5 Periodic local obstructions — O (correct)

**State the classified object explicitly:** nonconstant scalar cycles with
cyclic energy E = Σ v_t z_t ≥ 0. Some action must have one, because
Σ_actions E = Σ z·k ≥ 0. The claim is:
* none for P = 2–4;
* only (0,a,2a,2a,a) for P = 5, with E = 0;
* E > 0 first appears at P = 6.

An exhaustive integer-grid search confirms it (entries up to 40/40/30/24/12 for
P = 2..6).

A case-free proof that also covers real values:
* E = −½Σv² + Σ v_t h_{t−1}, where h has the sign of v_{t−1} and no larger
  magnitude. Hence `v_t h_{t−1} ≤ [v_t v_{t−1}]_+`.
* Within a sign run of length L, the lag‑1 sum is at most cos(π/(L+1))‖run‖²
  (the top eigenvalue of the path graph). So
  `E ≤ Σ_runs (cos(π/(L+1)) − ½)‖run‖² − (losses at direct +→− steps)`.
* Length‑1 runs cost ½. Length 2 is neutral. A sign that occurs as a single step
  costs ½S² ≥ ½‖other sign‖², which no gain cos − ½ < ½ can repay.
* For P ≤ 4 every run pattern fails. For P = 5 equality forces two equal
  length‑2 runs, a zero step at +→−, and a clip to zero at −→+. That is exactly
  (a,a,0,−a,−a).
* The one remaining pattern, (3,2), has a bound whose supremum is 0, attained
  only on the degenerate boundary (checked numerically).
* Without clipping, the same bound is the Fourier identity
  E = ½Σ_k (1 − 4 sin²(πk/P))|v̂_k|²/P.

Other checks:
* **Five-cycle.** v, z, the five rotated copies, centering and mass 7a are all
  correct. The debt K at phase 4 is admissible: r_5 = 0, z_4 = z_5 = 0, so
  centering and j are unaffected.
* **Six-phase witness.** Re-verified independently with 60-digit arithmetic:
  * The accumulator recurrence holds with no clipping.
  * Per-phase centering holds (residual < 1e‑50).
  * The numerators (−47, 861, 1704, 347, 1746, 2619) match.
  * h_0 = −20.81.
  * The companion script's N = 10^10 bound is a valid rigorous certificate
    (integer square-root bounds, exact h).
  * **Minimal replication N = 26,277,324**, which gives about 5.3·10^7 actions.
    J is monotone in N.
  * So "in all dimensions" should read "**not dimension-free**". By the
    undiscounted §3 chain, any negative local cycle needs support ≥ 10 at some
    phase. Whether the gap between 10 and ~5·10^7 can be narrowed is open.

## §6 Temporal embedding — T

All of the following hold:
* C_st = U_{s,s−1} − U_tt.
* The construction of F and H, and X^T F = H^T Y.
* M = F Y^† + (X^†)^T H^T (I − Y Y^†) reproduces both feedback sequences
  (numerically to 2e‑15). It needs full column rank, so P ≤ min(n_x, n_y).
* A_h + B_{1−h} = J.
* Every permutation sums to J.
* Ĉ ≥ C gives an upper bound on J.

Precision: the script computes only rotation 0. The "all relative rotations"
claim is still right because B_h is rotation-invariant, so
`Σ_t Ĉ_{t+4,t} = A_4 + A_3` for every rotation. The margin is
A_4 + A_3 − J = −3.04 at the minimal N, and the assignment margin is −28.9.

## §7 Global clipping ledger — T

`G_T = −c_T + O(T^{−1/2})` is **two-sided**. Both remainders have the right order,
and the discount part is O(T^{1/2−α}).

The NC identity, the formula for avg J, and the reduced-cost form
`C(z) − min C = Σ z λ` (the root terms telescope) are exact. They were checked
numerically on matrix games and on Kuhn poker.

## §8 Support turnover — T

`J_B ≥ −w_b M_B − K_B` is correct. Wording fix: the discount corrections are not
"discarded". They enter with a positive coefficient and a minus sign, and are
absorbed through Σ(w_{t+1}d_t − w_t) ≤ w_b − w_a.

The rates and the lag-exposure bound are correct. k ≤ G is bounded. Note that
E_T(0) need not vanish on the y side, because z^y_t = y_t.

## §9 Stationary measures — F

The algebra is correct:
* the Λ decomposition (Λ ≥ 0 by concavity of min);
* covariance cancellation;
* "both players active";
* the undiscounted energy 4<g, Z_new> ≥ 4‖V_new‖² − ‖V‖² + ‖ΔZ‖².

Remaining formal gaps:
* Constancy of frozen p within an ergodic component (shift-invariant, hence
  constant a.s.).
* Integrability of s_new·j when Z is unbounded.
* Undiscounted limit dynamics: (1−d_t)R_t ≤ t^{−α}G√(3t) → 0 is fine.

## §10

Not audited. The literature citations were not checked.

## Status summary

* **T:** §1, §2, §6, §7, §8, the §3 nine-action theorem, and the §4 identities.
* **O:** §5. Correct, with the minimal-N and dimension precision above.
* **C:** feedback-variation convergence, support turnover, and fixed-lag exposure.
* **Open:** unrestricted EFG and matrix games with ≥ 10 actions per player.

---

# Phase B: unrestricted problem

Scripts are in `research/pdcfr_audit/`; the commands are in its README.

## B0. Literature transfer: Nguyen, Anagnostides, Zhang, Sandholm (arXiv:2611.02521)

Their setting:
* Finite two-player zero-sum **normal-form** games, with undiscounted PRM+-type
  clipping.
* Prediction multiplier λ: 0 is RM+, ½ is HPRM+, 1 is PRM+.
* Strategies are taken from the prediction, and averages are uniform.
* Alternation is row-first: x^{(t)} from A y^{(t−1)}, y^{(t)} from x^{(t)}. This is
  the same order as Negamix (seat 0 updates against frozen y_t, seat 1 sees
  x_{t+1}).

Their results:
* O(1/T) average-iterate convergence via an alternating RVU property, for
  IR‑PRM+ and HPRM+ (Props. 5.3, 5.9, 5.13).
* O(T^{−1/2}) best-iterate convergence and convergence of the iterates
  themselves (Thm 7.5).
* A separation between simultaneous and alternating HPRM+ (Thm 8.1).
* Prop. 6.1: for every fixed λ > ½, including PRM+, there is a bounded 2‑D
  sequence that breaks Alt‑RVU. Regrets shrink geometrically while the
  strategies cycle.
* They state explicitly that no average-, best- or last-iterate guarantee is
  known for Alt‑PRM+. Their CFR experiments come with no CFR-level proof.
  DCFR and PDCFR+ appear only as baselines.

| Item | Transfers to Negamix (α 2.3, γ 5, EFG, λ = 1)? |
|---|---|
| Alternating-regret decomposition | Yes, but the ledger's §2 identity is the exact discounted, weighted EFG version; use ours. |
| Alt‑RVU ⇒ O(1/T), Thms 5.x/7.5 | **No.** They are proved only for λ = ½ or IR, in undiscounted normal form with uniform weights. λ = 1 fails Alt‑RVU (Prop. 6.1). |
| Prop. 6.1 (PRM+ fails Alt‑RVU) | Yes, as an obstruction to *that proof technique*. It is not a non-convergence result. It sits in 2‑D, where our nine-action theorem already gives average convergence. |
| HPRM+ as a modification | Only as a lead (ledger §10). With discounting the half coefficient is not preserved in scaled coordinates, so a separate proof is needed. |
| CFR / EFG guarantees | None are proved in the paper. |

## B1. Collapse-cost theorem (principal unrestricted conditional result) — T

**Setting.** Ledger §1: exact arithmetic, fixed finite perfect-recall
zero-sum EFG, schedule `pdcfr+`, regret clock = average clock = t, no restarts.

**Notation, per row I of player i:**
* Ẑ_t is the *played* prediction: p_t = Ẑ_t/s_t with s_t = ‖Ẑ_t‖_1, and the
  uniform fallback when s_t = 0.
* Ẑ_1 := 0, and b_t = d_{t−1}R_{t−1}.
* V_t := Ẑ_t − b_t. Then **V_1 = 0 for every R_0**, because d_0 = 0.
* e_t := ⟨g_t, Ẑ_{t+1}⟩.
* a_t := (1+d_t)/2 and β_t := d_t²/(2(1+d_t)).
* r_t(I) is the own reach of I under x_t (for player 1, under y_t).

**Lemma 1 (one-step energy).** For every t ≥ 1, and *any* played history Ẑ_t ≥ 0
(centering gives ⟨g_t, Ẑ_t⟩ = 0, also at zero mass), the predictive step
Ẑ_{t+1} = [d_tR_t + g_t]_+ satisfies

e_t ≥ a_t‖V_{t+1}‖² − β_t‖V_t‖² + ‖Ẑ_{t+1} − d_tẐ_t‖²/(2(1+d_t)).

*Proof.* Use the variational inequality of the projection onto the orthant at
d_tẐ_t. Polarize. Then use the three-case coordinatewise bound
|Ẑ_{t+1} − d_tb_t| ≥ (1+d_t)|V_{t+1}|. No mass, dimension or reach assumption is
needed. (Verified to 1e‑14, with arbitrary switching histories:
`safeguard_lemma.py`.)

**Lemma 2 (zero mass).** s_{t+1}(I) = 0 can occur only before the row's first
activation, and there g_t(I) ≡ 0, so e_t = j_t = 0. After activation, s_t > 0
forever.

*Proof.*
* For t ≥ 2, Ẑ_t ≤ (1+d_{t−1})R_{t−1} because g_{t−1} ≤ R_{t−1}. So
  b_t ≥ κ_tẐ_t with κ_t = d_{t−1}/(1+d_{t−1}) > 0.
* Hence ⟨Ẑ_t, Ẑ_{t+1}⟩ ≥ ⟨Ẑ_t, d_tb_t + (1+d_t)g_t⟩ ≥ d_tκ_t‖Ẑ_t‖² > 0
  whenever Ẑ_t ≠ 0.
* If Ẑ_t = 0, induction gives R_{t−1} = 0, so b_t = 0 and
  Ẑ_{t+1} = (1+d_t)[g_t]_+.
* If that is 0, then g_t ≤ 0. Centering against the uniform policy then forces
  g_t = 0. ∎

**Theorem (collapse cost).** Define ω_t(I) = w_t r_{t+1}(I)/s_{t+1}(I) when
s_{t+1}(I) > 0, and 0 otherwise (this includes r_{t+1}(I) = 0). Then

  Σ_{t≤T} w_t J^i_t ≥ −Γ^i_T,  Γ^i_T = Σ_{t=2}^{T} Σ_I [β_t ω_t(I) − a_{t−1} ω_{t−1}(I)]_+ ‖V_t(I)‖².

*Proof.*
* Perfect-recall PD gives J^i_t = Σ_I r_{t+1}(I) j_t(I), with no division.
* By Lemma 2, w_t r_{t+1} j_t = ω_t e_t in all cases.
* Multiply Lemma 1 by ω_t ≥ 0 and telescope.
* The t = 1 term vanishes because V_1 = 0. Drop the nonnegative movement terms
  and a_Tω_T‖V_{T+1}‖². ∎

**Threshold.** A term is positive iff

  (w_t/w_{t−1}) · (r_{t+1}/r_t) · (s_t/s_{t+1}) > θ_t := (1+d_{t−1})(1+d_t)/d_t².

* θ_t → 4, but it is not monotone: θ_2 = 3.976, θ_3 = 4.113, θ_10 = 4.017.
* The effective bound on reach × mass is θ_t (w_{t−1}/w_t)
  = 4(1 − γ/t + O(t^{−2} + t^{−α})). Its values are 0.12, 2.37, 3.80 and 3.98
  at t = 2, 10, 100 and 1000.
* So "fourfold collapse" is exact only asymptotically. Early steps can cost at
  milder ratios, but with weight O(w_{t_0}).

**Corollary (convergence).**
* By ledger §2, W_T·NC(X⁺, Ȳ) = R_x + R_y − Σ w_t J^x_t, exactly.
* Σ w(J^x − J^y) = O(U w_T).
* By §1, R_i = O(T^{γ+1/2}).
* Hence NC(X⁺, Ȳ) ≤ O(T^{−1/2}) + min_i Γ^i_T / W_T. The code's average X̄
  differs by O(1/T).
* **Convergence holds whenever either player's collapse cost is o(W_T).** There
  is no dimension, branching, stable-support or bounded-regret assumption.

**Consequences:**
* *Normalization collapses need small mass.* s_{t+1} ≥ d_tκ_t s_t − (1+d_t)‖g_t^−‖_1.
  A mass-only collapse needs s_t ≲ 8‖g_t^−‖_1 asymptotically.
* *Nine-action theorem as a corollary.* For n ≤ 8 actions with unit reach,
  s_t/s_{t+1} ≤ (1+√n)/(2d_tκ_t) stays strictly below 4(1 − γ/t) eventually, so
  Γ = O(w_{t_0}). At n = 9 the margin is O(1/t) and the §3 bounded-Ψ lemma is
  needed. So n = 9 is the exact boundary of the pure-ratio argument.
* *§4 activation debt* is the reach part of Γ.

**Audit of edge cases:**
* Zero mass: Lemma 2.
* Zero own reach: ω = 0, and no division anywhere.
* Discount factors: exact a_t and β_t; no limit is taken.
* Initialization: R_0 is irrelevant because d_0 = 0, so V_1 = 0. With a nonzero
  clock offset (resume) V_1 ≠ 0 and the stored scale of Ẑ is lost. That is out
  of scope, as in the ledger.
* Lemma 1 needs only ⟨g_t, Ẑ_t⟩ = 0. That holds for any played Ẑ, which is
  what B5 uses.

## B2. Cloned actions: a finite-budget stress test, not evidence either way

Kept as originally reported (`clones.py`, `clones2.py`): random 2–5-action games
with clone multiplicities up to 10^7.
* NC ≈ 1 persists to T = 10^5.
* At full multiplicity NC is falling by 10^6 (0.98 → 0.23; 0.69 → 0.012;
  0.50 → 9e‑4).
* With multiplicities shrunk to mult^{1/2} or mult^{1/4} it reaches about 1e‑15.

This is consistent with the √n constant of the ordinary bound. It proves neither
convergence nor non-convergence.

## B3. Collapse instrumentation on Negamix games

`collapse_efg.py` re-implements `apply_seat` (Kind 3). In every run below,
**parity with the repository's own `advance` was exactly 0.0**, except Leduc at
T = 6000, which ran without the parity check. Cause attribution:
* **norm**: the mass ratio alone (times the weight ratio) exceeds θ_t;
* **reach**: the reach ratio alone does;
* **comb**: only their product does.

Units are as in the repository (NC = sum of both best-response values).

| Game | T | NC(X⁺,Ȳ) | NC(code avg) | (R_x+R_y)/W | avg J^x | Γ^x/W | Γ^y/W | events x (t>10) | dominant cause |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| KP3 (Kuhn) | 5000 | 1.5e‑16 | 1.1e‑16 | 5.3e‑17 | 4.3e‑17 | 2.0e‑20 | 1.2e‑20 | 9 (0) | norm |
| KP13 | 2000 | 2.3e‑15 | 2.5e‑15 | 4.7e‑15 | 2.5e‑15 | 4.7e‑18 | 2.5e‑18 | 46 (0) | norm; reach 12% |
| Leduc | 1000 | 9.2e‑4 | 9.0e‑4 | 1.9e‑3 | 9.6e‑4 | 1.7e‑7 | 2.6e‑11 | 1846 (1658) | **reach** (>99.9%) |
| Leduc | 6000 | 2.8e‑5 | 2.9e‑5 | 6.3e‑5 | 3.6e‑5 | 4.1e‑12 | 5.7e‑16 | 2047 (1859) | **reach** |
| LD6 | 300 | 1.8e‑8 | 1.9e‑8 | 1.8e‑8 | 6.2e‑10 | 5.6e‑13 | 7.3e‑13 | 288 (18) | norm 81%, reach 19% |

Checks:
* `W·NC(X⁺,Ȳ) = R_x + R_y − ΣwJ^x` held to ≤ 2e‑16 in every run.
* Σ w J ≥ −Γ held in every run.
* avg J is positive throughout, so the certificate (R_x+R_y)/W − avg J^x is
  tight.
* Leduc is the only game with persistent late collapses, and they are
  **own-reach activations**, not normalization collapses. Their cost is
  negligible: Γ/W falls from 1.7e‑7 to 4e‑12 while NC falls from 9e‑4 to 3e‑5.
  Only 201 new events occurred between T = 1000 and 6000.

## B4. Coupled periodic-orbit search (undiscounted limit dynamics) — no orbit found

**Corrected identity.** For a periodic orbit, NC(cycle average) =
−J/P − m_x − m_y, where m_i = min_a c̄_i(a).
* The fixed x witness has m_x = 0: it carries no debts.
* y always has a **debt-free pad action** (constant accumulator, g = 0), so
  m_y = 0.
* A feasible match would therefore have NC = −J/6 = 0.01135 > 0 (witness units).

**Necessary condition for exact orbits.** In the undiscounted limit,
‖Ẑ_{t+1}‖_2 ≥ ½‖Ẑ_t‖_2. So:
* min_t ‖Ẑ_t‖_2 ≥ max_t ‖Ẑ_t‖_2 / 32 over a period-6 orbit;
* zero mass at some but not all phases is impossible;
* zero mass at all phases gives the trivial orbit.

Mixed zero-mass phases are not modelled. The **L2** profile is used as a
rejection test. **L1** can collapse through replication while L2 does not.

**First LP: discarded as vacuous.** It fixed both players' mass profiles. It
returned exposure 0, but it admits only non-cycling solutions.

**Column-generation LP** (`colgen.py`):
* x is fixed to the six-phase witness (N = 10^8, J = −0.0681).
* §6 realizability gives the target D^y_{tu} = T_tu(b).
* y lives in the replication cone:
  * energy columns λ, with mass ≥ ελ (copy constraint; exact after rescaling x);
  * mass-only columns;
  * debt columns, with per-copy debt ≤ κ × the carried mass;
  * the debt-free pad.
* The phase‑1 objective is the L1 residual. Pricing **enumerates all integer
  cycles with entries ≤ 6 (117,648)** every iteration.

Results, all retained:
* **b = 0:** the optimal residual is **3.6515·10⁻³ for every ε ∈ [10⁻⁶, 10⁻¹]
  and every κ ≥ 10²** (8.26·10⁻² at κ = 10).
  * With exhaustive pricing, the restricted master's dual certifies this floor
    over the whole library.
  * The best near-solution uses 10 energy columns, 2 mass-only columns and
    8 debt columns.
  * Its L1 mass sits on one phase, carried by dust coordinates. Its L2 profile
    is [0.50, 0.026, 0.024, 0.027, 1, 0.50]: min/max ≈ 0.02–0.04 depending on
    the parameters, which mostly *fails* the 1/32 test.
* **Random b** (20 samples, scale 0.1–2× the witness entries): residuals from
  0.10 to 39.8.
* **Descent:** finite-difference descent from the best samples did **not**
  finish within the time box (more than 60 min on the first candidate). There
  is no result, and the log is kept as `research/pdcfr_audit/scan_K6_log.txt`.
* **Nelder–Mead** with full column generation was abandoned: too slow.

**Scope of exclusion.** This is numerical and conditional on all of the
following:
* x equal to this particular witness;
* period 6;
* y cycles with entries ≤ 6 in the replication cone;
* the sampled b and local descent.

It certifies infeasibility at b = 0 only, up to LP tolerances. It is **not**
evidence of unconditional convergence. Orbits with other x cycles, longer
periods, non-integer y cycles, or b outside the explored region are not excluded.

## B5. Selective safeguard — proved sketch; practically restrictive

**Fallback lemma** (verified, `safeguard_lemma.py`). Playing the non-predictive
Ẑ_{t+1} = d_tR_t at a step gives e_t ≥ −(d_t/4)‖V_t‖² and V̂_{t+1} = 0. This
holds for any played history.

*Proof.*
* Clipped coordinates have R_t = 0, so they contribute nothing to ⟨g, R⟩.
* Centering against the played Ẑ_t gives Σ_unclipped g Ẑ_t ≥ 0.
* Complete the square: g² − gV ≥ −V²/4.

Since d_t/4 ≥ β_t, Lemma 1 and the fallback lemma chain together under arbitrary
switching. The §1 regret bound is unaffected, because ‖Ẑ_t − b_t‖ ≤ G still holds.

**Mass-gated safeguard.** At row I, use the PDCFR+ prediction iff the candidate
mass ‖[d_tR_t + g_t]_+‖_1 ≥ M_t(I); otherwise play d_tR_t. Everywhere else the
updates are unchanged.

**Claim (sketch, needs audit).** Take M_t(I) ≥ C·Ḡ_I, where Ḡ_I is an *a priori*
bound on ‖g^−(I)‖_1, with C large enough that the mass lemma gives
s_{t+1} ≥ 3s_t/8. Then:
* A positive cost at step t needs V_t ≠ 0. That means step t−1 was predictive,
  so s_t ≥ M_{t−1}.
* Mass-only collapses are then excluded for t ≥ t_0.
* The remaining reach-driven terms are each ≤ c·w_t Ḡ_I²/M_{t−1}(I).
* Hence NC ≤ O(T^{−1/2}) + c Σ_I Ḡ_I² (Σ_t w_t/M_t(I))/W_T + O(w_{t_0}/W_T).

So:
* M_t ∝ √t gives **unconditional O(T^{−1/2})**;
* any M_t → ∞ gives convergence;
* a constant M gives only a bias floor of order Ḡ²/M.

Open audit items: the early-t constants, the exact mass-lemma margin for the
fallback branch, and replacing the running max of ‖g^−‖_1 used in the
experiments by an a priori Ḡ_I.

**Measured cost (KP13, T = 2000), with M = c·max‖g^−‖_1·t^κ.** For comparison,
unmodified PDCFR+ reaches NC 3.9e‑15.

| c, κ | share of row-steps (reach-weighted) using fallback | NC(code avg) |
|---|---:|---:|
| 1, 0 | 42% | 3.9e‑15 |
| 8, 0 | 98% | 3.1e‑5 |
| 8, ¼ | 99.9% | 4.0e‑5 |

Prediction mass in converging PDCFR+ stays comparable to the feedback scale. So
theorem-grade thresholds disable prediction almost everywhere and fall back to
DCFR+-like speed.

**Conclusion.** The mass-gated safeguard gives a provable unconditional variant
(subject to the audit items) but is not a practical replacement. A practical
selective safeguard would have to target the actual collapse costs. The data
point to own-reach jumps after predictive steps (Leduc), but they are already
negligible. This does **not** follow automatically from the monotone safeguard
of ledger §10.

---

# Phase C: provably convergent, minimally invasive prediction safeguards

Status labels: **T** theorem (proof checked), **C** proof candidate, **E** empirical
observation. Phase B is fixed at revision a94b0cb. Research harness only: no production
optimizer change. Scripts are in `research/pdcfr_audit/phaseC/`.

## C0. Exact definitions

Notation follows ledger §1:
* b_t = d_{t−1}R_{t−1}, R_t = [b_t + g_t]_+, and k_t = [−b_t − g_t]_+ is the strict
  clipping debt.
* Ẑ_t is the **proof vector** of the played prediction; the behavioural policy is
  p_t = Ẑ_t/‖Ẑ_t‖_1.
* E_t = ‖Ẑ_t − b_t‖_2, with E_1 = 0.
* The accumulator update is identical in every variant. Only the prediction changes.

Row rules, with b = d_tR_t after the update:
* **raw (PDCFR+):** Ẑ_{t+1} = [b + g_t]_+.
* **H (half, discount-consistent):** Ẑ_{t+1} = [b + ½d_t g_t]_+.
* **M (monotone):** Ẑ_{t+1} = [b + λ* g_t]_+, with λ* = min{λ ≥ 1 : ⟨g_t, [b + λg_t]_+⟩ ≥ 0}.
  If the corrected vector is 0, keep the previous behavioural policy and set the proof
  vector Ẑ_{t+1} := 0.

Seat-level variants. **Only seat 0 is safeguarded**; seat 1 runs unmodified PDCFR+.
* **J_t := Σ_I r_{t+1}(I)⟨p_{t+1}(I), g^x_t(I)⟩** = u(x_{t+1}, y_t) − u(x_t, y_t). This is
  the perfect-recall PD identity, computed exactly inside seat 0's half-round.
* **M-PDCFR+:** M at every seat-0 row, every round.
* **B-PDCFR+:**
  1. Compute the raw candidate for all seat-0 rows and its J_t.
  2. Accept it if B_{t−1} + w_tJ_t ≥ 0.
  3. Otherwise try H at all rows with the same test.
  4. Otherwise apply M at every row.

  Then B_t = Σ_{τ≤t} w_τJ_τ ≥ 0.
* **DB-PDCFR+ (debt-financed).** For each seat i, keep the coordinatewise cumulative debt

  D^i_T = Σ_{t≤T} w_t k^i_t + Σ_{t<T}(w_{t+1}d_t − w_t)R^i_t,

  so that the exact ledger is Σ_{t≤T} w_t g^i_t = w_T R^i_T − D^i_T. Let
  m^i_T = min_{z∈X_i}⟨z, D^i_T⟩, computed by bottom-up own-sequence dynamic programming.
  * Account: B^DB_T = Σ_{t≤T} w_tJ_t + m^x_T + m^y_T, required to stay ≥ 0.
  * Inside seat 0's half-round at round t, m^x_t is known (the accumulator update does
    not depend on the prediction) but m^y_t is not.
  * Test raw, then H, then M with B^DB_{t−1} + w_tJ_t + (m^x_t − m^x_{t−1}) ≥ 0. That is
    Σ_{τ≤t} w_τJ_τ + m^x_t + m^y_{t−1} ≥ 0.
* **RB-PDCFR+ (relaxed deterministic budget; not DB):** require
  Σ_{τ≤t} w_τJ_τ ≥ −c_R·U·w_t√t, testing raw, then H, then M.

## C1. Audit

1. **Projection and multiplier — T.**
   * f(λ) = ⟨g, [b+λg]_+⟩ is continuous, piecewise linear and nondecreasing
     (f′ = Σ_active g² ≥ 0).
   * For large λ only coordinates with g ≥ 0 stay active, so f ≥ 0. Hence λ* exists. It
     is *not* bounded; values of 2.4·10³ were observed.
   * If f(1) < 0, then f(μ) < 0 for every μ ≤ 1. So the KKT multipliers of P_{K_t}(b) and
     of P_{K_t}(b + g) are both λ* > 1. The corrected vector equals both projections onto
     K_t = {z ≥ 0 : ⟨z, g_t⟩ ≥ 0}, and it is unique.
   * Verified to 3e‑14 on 1581 corrected steps (`c1_user_mproof.py`).

2. **Predictive-error invariant under arbitrary switching — T.** This is the argument as
   proposed, audited.
   * Comparator q_t = d_t[Ẑ_t + g_t]_+ ∈ K_t. Coordinatewise, [Ẑ + g]_+ − Ẑ has the sign
     of g, so ⟨g, q_t⟩ ≥ d_t⟨g, Ẑ_t⟩ = 0. This needs only ⟨Ẑ_t, g_t⟩ = 0: it holds by
     centering, and trivially for the proof vector Ẑ_t = 0.
   * Projection gives ‖Ẑ^M_{t+1} − d_tR_t‖ ≤ ‖q_t − d_tR_t‖. Nonexpansiveness of [·]_+
     gives ‖q_t − d_tR_t‖ = d_t‖[Ẑ_t+g_t]_+ − [b_t+g_t]_+‖ ≤ d_tE_t.
   * Raw steps: E_{t+1} ≤ ‖g_t‖. H steps: E_{t+1} ≤ ½d_t‖g_t‖.
   * Hence sup_t E_t ≤ G under any adaptive switching, independently of λ*.
   * Adversarial check: 2000 runs with heavy-tailed, mostly negative and sparse
     feedback, with switching drawn at random every step. Worst slack 2e‑14, no violation.
   * (A second comparator, d_tẐ_t restricted to unclipped coordinates, gives the strict
     bound E_{t+1} < d_tE_t on corrected steps.)

3. **Zero-vector case — T.** Zero corrected vectors **cannot occur after activation**.
   * Every rule has the form Ẑ_{t+1} = [d_tR_t + λg_t]_+ with λ > 0.
   * If Ẑ_t(a) > 0, then R_{t−1}(a) > 0, because R = 0 would force g ≤ 0. So
     b_t(a) > 0 for t ≥ 2.
   * Then ⟨Ẑ_t, Ẑ_{t+1}⟩ ≥ d_t⟨Ẑ_t, R_t⟩ ≥ d_t⟨Ẑ_t, b_t⟩ > 0.
   * Before activation g ≡ 0, by centering against the uniform policy, so no correction
     fires.
   * The convention (keep behaviour, proof vector 0) is consistent: centering, the
     comparator and the regret step use only ⟨Ẑ, g⟩ = 0. It is vacuous in exact
     arithmetic. None occurred in the adversarial runs.
   * Note: the *code's* uniform fallback would break j ≥ 0 if it ever fired. Keeping the
     previous behaviour is the correct convention.

4. **Weighted external regret under the actual schedule — T.**
   ‖R_t‖² ≤ ‖R_{t−1}‖² + ‖g_t‖² + 2E_t‖g_t‖ ≤ ‖R_{t−1}‖² + 3G² for every variant, so
   ‖R_t‖ ≤ G√(3t). The §1 signed ledger is unchanged, because the accumulator update is
   unchanged. So R^ext_i = O(T^{γ+1/2}).

5. **EFG PD identity — T.** J_t = Σ_I r_{t+1}⟨p_{t+1}, g_t⟩ holds for any policies. M at
   every row gives j_t(I) ≥ 0 at every row, so J_t ≥ 0.

6. **One-sided safeguarding — T.**
   * §2 gives W_T·NC(X⁺, Ȳ) = R_x + R_y − Σ w_tJ_t.
   * Seat 1 is unmodified, so its regret bound is the §1 bound.
   * Seat 0's regret bound follows from items 2 and 4.
   * Safeguarding seat 1 instead also works: Σ w(J^x − J^y) = Σ w_t(f_{t+1} − f_t)
     = O(U w_T).

7. **Global budget acceptance (B) — T.**
   * B_{t−1} ≥ 0 and the M fallback has J_t ≥ 0, so the test always passes at the last
     stage. Inductively B_t ≥ 0.
   * Therefore NC(X⁺, Ȳ) ≤ (R_x + R_y)/W_T = O(T^{−1/2}), and the code's pre-update
     average differs by O(1/T).
   * Cost: one extra forward (reach) pass per seat-0 half-round to evaluate J_t, and up to
     two re-evaluations if raw and H are rejected.

8. **Debt-financed budget and timing (DB) — T.**
   * D^i increases by w_Tk^i_T + (w_Td_{T−1} − w_{T−1})R^i_{T−1} ≥ 0, using
     w_{t+1}d_t ≥ w_t, which holds for α ≥ 1, γ ≥ 1 (§1). So D^i is nonnegative and
     nondecreasing, and so is m^i.
   * Note that D includes the *discount* debt, not only clipping debt.
   * R^ext_i = max_z⟨z, w_TR_T − D_T⟩ ≤ w_T max_z⟨z, R^i_T⟩ − m^i_T. Hence

     W_T·NC(X⁺, Ȳ) ≤ w_T max_x⟨x, R^x_T⟩ + w_T max_y⟨y, R^y_T⟩ − B^DB_T.
   * Timing: the test uses m^y_{t−1} ≤ m^y_t, so it is conservative. After seat 1
     updates, B^DB_t can only increase.
   * The M fallback passes: B^DB_{t−1} ≥ 0, J_t ≥ 0 and m^x_t ≥ m^x_{t−1}.
   * So B^DB_T ≥ 0 for all T, and NC = O(T^{−1/2}).
   * Extra memory: one cumulative-debt array per seat (same shape as R), plus a bottom-up
     minimisation per seat-0 half-round, in addition to B's costs.

9. **H — C (no unconditional proof).**
   * Its invariant holds (item 2).
   * No monotonicity or alternating RVU is proved for discounted EFG H. The Nguyen et al.
     theorems are for undiscounted normal-form HPRM+ (B0).
   * In the 3a energy framework the unclipped one-step energy for H tolerates a reach ×
     mass jump of about 9× instead of 4×. This is a candidate; the clipped cases have not
     been audited.
   * Within B and DB, H is only a tentative intermediate step. The guarantees rest on M.

**Errors found in the earlier wording:**
* Ledger §10's route, "distance to b bounded by G via contraction of distance to the
  halfspace", is incomplete: the relevant set is the cone K_t, not the halfspace. The
  comparator argument (item 2) closes it.
* My Phase C opening note suggested the invariant might fail because λ* is unbounded.
  That is withdrawn: λ* is unbounded, but E is not.
* My initial "DB" (a deterministic deficit O(w_t√t)) is renamed RB.

## C2. Virtual instrumentation on unchanged PDCFR+ — E

Script: `c2_virtual.py`. Every iteration is logged, and the per-iteration logs are in
`results/c2_*.npz`. Repository parity of the unchanged trajectory is **0.0 in every run**.

The DB debt ledger Σw g = w_TR_T − D_T was checked at the end of each run. It is exact to
about 1e‑15 relative to |D|. RPS* shows a 3% error *relative to Σw g*, which is float
cancellation between two terms of about 5·10^17. Implementations should store D/w_t; the C3
engine does.

Counts below are for seat 0 (seat 1 is similar; see logs). "Violations" are rows with
j_t(I) < 0, i.e. where M would fire. B/DB/RB rejections are counted on the unchanged account.

| Game | T | iters with local violation (late half) | violating row-steps | iters with seat J < 0 | B / DB / RB rejections | min A_t/W_t | max λ*−1 | max ‖Δp‖₁ at M rows | Γ/W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MP | 4000 | 0 (0) | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 |
| RPS | 4000 | 0 (0) | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 |
| RPS* | 4000 | 0 (0) | 0 | 1361 | 0 / 0 / 0 | 6e‑17 | 0 | 0 | 4e‑20 |
| KP3 | 4000 | 2 (0) | 2 | 1838 | 0 / 0 / 0 | 2e‑16 | 0.55 | 0.064 | 8e‑20 |
| KP13 | 4000 | 11 (0) | 76 | 1855 | 0 / 0 / 0 | 4e‑17 | 37 | 0.40 | 7e‑20 |
| Leduc | 3000 | 1735 (912) | 2852 | **0** | 0 / 0 / 0 | 1e‑4 | 5.2·10³ | 0.30 | 3e‑10 |
| LD6 | 300 | 24 (1) | 248 | 53 | 0 / 0 / 0 | 6e‑10 | 58 | 0.24 | 6e‑13 |

* Seat-level J is negative on up to about 46% of iterations, yet the cumulative account never
  goes negative.
* **B, DB and RB would never reject.** The DB account (account + m^x + m^y_{t−1}) is even
  further from zero: its minimum over W is 5e‑4 to 2e‑2.
* **M would fire persistently on Leduc**, including late (912 of the last 1500 iterations),
  with very large multipliers. On the other games it fires only early.

## C3. Comparative benchmark (research harness) — E

Script: `c3_engine.py` (variants as in C0). H runs half prediction at **both** seats as an
algorithm; M, B and DB safeguard seat 0 only.
* Repository parity: CFR+, DCFR+ and PDCFR+ match `advance` on KP3 and Leduc to ≤ 1.1e‑15,
  the float order of the fade multiply.
* NashConv is that of the code's realization-weighted average (repository units). Results
  are in `results/c3_*.json` with full curves (iteration, work, NC).

**Final NashConv at T** (MP and RPS start at their uniform equilibrium, so they are trivial):

| Game | T | cfr+ | dcfr+ | pdcfr+ | H | M | B | DB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP | 2000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| RPS | 2000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| RPS* | 2000 | 1.9e‑04 | 9.5e‑05 | 3.4e‑15 | 3.9e‑15 | 4.7e‑12 | 3.4e‑15 | 3.4e‑15 |
| KP3 | 2000 | 8.7e‑05 | 1.1e‑04 | 3.3e‑15 | 6.9e‑16 | 1.8e‑11 | 3.3e‑15 | 3.3e‑15 |
| KP13 | 2000 | 7.3e‑06 | 2.7e‑05 | 2.3e‑15 | 1.5e‑15 | 1.3e‑06 | 2.3e‑15 | 2.3e‑15 |
| Leduc | 3000 | 3.5e‑05 | 2.0e‑05 | 1.4e‑04 | 6.9e‑05 | 2.1e‑04 | 1.4e‑04 | 1.4e‑04 |
| LD6 | 300 | 5.0e‑04 | 6.5e‑04 | 1.9e‑08 | 1.1e‑08 | 1.6e‑08 | 1.9e‑08 | 1.9e‑08 |

**Interventions, divergence and cost:**

| Game | M: corrected row-steps (max ‖Δp‖₁) | M max policy div. vs PDCFR+ | H max div. | B raw accepted | DB raw accepted | B/DB div. | work × (B, DB) as implemented |
|---|---:|---:|---:|---:|---:|---:|---|
| RPS* | 200 (0.00) | 4e‑08 | 0.34 | 2000/2000 | 2000/2000 | 0 | 1.17, 1.50 |
| KP3 | 574 (0.06) | 0.074 | 0.62 | 2000/2000 | 2000/2000 | 0 | 1.17, 1.50 |
| KP13 | 8272 (1.94) | 0.87 | 0.99 | 2000/2000 | 2000/2000 | 0 | 1.17, 1.50 |
| Leduc | 4811 (1.00) | 1.0 | 1.0 | 3000/3000 | 3000/3000 | 0 | 1.17, 1.50 |
| LD6 | 14132 (1.00) | 0.84 | 0.87 | 300/300 | 300/300 | 0 | 1.17, 1.50 |

**Work.** One unit is one tree pass.
* B's extra pass is the reach of x_{t+1} needed for J_t. Seat 1's next forward pass computes
  exactly this, so **with reuse B costs zero extra passes while the raw step is accepted**.
  It costs one or two re-evaluations only on rejection.
* DB adds a bottom-up minimisation over own infosets per half-round (counted as one pass here;
  it touches own infosets only).
* Matched work therefore equals matched iterations for B, and is within the DB bookkeeping
  factor for DB.

**Memory.**
* B: one candidate-policy buffer [rows × width] plus a scalar account.
* DB: additionally the cumulative-debt array [rows × width] and two scalars.
* M and H need nothing extra.

**Stress tests:**
* **Cloned actions** (`c3_clones.py`): three B2 games, multiplicities mult^½ and mult^1,
  T = 2·10^4, with the multiplicity-weighted monotone projection.
  * B and DB accepted raw on all 20000 iterations, so their results equal PDCFR+ exactly.
  * At mult^½, H is better or equal on game 45 (2.4e‑6 vs 2.9e‑5) and comparable elsewhere.
    M is worse (7.9e‑10 vs 2.9e‑12; 8.4e‑11 vs 3.4e‑13).
  * At mult^1 every method, including CFR+, is still in the clone transient (NC ≈ 0.5–1).
* **Activation-heavy:** Leduc. B3 recorded about 2000 own-reach collapse events. B and DB never
  intervened. M intervened on 4811 row-steps, with maximal policy divergence, and was worse.
* **Fallback paths:** never triggered on any benchmark game, so they were exercised separately.
  * Adversarial single-row feedback (`c3_fallback_exercise.py`, a greedy most-negative-j
    adversary) never drove the account negative. This is consistent with §3: small rows
    cannot sustain negative cumulative improvement.
  * On the §5 six-phase witness (`c3_witness_exercise.py`; undiscounted, warm start,
    replication N = 10^8, feedback re-centred against the played policy), raw PDCFR+ drives
    the account to −17.7.
  * B and DB intervene **once**, with M at the first would-be-negative step. That breaks the
    harmful cycle, and the account stays ≥ 0 thereafter (final +0.23).
  * This is a code-path test with external feedback, not a game.

## C-summary: theorem / candidate / observation

* **T — unconditional O(T^{−1/2}) average convergence** for M-PDCFR+, B-PDCFR+, DB-PDCFR+ and
  RB-PDCFR+ on finite zero-sum perfect-recall EFGs, under the actual schedule (α 2.3, γ 5).
  The proofs are C1.1–C1.8. All of them rest on the switching invariant sup E_t ≤ G.
* **C — H:** conditional only. There is no unconditional proof for the discounted EFG version.
* **E — B and DB are behaviourally identical to PDCFR+** on MP, RPS, RPS*, KP3, KP13, Leduc,
  LD6 and the cloned-action games: zero interventions and zero divergence. They add guarantees
  at the cost of one reusable reach pass (B), plus a debt array and own-infoset minimisation (DB).
* **E — M is invasive.** It is persistent on Leduc and KP13 and slows convergence (KP13: 1e‑6
  against 2e‑15).
* **E — H often beats PDCFR+** (Leduc 6.9e‑5 vs 1.4e‑4; LD6 1.1e‑8 vs 1.9e‑8; KP3, KP13), but
  is slightly worse on RPS*.
* Not done: H's 9× collapse threshold (clipped cases) is not audited, and long-horizon runs
  beyond T = 3000 (Leduc) and T = 300 (LD6) are not done.

`research/pdcfr_audit/phaseC/README` lists the commands.
