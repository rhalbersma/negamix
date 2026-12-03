# S11 — Adaptive prediction (deferred research stage)

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Status: DEFERRED. No S11 experiments are to be run until the entry criteria in §6 are met.**

S11 was defined at the closure of C5 / S10 (`f40bd78`, PR #95). It does not change #88, calibration or S9, and adopts
no optimizer. Evidence and proofs: `docs/c5-initialization-and-prediction.md` §5 (harness
`research/c_series/c5/c5_adapt.py`, class `L`).

## 1. The question

The #88 PDCFR+ policy is x_{t+1} ∝ [d_t Q_t + λ g_t]₊ with λ = 1. Should λ be different, or adaptive? The S10
evidence shows the answer depends on **two different effects that the standard theory conflates**.

* **(a) Prediction accuracy.**
  * The optimistic bound is regret ≲ √(‖Q₀‖² + Σ‖g_t − λ g_{t−1}‖²) (Lemma A2).
  * Prediction helps when consecutive regrets are aligned. The best fixed coefficient for the bound is
    λ* = Σ⟨g_t, g_{t−1}⟩/Σ‖g_{t−1}‖².
  * Regime: **Kuhn** (cos +1.00, λ* = 1.00, relative error 0.01).
* **(b) Dynamical stabilization.**
  * Under **alternating** updates, a small positive λ damps the rotation of the regret dynamics. The current iterate
    then converges instead of cycling.
  * This is invisible to the prediction error. On **MP, RPS and RPS\***, consecutive regrets are anti-correlated
    (λ* = −0.17 to −0.46), so the bound favours λ = 0.
  * Yet every λ ∈ [0.25, 1] beats λ = 0 by about 10¹⁰. The effect disappears under simultaneous updates.
* **(c) Leduc combines both with nonstationarity.**
  * Prediction is accurate in the middle layers (λ* ≈ 0.9) and inaccurate at the root and the deepest round
    (λ* −0.2 and 0.33).
  * Support and reach churn 15–50× more than on Kuhn, and λ = 1 makes the current iterate 6× worse.

**Consequence.** An adaptive rule that targets (a) alone is provably consistent with its own bound and empirically
catastrophic on (b): it drives λ → 0 where λ = 0 is the worst choice. S11 must separate (a) from (b).

## 2. Preserved results (E, ≤ 1000 iterations; matched iterations = matched traversal work)

Average NC at T/4 / T. The first policy is skewed through Z₀ only.

| Game (T) | λ 0 | 0.25 | 0.5 | 0.75 | 1 (#88) | LS adaptive (mean λ) |
|---|---|---|---|---|---|---|
| MP (1000) | 3.0e‑2 / 7.5e‑3 | 3.0e‑12 / 8.3e‑16 | 2.1e‑11 / 5.4e‑15 | 4.4e‑11 / 1.1e‑14 | 2.3e‑11 / 5.6e‑15 | 2.3e‑10 / 3.6e‑15 (0.19) |
| RPS (1000) | 1.4e‑2 / 4.2e‑3 | 2.3e‑12 / 5.6e‑16 | 1.6e‑11 / 3.9e‑15 | 1.3e‑11 / 3.1e‑15 | 3.5e‑11 / 8.5e‑15 | 8.1e‑11 / 1.3e‑15 (0.17) |
| RPS* (1000) | 1.8e‑3 / 2.1e‑4 | 7.6e‑12 / 1.9e‑15 | 1.0e‑10 / 2.6e‑14 | 1.6e‑10 / 4.0e‑14 | 4.5e‑10 / 1.1e‑13 | 4.4e‑7 / 8.8e‑11 (0.05) |
| KP3 (1000) | 3.4e‑3 / 1.0e‑3 | 9.4e‑11 / 2.3e‑14 | 6.3e‑11 / 1.5e‑14 | 8.2e‑10 / 2.0e‑13 | 1.1e‑9 / 2.6e‑13 | 3.3e‑9 / 8.8e‑13 (0.58) |
| KP13 (1000) | 9.8e‑5 / 3.7e‑5 | 1.3e‑10 / 3.2e‑14 | 2.8e‑10 / 6.9e‑14 | 5.7e‑10 / 1.4e‑13 | 5.8e‑10 / 1.4e‑13 | 1.3e‑10 / 3.3e‑14 (0.61) |
| Leduc (800) | 4.3e‑3 / 4.4e‑4 | 5.8e‑3 / 3.0e‑4 | 6.9e‑3 / 7.5e‑4 | 9.9e‑3 / 9.9e‑4 | 1.2e‑2 / 1.5e‑3 | 3.4e‑3 / 4.9e‑4 (0.54) |

**Mechanism metrics (λ = 1)** — e = Σ‖g−m‖²/Σ‖g‖², cos aggregate, support changes per row update, reach TV per
iteration:

| Game | e | cos | λ* | support changes | reach TV |
|---|---|---|---|---|---|
| MP | 4.69 | −0.28 | −0.17 | 0.002 | 0.004 |
| RPS* | 3.58 | −0.53 | −0.46 | 0.008 | 0.005 |
| KP13 | 0.01 | +1.00 | 1.00 | 0.004 | 0.007 |
| Leduc | 0.23 | +0.89 | 0.88 | 0.107 | 0.118 |

**Alternation** (NC avg):

| Game | λ=1 alternating / simultaneous | λ=0 alternating / simultaneous |
|---|---|---|
| RPS* | 1.1e‑13 / 1.8e‑3 | 2.1e‑4 / 9.1e‑3 |
| KP13 | 1.4e‑13 / 4.8e‑11 | 3.7e‑5 / 2.0e‑3 |
| Leduc | 5.6e‑3 / 1.7e‑2 | 2.2e‑3 / 4.4e‑2 |

**Readings carried forward (not decisions):**
* λ = 1 was never the best fixed coefficient tested; 0.25–0.5 was best everywhere.
* On Leduc the ranking changed between 200 and 800 iterations.
* LS adaptive won on Leduc at 200 iterations, tied on KP13, and lost by 4–5 orders on RPS*.

## 3. Proof obligations

| # | Obligation | Status at deferral |
|---|---|---|
| O1 | Optimistic potential with arbitrary past-measurable λ_t and initial state (undiscounted PRM+): max_a Σ g ≤ √(‖Q₀‖² + Σ‖g‖² + ½Σ‖g − λ_t g_{t−1}‖²) | **T** (Lemma A2, d ≡ 1) |
| O2 | Same for the discounted #88 recurrence (Lemmas A1 + A2 with discount products ≤ 1) | **T** for the potential; the NC conversion is T with the R-PDCFR+ guard, and C under plain alternation (#88 open issue) |
| O3 | Comparator: clipped LS/VAW λ_t within O(G² log T) of the best fixed λ ∈ [0, 1] in Σ‖g − λm‖² | **C**. VAW (ridge) is standard for unconstrained 1-D squared loss; still to verify for the clipped forecaster. Plain FTL needs ‖g_{t−1}‖ bounded below. |
| O4 | **Stabilization:** for alternating PRM+ on 2×2 / 3×3 zero-sum bilinear games, every λ ∈ (0, 1] gives last-iterate convergence, while λ = 0 cycles. Target: the linearized alternating map has spectral radius < 1 near equilibrium iff λ > 0 | **open** (E: MP, RPS, RPS*). Must avoid the Alt-RVU route, which is obstructed for PRM+ (#88 audit). |
| O5 | Per-band λ (public depth or reach bands) composes: per-row bounds sum over infosets | T (immediate from O1/O2 per row) |
| O6 | A stability-aware criterion with a floor λ ≥ λ_min > 0 retains O1–O3 against the best fixed λ ∈ [λ_min, 1] | C (O3 restricted to [λ_min, 1]) |
| O7 | Necessity of λ_min > 0 for any error-driven rule | counterexample F121 (E); a theorem form would follow from O4 |

## 4. Candidate mechanisms (for S11, not for adoption)

* **M1 — error-driven LS λ with a floor:** λ_t = clip(λ*_t, λ_min, 1). Covers (a), and protects (b) via the floor.
* **M2 — stability-aware criterion:** choose λ to minimize ‖g − λm‖² + κ·(alternation term w_t r_t), with
  r_t = u(x_{t+1}, y_t) − u(x_t, y_t) as in the R-PDCFR+ guard. This measures (b) directly.
* **M3 — depth- or reach-banded λ:** one coefficient per public-depth band, fitted by M1 or M2.
* **M4 — fixed λ ∈ {0.25, 0.5}:** the simplest baseline, required as a comparator.

## 5. Experimental protocol (preregistered; not to be executed before §6)

* **Games.** MP, RPS, RPS*, KP3, KP13, Leduc (mechanism set); then LP3 and LP13, plus the native-trunk fixtures
  (decision set).
* **Optimizers.** #88 PDCFR+ (λ = 1), fixed λ ∈ {0, 0.25, 0.5, 0.75}, M1–M3. Both plain alternating and R-PDCFR+.
* **Horizon.** At least 10⁴ iterations on the decision set. Report at T/16, T/4 and T. Short horizons are reported
  but cannot decide.
* **Work.** Matched traversal work, plus the measured arithmetic overhead of the adaptive rule. Matched wall time is
  a secondary check.
* **Starts.**
  * Cold.
  * Z₀-skewed (the clock reset keeps the rest cold).
  * At least 5 random skews per game.
  * Report the median and the worst case.
* **Metrics.**
  * NC of average and current iterate.
  * e, cos and λ* per depth band.
  * Support changes and reach TV.
  * Alternation term Σ w r and guard fallbacks.
  * Mean and variance of λ per band.
* **Decision rule.** A mechanism is a candidate for #88 only if all of the following hold:
  * (i) it is no worse than λ = 1 by more than 10% at every reported checkpoint on every decision game;
  * (ii) it is better at T on LP3 and LP13;
  * (iii) its proof obligations O1–O3 (and O6 if floored) are T.
  * Adoption would still be a separate PR against #88.
* **Negative results.** All runs are preserved, including failures of M1–M3.

## 6. Entry criteria

S11 starts only when all of the following hold:
1. A–E on LP3 and LP13 are complete.
2. Those runs show the optimizer's prediction step to be a material cost or instability. For example, current-iterate
   NC at λ = 1 materially worse than at λ = 0.25 at matched work, measured in the A–E logs at no extra cost.
3. The project owner explicitly opens the stage.

Until then, the only permitted S11 activity is reading the existing logs for criterion 2.
