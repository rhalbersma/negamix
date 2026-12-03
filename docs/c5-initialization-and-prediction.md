# Nonzero initialization of #88 PDCFR+ and the mechanism of prediction (S10 consolidation)

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Research note on PR #95 (`research/c-series`). #88 is unchanged. There are no calibration changes, no
H1/H2 reruns, no new heads and no production changes. S9 stays independent.

**Executable:** `research/c_series/c5/c5_adapt.py`, output `c5_adapt_out.txt` (about 2 min in Python).

**Status labels** follow the ledger: **T** theorem (proof given here), **C** conditional or proof candidate,
**E** empirical (stated horizon only), **R** recommendation.

## 0. Summary

1. **Theorem A (initialization) — T.** For the exact #88 row recurrence, from any nonnegative regret state Q₀ and any
   first prediction Z₀ at clock t₀:
   * *Interval inequality.* The weighted regret over (t₀, T] is at most w_T Q_T(a) − w_{t₀+1} d_{t₀} Q₀(a). The
     initial state enters with a **favourable** sign.
   * *Potential.* The cost of the start appears only in ‖Q_T‖, as an additive c_T(t₀)·‖Q₀‖² inside the square root.
     Here c_T(t₀) = Π_{s=t₀}^{T−1} d_s².
2. **Discounting does not remove the penalty.** It is removed **only by a clock reset**, because d₀ = 0 erases Q₀ at
   the first update. With a continuing clock, c_T(t₀) → c(t₀) > 0 (0.92 at t₀ = 10; 0.996 at t₀ = 100). The penalty
   is diluted by W only: an extra O(‖Q₀‖/(T − t₀)) in NC, a lower-order term against the O(1/√T) potential term.
3. **Consequences.**
   * This proves the **PDCFR+ interval bound** (ledger U9: J → T). Hence weighted-deadline pruning preserves the
     PDCFR+ rate (U3: T/C → T, with the alternation caveat of §2.4).
   * The θ-budget theorem had a circular step. It is restated and proved noncircularly in §3.
4. **F107 is executed and passes.** **F110 is executed and finds an erratum:** "the pruned action is public" does
   *not* close the window. Incremental completion is exact only when the pruned subtree contains no decisions.
5. **Prediction (B) — E, plus one negative theorem-level observation.**
   * *Kuhn:* the #88 prediction m = g_{t−1} is nearly perfect (aggregate cos +1.00, best fixed λ* = 1.00), and the
     error-based optimistic bound explains the gain.
   * *MP, RPS and RPS\*:* consecutive regrets are **anti**-correlated (λ* < 0). The bound predicts no gain, yet every
     λ > 0 beats λ = 0 by about 10¹⁰, and only under alternation. The gain is a **stability effect**, not prediction
     accuracy.
   * *Leduc:* the support churns (0.107 vs 0.002–0.008 changes per row update), and the reach changes 15–20× more per
     iteration than on Kuhn. λ = 1 makes the current iterate about 6× worse than λ = 0.
   * *Adaptive λ:* least-squares λ has an explicit bound, but its target, prediction error, is the wrong signal. It
     drives λ → 0 exactly where λ = 0 is worst. Not adopted; a separate stage S11 is proposed (§6).

## 1. The #88 recurrence (read from `research/pdcfr_audit/phaseC/c3_engine.py`, schedule `'pdcfr+': (2.3, 5, True)`)

Per infoset row, with instantaneous counterfactual regret g_t (⟨x_t, g_t⟩ = 0 at the row's own policy x_t):

* d_t = t^α/(t^α + 1) for t ≥ 1, **d₀ = 0** (`disc(prev)` returns 0 for prev ≤ 0); α = 2.3.
* Q_t = [d_{t−1} Q_{t−1} + g_t]₊ (stored regret; the Brown retention representation gives the same trajectory,
  `c5-predictive-regret-pruning.md` Thm 1).
* Z_{t+1} = [d_t Q_t + g_t]₊, policy x_{t+1} ∝ Z_{t+1} (uniform if Z = 0).
* Weights w_t = t^γ, γ = 5; average with fade ((t−1)/t)^γ, i.e. weights ∝ w_t.
* Alternating updates: seat 0, then seat 1 against seat 0's updated policy.

So x_{t+1} = normalize([b_{t+1} + m_{t+1}]₊) with b_{t+1} = d_t Q_t (the discounted state) and m_{t+1} = g_t (the
prediction). The coefficient λ of §4 replaces m by λ g_t.

## 2. Theorem A: nonzero initial state

**Setting.** At clock t₀ ≥ 0 a row holds an arbitrary Q₀ ≥ 0 and an arbitrary first prediction Z₀ ≥ 0, so
x_{t₀+1} ∝ Z₀. The run then follows §1 for t = t₀+1, …, T with any g sequence (adversarial or game-generated).
Q₀ need not be the regret of any real history.

### 2.1 Interval inequality — T

**Lemma A1.** If w_{t+1} d_t ≥ w_t for t₀+1 ≤ t ≤ T−1, then for every action a

  Σ_{t=t₀+1}^{T} w_t g_t(a) ≤ w_T Q_T(a) − w_{t₀+1} d_{t₀} Q₀(a) ≤ w_T Q_T(a).

*Proof.*
1. Q_t ≥ d_{t−1} Q_{t−1} + g_t, so w_t g_t ≤ w_t Q_t − w_t d_{t−1} Q_{t−1}.
2. Summing over t and regrouping gives w_T Q_T − w_{t₀+1} d_{t₀} Q₀ + Σ_{t=t₀+1}^{T−1} (w_t − w_{t+1} d_t) Q_t.
3. Each term of that last sum is ≤ 0, by the hypothesis and Q_t ≥ 0. ∎

**The hypothesis holds for #88 at every t ≥ 1.** ((t+1)/t)⁵ · t^{2.3}/(t^{2.3}+1) ≥ 1:
* *Proof:* ((t+1)/t)⁵ ≥ 1 + 5/t, and (1 + 5/t)·t^α/(t^α + 1) ≥ 1 ⇔ (t + 5)t^α ≥ t^{α+1} + t ⇔ 5t^α ≥ t, true
  for t ≥ 1 and α ≥ 1;
* at t = 1 the left side is 32 · ½ = 16; numerically the minimum over t < 10⁶ is 1 + 5·10⁻⁶ (at the largest t), as
  the proof predicts.

The prediction does not appear: Lemma A1 holds for any policy rule, because only the recurrence for Q is used.
*F107(ii):* 3000 random sequences, arbitrary Q₀ and t₀; maximum normalized violation −0.22 (never violated).

### 2.2 Potential — T

**Lemma A2.** Let b = d_{t−1}Q_{t−1}, z = [b + m]₊, and let g satisfy ⟨z, g⟩ = 0. Then

  ‖Q_t‖² = ‖[b + g]₊‖² ≤ ‖b‖² + ‖g‖² + ½‖g − m‖².

*Proof.*
1. ‖[v]₊‖ ≤ ‖v‖, so ‖[b+g]₊‖² ≤ ‖b‖² + ‖g‖² + 2⟨b, g⟩.
2. Since ⟨z, g⟩ = 0, we have ⟨b, g⟩ = ⟨b − z, g⟩ = ⟨b − z, m⟩ + ⟨b − z, g − m⟩.
3. z is the projection of b + m onto the orthant, and b lies in the orthant. So ⟨b + m − z, b − z⟩ ≤ 0, i.e.
   ⟨b − z, m⟩ ≤ −‖b − z‖².
4. Hence ⟨b, g⟩ ≤ −‖b − z‖² + ‖b − z‖‖g − m‖ ≤ ‖g − m‖²/4. ∎

*Unrolled:*

  ‖Q_T‖² ≤ c_T(t₀)·‖Q₀‖² + Σ_{t=t₀+1}^{T} (Π_{s=t}^{T−1} d_s²)(‖g_t‖² + ½‖g_t − m_t‖²),

with c_T(t₀) = Π_{s=t₀}^{T−1} d_s² and m_t = g_{t−1}. The arbitrary first prediction Z₀ is the case m_{t₀+1} = Z₀ − b,
since then [b + m]₊ = Z₀. It adds the single term ½‖g_{t₀+1} − Z₀ + d_{t₀}Q₀‖².

*F107(iii):* random m, maximum violation −2e‑6 (never violated).

### 2.3 Does the penalty decay under discounting? — T

* **Clock reset** (t₀ = 0). d₀ = 0, so c_T(0) = 0 and Q₁ = [g₁]₊: Q₀ is erased at the first update. *E:* after one
  iteration the state equals the cold state bit for bit (KP13, Q₀ ~ U[0, 100]). Only Z₀ survives, through the single
  policy x₁.
* **Continuing clock** (t₀ ≥ 1). c_T(t₀) decreases in T to c(t₀) = Π_{s≥t₀} d_s² > 0, because Σ t^{−α} < ∞ for
  α = 2.3 > 1. Numerically:

  | t₀ | 1 | 2 | 10 | 100 | 1000 |
  |---|---|---|---|---|---|
  | c(t₀) | 0.110 | 0.441 | 0.921 | 0.996 | 1.000 |

  So **discounting removes at most 8% of ‖Q₀‖² once t₀ ≥ 10**. The penalty never decays by discounting: Π d² ≈
  exp(−2 t₀^{1−α}/(α−1)).
* **Dilution by the average.** NC ≤ Σ_I w_T max_a Q_T(I,a)/W_T (§2.4), with W_T = Σ_{t₀+1}^{T} w_t. The
  initialization contributes at most √c(t₀) · Σ_I ‖Q₀(I)‖ · w_T/W_T ≈ (γ+1)·√c·Σ‖Q₀‖/(T − t₀) for t₀ ≪ T. That is
  O(‖Q₀‖/T), against O(1/√T) for the regret term. The penalty is negligible only once T ≳ ‖Q₀‖²/(per-step squared
  regret).

*E (KP13, 200 iterations, NC of the post-injection average; cold 2.1e‑9):*

| Q₀ scale | t₀ = 0 (reset) | t₀ = 10 | t₀ = 100 |
|---|---|---|---|
| 1 | 1.4e‑9 | 2.2e‑2 | 1.7e‑2 |
| 10 | 4.2e‑9 | 2.6e‑1 | 2.4e‑1 |
| 100 | 3.3e‑9 | 7.3e‑1 | 5.2e‑1 |

An inconsistent Q₀ at a continuing clock costs **seven orders of magnitude** at 200 iterations. A clock reset costs
nothing.

### 2.4 Weighted averaging, alternation and the R-PDCFR+ guard

* **Averaging — T.** The bound NC(x̄, ȳ) ≤ (R_x + R_y)/W, with R = Σ_I max_a Σ w g (cf regrets summed over infosets,
  the standard sequence-form decomposition), uses only per-row weighted regrets. Lemma A1 bounds each by w_T Q_T(a).
  The decomposition holds for *simultaneous* updates.
* **Alternation — C.**
  * Under alternation, seat 1's regrets are against x_{t+1}, not x_t. The conversion to NC of (x̄, ȳ) carries the
    term Σ w_t r_t, with r_t = u(x_{t+1}, y_t) − u(x_t, y_t).
  * The R-PDCFR+ guard enforces Σ w r ≥ 0 and so restores W·NC ≤ R_x + R_y (U7).
  * **The guard does not see the initialization.** Its budget starts at 0 at t₀ and contains only realized
    post-injection terms.
  * Theorem A therefore gives a **T** rate for R-PDCFR+ from any start. For plain alternating PDCFR+ the
    alternation term remains the open #88 issue (PRM+ Alt-RVU obstruction, `pdcfr-proof-audit.md`); nothing here
    changes it.
* **Fictitious history (Brown) — T.** If the run is warm started from an average (x̄₀, ȳ₀) with fictitious weight
  W₀ = Σ_{t≤t₀} w_t, then NC is convex (a maximum of linear functions). Hence

  NC(mix) ≤ (W₀·NC(x̄₀, ȳ₀) + W·NC(x̄, ȳ))/(W₀ + W).

  The prior term decays like (t₀/T)^{γ+1}, much faster than the Q₀ penalty. **Transporting the average is cheap;
  transporting regrets is not.**

### 2.5 Implications

| Use | Effect of Theorem A | Label |
|---|---|---|
| **Brown pruning completion** | A catch-up writes a nonnegative Q at a continuing clock. Lemma A1 applies from the catch-up time with a bonus term, not a penalty. So the PDCFR+ interval bound needed by U2/U3 holds: **U9 → T**, and weighted deadlines preserve the PDCFR+ rate (R-PDCFR+: T; plain alternation: as #88). | T |
| **Warm starting** | Regret warm starts with a clock reset are **no-ops after one step** (d₀ = 0); only the first policy (Z₀) survives. With a continuing clock, an inconsistent Q₀ pays O(‖Q₀‖/T) undiminished. Prefer strategy or average transport (W2/W3 in `c5-strategy-warm-start.md`), or regrets that are the true regrets of a real history. | T, R |
| **Regret transport** | Transported regrets are a Q₀. The bound stays valid for any transport; the cost is c(t₀)‖Q₀‖². Transport is a gain only if ‖Q₀‖ is small relative to the regrets the run would accumulate anyway. | T |
| **Dynamic portfolios** | A coordinate added with Q = 0 at a continuing clock: Lemma A1 holds coordinate-wise, no penalty. Removal is harmless. | T |
| **Iterative deepening** | Rows seeded from the shallower solve are a Q₀ at the current clock: same accounting. Changed leaf values change g only; no extra term. | T |

## 3. Pruning theorems revisited

**Theorem 1 (interval telescoping; `c5-pruning-budgets.md`) — clarification.** If T itself lies inside a window,
L_T counts as a window end. *F107(i):* random RM+ sequences with windows, linear/quadratic/t⁵ weights; maximum
violation 0 once T-inside-window is counted.
* *Erratum to the harness, not to the theorem:* a first harness version simulated signed accumulation inside
  windows. It violated the inequality, correctly, because Theorem 1 requires Q(a) = 0 inside windows.

**PDCFR+ — now T.** Theorem 1's only PDCFR+-specific input was the interval bound from a nonnegative start. That is
Lemma A1. Hence:
* weighted deadlines (E_c = 0) give the unpruned certificate bound for PDCFR+ exactly (U3 → T);
* the rate follows for R-PDCFR+ (guard), and for plain alternating PDCFR+ under the same alternation condition as #88.

**Budget theorem — the old step was circular; noncircular statement — T.**
* *The old argument* wrote C_T ≤ B/W + θ C_T and solved for C_T. But the budget condition E ≤ θ C W is enforced at
  *window creation* against the *then-current* certificate. C_T itself contains the pruning excess. And a window's
  realized excess is not known when it is opened.

*Rule.*
* A window extension at time s is admitted only if E_s^commit + e ≤ θ C_s W_s.
* Here e is the worst-case excess the extension can create, charged at creation: e = Δ_I Σ_{extension} w for a row
  with |g| ≤ Δ_I, as in the weighted deadline.
* E^commit is the running total of charges. It is nondecreasing and dominates the realized certificate excess E_c.

*Claim.* Let A_T be any nondecreasing bound with C_T W_T ≤ A_T + E_c(T) for the pruned trajectory. For example,
A_T = Σ_I w_T ‖Q_T(I)‖ bounded through Lemma A2 by a nondecreasing function of T. Then

  C_T ≤ A_T / ((1 − θ) W_T).

*Proof.*
1. Let M_T = max_{s≤T} C_s W_s; it is finite for finite T.
2. Every charge admitted up to T was admitted at some s ≤ T against θ C_s W_s ≤ θ M_T. Hence
   E_c(T) ≤ E^commit(T) ≤ θ M_T.
3. For any s ≤ T: C_s W_s ≤ A_s + θ M_s ≤ A_T + θ M_T, by the monotonicity of A and M.
4. Taking the maximum over s gives M_T ≤ A_T + θ M_T, so M_T ≤ A_T/(1 − θ).
5. Finally, C_T W_T ≤ M_T. ∎

*What changed.*
* The bound is on M_T, not C_T directly. Charges are worst-case at creation.
* The certificate that defines the budget **is** affected by pruning excess. The induction absorbs exactly that
  feedback: total excess ≤ θ + θ² + … = θ/(1 − θ) times A_T.
* The F108 measurements (budget ≈ 0 on KP13) are unaffected.

## 4. Incremental completion (F110) — erratum to Theorem 2 of `c5-pruning-budgets.md`

* *Claim tested.* Store the per-history continuation values c(h) at window start. Then
  q_s(I, a) = Σ_h chance(h)·r_o(h)·c(h) exactly at every step of the window.
* *E (c5_adapt F110, 401 checks per class):*

  | Game | D without decisions | D with decisions |
  |---|---|---|
  | KP13 | 6.9e‑18 | 2.0e‑6 |
  | Leduc | 1.7e‑16 | **2.8e‑1** |

* **Erratum.** Condition (i), "a is observed, or D is information-closed for the opponent", is wrong in its first
  disjunct.
  * An opponent infoset reached after p's public action a contains histories in which p holds *other* private states.
  * For those private states a is not pruned, so the infoset has positive cf weight.
  * Its policy keeps moving, and c(h) is not constant.
  * Public actions do not close D. Only information-closure does, i.e. pruning a at every private state of p that
    the opponent cannot distinguish.
* **Corrected U5 — T.** Incremental completion is exact when D contains no opponent decision, or when every opponent
  infoset meeting D lies inside D. The leaf-action case (KP13 call/fold) is the main instance. Otherwise c(h) must
  be recomputed, and the method is a catch-up again.
* *Exact reactivation.*
  * Updating a's own regret each step from the full traversal and freezing only D: KP13 matches unpruned C-PDCFR+
    at every step for 300 iterations (no reactivation occurred).
  * Leduc first differs at iteration 70 (5 reactivations), from the frozen rows in D.
  * The KP13 figure is consistent with leaf windows; it is not evidence for the deep case.

## 5. Why prediction helps Kuhn and hurts Leduc

**Protocol.**
* #88 PDCFR+, clipped storage, alternating updates unless stated.
* Prediction Z = [d Q + λ g]₊, with λ = 1 the #88 rule and λ = 0 no prediction.
* The first policy is skewed 3:1:… through Z₀ only. The clock reset keeps the rest of the run cold (§2.3). Without
  the skew, MP and RPS start at their equilibrium and every metric is trivially 0.
* Aggregates are sums over rows and t > 2, formed before taking ratios.
* Iterations: 1000 for matrix games, KP3 and KP13; 300 for Leduc. Matched iterations are matched traversal work.

### 5.1 Measurements (E)

| Game | NC avg λ=1 / λ=0 | NC cur λ=1 / λ=0 | e = Σ‖g−m‖²/Σ‖g‖² | aggregate cos(g_t, g_{t−1}) | λ* = Σ⟨g,m⟩/Σ‖m‖² | ‖m‖/‖dQ‖ | clipped | support changes / row update | reach TV / it |
|---|---|---|---|---|---|---|---|---|---|
| MP | 5.6e‑15 / 7.5e‑3 | 1.7e‑15 / 2.6e‑1 | 4.69 | −0.28 | −0.17 | 0.00 | 0.00 | 0.002 | 0.004 |
| RPS | 8.6e‑15 / 4.2e‑3 | 0 / 1.2e‑1 | 4.92 | −0.34 | −0.20 | 0.00 | 0.00 | 0.002 | 0.004 |
| RPS* | 1.1e‑13 / 2.1e‑4 | 3e‑16 / 3.7e‑2 | 3.58 | −0.53 | −0.46 | 0.00 | 0.00 | 0.008 | 0.005 |
| KP3 | 2.6e‑13 / 1.0e‑3 | 2e‑16 / 3.5e‑2 | 0.03 | +0.99 | 0.98 | 0.32 | 0.29 | 0.002 | 0.006 |
| KP13 | 1.4e‑13 / 3.7e‑5 | 1e‑16 / 3.3e‑3 | 0.01 | +1.00 | 1.00 | 0.53 | 0.34 | 0.004 | 0.007 |
| Leduc | 5.6e‑3 / **2.2e‑3** | 1.5e‑1 / **2.4e‑2** | 0.23 (first 30: 0.94) | +0.89 | 0.88 | 0.20 | 0.33 | **0.107** | **0.118** |

*Leduc by public depth* (e / cos / λ*):
* d0: 2.84 / −0.23 / −0.20;
* d1–d2: ≈ 0.15 / +0.92 / 0.92;
* d3: 0.61 / +0.72; d6: 0.64 / +0.69;
* d7–d10: 0.17–0.36 / +0.82 to +0.91;
* d11: 1.93 / +0.56 / 0.33.

The Kuhn root (d0) is also the worst Kuhn layer: e 0.17–0.19.

*Alternating vs simultaneous* (NC avg):

| Game | λ=1 alt | λ=1 simul | λ=0 alt | λ=0 simul |
|---|---|---|---|---|
| RPS* | 1.1e‑13 | 1.8e‑3 | 2.1e‑4 | 9.1e‑3 |
| KP13 | 1.4e‑13 | 4.8e‑11 | 3.7e‑5 | 2.0e‑3 |
| Leduc | 5.6e‑3 | 1.7e‑2 | 2.2e‑3 | 4.4e‑2 |

### 5.2 Mechanism

1. **Kuhn: accurate prediction — explained by Lemma A2.**
   * Consecutive regrets are almost collinear: cos +1.00, λ* = 1.00, e = 0.01.
   * The potential term ½‖g − m‖² is about 1% of ‖g‖², and ‖m‖ is about half of ‖dQ‖. The prediction is large and
     right.
   * This is the textbook optimistic regime (Rakhlin–Sridharan; Syrgkanis et al.; Farina et al. predictive RM+):
     regret ∝ √Σ‖g − m‖².
2. **Matrix games: inaccurate prediction, still a large gain — not explained by the error bound.**
   * cos < 0 and e > 3, so the error bound for λ = 1 is *worse* than for λ = 0.
   * The prediction is tiny against the state (‖m‖/‖dQ‖ ≈ 0), yet λ = 0 cycles (current NC 0.04–0.26), while every
     λ ∈ {0.25, …, 1} converges in the last iterate to 1e‑15.
   * The gain disappears under simultaneous updates (RPS*: 1.1e‑13 → 1.8e‑3).
   * So the mechanism is **alternation plus a small optimistic correction that damps the rotation** (last-iterate
     stabilization). It is not accuracy. This matches the #88 audit's observation that the Alt-RVU proof route is
     obstructed while the 2-D behaviour converges: the effect is real but lies outside the RVU potential.
3. **Leduc: prediction destabilizes a nonstationary current iterate.**
   * In aggregate the prediction is fairly accurate (cos +0.89, e 0.23), but much less so early (e 0.94 over the
     first 30 iterations) and at the root (d0: cos −0.23, e 2.84).
   * The current iterate is 6× worse with λ = 1. Support changes are 25–50× Kuhn's, and reach TV is 15–20×.
   * The prediction g_{t−1} was computed under the previous opponent reach and the previous own support. When those
     move, m points at actions that just left or entered the support. The clipped fraction (0.33) and the support
     churn show overshoot: actions are switched on by the prediction and off again by the next regret.
   * The averaged NC inherits the current-iterate damage because the t⁵ weights put most mass on recent iterates.
   * *Short-horizon caveat:* by 800 iterations λ = 0.25 is best (3.0e‑4) and λ = 0 is second (4.4e‑4); see §5.3.
4. **Reach changes and depth.**
   * Errors concentrate at the root (where all deals mix) and at the deepest betting round (d11), where reach
     changes compound.
   * The middle layers have Kuhn-like accuracy. A uniform λ is a compromise across layers whose best λ* ranges
     from −0.2 to 0.93.

### 5.3 Fixed vs adaptive λ at matched iterations (NC avg at T/4 / T)

| Game (T) | λ 0 | 0.25 | 0.5 | 0.75 | 1 | LS adaptive (mean λ) |
|---|---|---|---|---|---|---|
| MP (1000) | 3.0e‑2 / 7.5e‑3 | **3.0e‑12 / 8.3e‑16** | 2.1e‑11 / 5.4e‑15 | 4.4e‑11 / 1.1e‑14 | 2.3e‑11 / 5.6e‑15 | 2.3e‑10 / 3.6e‑15 (0.19) |
| RPS (1000) | 1.4e‑2 / 4.2e‑3 | **2.3e‑12 / 5.6e‑16** | 1.6e‑11 / 3.9e‑15 | 1.3e‑11 / 3.1e‑15 | 3.5e‑11 / 8.5e‑15 | 8.1e‑11 / 1.3e‑15 (0.17) |
| RPS* (1000) | 1.8e‑3 / 2.1e‑4 | **7.6e‑12 / 1.9e‑15** | 1.0e‑10 / 2.6e‑14 | 1.6e‑10 / 4.0e‑14 | 4.5e‑10 / 1.1e‑13 | 4.4e‑7 / 8.8e‑11 (0.05) |
| KP3 (1000) | 3.4e‑3 / 1.0e‑3 | 9.4e‑11 / 2.3e‑14 | **6.3e‑11 / 1.5e‑14** | 8.2e‑10 / 2.0e‑13 | 1.1e‑9 / 2.6e‑13 | 3.3e‑9 / 8.8e‑13 (0.58) |
| KP13 (1000) | 9.8e‑5 / 3.7e‑5 | **1.3e‑10 / 3.2e‑14** | 2.8e‑10 / 6.9e‑14 | 5.7e‑10 / 1.4e‑13 | 5.8e‑10 / 1.4e‑13 | 1.3e‑10 / 3.3e‑14 (0.61) |
| Leduc (800) | 4.3e‑3 / 4.4e‑4 | 5.8e‑3 / **3.0e‑4** | 6.9e‑3 / 7.5e‑4 | 9.9e‑3 / 9.9e‑4 | 1.2e‑2 / 1.5e‑3 | **3.4e‑3** / 4.9e‑4 (0.54) |

*Readings (E, ≤ 1000 iterations; R: adopt nothing):*
* λ = 1 (#88) is never the best fixed coefficient in this set. λ = 0.25–0.5 is best everywhere; on Leduc the order
  changes between 200 and 800 iterations.
* LS adaptive is best on Leduc at 200, and on KP13 it ties the best fixed λ. On RPS* it is 4–5 orders worse than
  any fixed λ > 0: it pushes λ toward 0 (mean 0.05) because λ* < 0 there.
* An unpruned run of an earlier harness version (no skewed start) gave the same Leduc ordering at 400 iterations:
  LS 1.8e‑3, λ 0 2.0e‑3, λ 1 4.5e‑3.

### 5.4 Adaptive λ: bound and limitation

*Rule.* Per row, λ_{t+1} = clip(Σ_{s≤t}⟨g_s, g_{s−1}⟩ / Σ_{s≤t}‖g_{s−1}‖², 0, 1). This is follow-the-leader on
ℓ_s(λ) = ‖g_s − λ g_{s−1}‖² over [0, 1]: for a one-dimensional convex quadratic, the clipped unconstrained minimizer
is the constrained minimizer. It is past-measurable.

* **Bound, undiscounted PRM+ (simultaneous, γ = 0, d ≡ 1) — T.** By Lemma A2 with d ≡ 1, any past-measurable
  prediction gives

  max_a Σ_t g_t(a) ≤ ‖Q_T‖ ≤ √(‖Q₀‖² + Σ‖g_t‖² + ½ Σ‖g_t − λ_t g_{t−1}‖²).

  This includes Q₀ (Theorem A with d ≡ 1).
* **Comparator — C.**
  * Σ ℓ_t(λ_t) ≤ min_{λ∈[0,1]} Σ ℓ_t(λ) + O(G² log T) holds for the Vovk–Azoury–Warmuth (ridge) forecaster on
    bounded one-dimensional squared loss.
  * Plain FTL as implemented needs ‖g_{t−1}‖ bounded away from 0 for the same order; the ridge version removes that.
  * The adaptive row is then within an additive O(G² log T) inside the square root of the best fixed λ in hindsight.
* **Discounted, weighted, alternating #88 — C.**
  * Lemma A1 and A2 hold verbatim with λ_t g_{t−1} as m_t. So the potential bound holds with the adaptive term,
    and the comparator argument carries over with discount products ≤ 1.
  * The weighted NC conversion under alternation carries the #88 alternation condition, or the R-PDCFR+ guard (T
    with the guard).
* **The limitation — a counterexample to "adapt from prediction error".**
  * On MP, RPS and RPS* the error-optimal fixed λ is λ* < 0, clipped to 0.
  * An adaptive rule that is optimal for the bound converges to λ = 0, which is the **worst** coefficient by
    10⁹–10¹³ (§5.3).
  * The error bound is valid but loose by many orders here. The quantity that matters is the alternation
    stabilization of §5.2(2), which ‖g − λm‖² does not measure.
  * LS succeeds on Leduc and KP13 and fails on RPS* for the same reason: it tracks λ*, and λ* is the right target
    only in the accurate-prediction regime.

## 6. Proposed separate stage: S11 adaptive prediction

> **Deferred at closure (`f40bd78`).** The full specification is `docs/s11-adaptive-prediction.md`: results,
> proof obligations O1–O7, protocol and entry criteria. No S11 experiments until its entry criteria are met.

Adaptive prediction needs machinery beyond this note: a criterion that sees the stabilization effect. Proposal (R),
kept separate from S9 and S10:

* **S11a — stability-aware criterion.**
  * Choose λ per row (or per depth band) to minimize a local potential that includes the alternation term r_t,
    e.g. ‖g − λm‖² − κ·(w r_t contribution), with a lower bound λ ≥ λ_min > 0.
  * Theory target: an RVU-type bound for alternating PRM+ with the guard, where λ_min > 0 is necessary (matrix-game
    counterexample above).
* **S11b — depth- or reach-banded λ.** One coefficient per public-depth band, fitted by LS. §5.1 shows λ* varying
  from −0.2 to 0.93 across Leduc layers.
* **S11c — matched-work evaluation at ≥ 10⁴ iterations** on Leduc and the native-trunk fixtures. Decision only from
  long horizons; nothing in this note justifies an optimizer change.
* **Preconditions.** Use the λ-family harness of `c5_adapt.L`. Keep #88 unchanged. Do not touch H1/H2.

## 7. Fixtures (F113–F122)

| # | Fixture | Status |
|---|---|---|
| F107 | Theorem 1 (RM+ windows), Lemma A1 (#88 from nonnegative start), Lemma A2 (potential, arbitrary m) on random sequences | **E, passes** |
| F110 | incremental completion: exact for D without decisions (≤ 1e‑16); erratum for D with decisions (Leduc 0.28) | **E, erratum** |
| F113 | Lemma A1 hypothesis w_{t+1}d_t ≥ w_t for #88 (α 2.3, γ 5), t ≤ 10⁶ | E (analytic + numeric) |
| F114 | clock reset erases Q₀ after one update (bit-identical to cold) | E |
| F115 | c(t₀) table; continuing-clock Q₀ penalty on KP13 (7 orders at 200 iterations) | E |
| F116 | noncircular θ-budget: M_T ≤ A_T/(1−θ) with charges at creation | T (spec for S10d′.4) |
| F117 | NC convexity: transported average with fictitious weight W₀ | T |
| F118 | mechanism table §5.1 (six games) | E |
| F119 | alternating vs simultaneous, λ ∈ {0, 1} | E |
| F120 | fixed λ ∈ {0, .25, .5, .75, 1} vs LS adaptive at matched iterations | E |
| F121 | counterexample: error-optimal λ* < 0 on MP/RPS/RPS*, while λ = 0 is the worst coefficient | E |
| F122 | Leduc depth decomposition of e, cos, λ* | E |

## 8. Status

| Item | Before | Now |
|---|---|---|
| PDCFR+ interval bound from a nonnegative start (U9) | J | **T** (Lemma A1) |
| Weighted deadlines preserve the PDCFR+ rate (U3) | T / C | **T** for R-PDCFR+; #88 alternation condition otherwise |
| θ-budget C ≤ (B/W)/(1−θ) (U4) | T (circular step) | **T** (§3, via M_T) |
| Incremental completion (U5) | T | **T with corrected condition**; erratum for public actions |
| Initialization penalty | — | T: c(t₀)‖Q₀‖² in the potential; erased by a clock reset; not by discounting |
| Prediction mechanism | — | E (Kuhn: accuracy; matrix games: alternation stabilization; Leduc: churn) |
| Adaptive λ | — | T (undiscounted bound), C (comparator; #88), counterexample to error-only adaptation; S11 proposed |
