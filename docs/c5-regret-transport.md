<!-- SPDX-License-Identifier: BSL-1.0 -->
# Regret transport under changing search problems (S10, part 2)

On #95. Coordination: #109 (optimizer-state transport), #115 (typed certificates), #112 (work accounting).

**Executable:** `research/c_series/c5/c5_warm.py`, parts T, D and F. Output: `c5_warm_out.txt`.

## 1. One mechanism: a fictitious history, re-evaluated in the new problem

Every reuse of optimizer state amounts to a claim: "the transported state is the state of some history H in the
**new** problem". The error of that claim is the only thing that enters a bound.

**Theorem T1 (transport ledger, uniform averaging) — T [O; generalizes Brown & Sandholm 2014/2016].**

*Setting.* Vanilla CFR (signed regrets) or RM+ (clipped regrets Q) with uniform averaging, in a finite perfect-recall
two-player zero-sum game Γ′. Hand over a state:
* internal regrets R₀ (or Q₀);
* average accumulators X₀ with weight W₀.

*Assumption.* Let H be any sequence of profiles with total weight W₀ and average X₀/W₀, played in Γ′. Let R₀^H be its
true counterfactual regrets in Γ′, and define the **transport error** e₀ = R₀^H − R₀ (componentwise).

*Conclusion.* After T further iterations,

  W_tot · NC(x̄, ȳ) ≤ Σ_{i,I} [ max_a (R_T(I,a) + e₀(I,a)) ]₊
                  ≤ Σ_{i,I} [ ‖R_T⁺(I)‖₂ + max_a e₀(I,a)⁺ ],

with W_tot = W₀ + T and ‖R_T⁺(I)‖₂² ≤ ‖R₀⁺(I)‖₂² + T·π_I² L² |A_I|.

*Proof.*
1. The true regret of the combined history is R₀^H + Σ_t r_t.
2. For CFR, Σ_t r_t = R_T − R₀. For RM+, Σ_t r_t ≤ Q_T − Q₀, because clipping only increases.
3. So the true regret ≤ R_T + e₀.
4. The CFR decomposition gives full regret ≤ Σ_I max_a(·)₊ for the combined average, and the folk theorem turns full
   regret into NC.
5. The potential bound holds for RM and RM+ from any initial vector. ∎

**Reading the ledger** (all terms are divided by the same total weight W₀ + T; the signs are as stated).

| Term | Meaning | Sign |
|---|---|---|
| ‖R₀⁺‖ | inherited optimization error | ≥ 0 |
| e₀⁺ | **transport error** | only *under*-estimated regret hurts validity; over-estimation only slows |
| T π² L² \|A\| | new optimization error | ≥ 0 |

**The full search error** composes with the C5 ledger (`c5-procedural-frontier.md` §1c):

  U(x̄) − V* ≤ [U − E] + [E − R] + NC_aug(x̄, ȳ) − [V_P* − V_R*] + [V_P* − V*],

with NC_aug ≤ (T1 bound) / W_tot. That is:

  certification looseness + missing-plan error + (inherited + transport + new optimization)/W_tot
  − rival optimism + portfolio (frontier) error.

* The expression proposed in the request holds **with these weights and signs**.
* The optimization terms are divided by the total weight.
* The rival-optimism term enters with a minus sign.
* Frontier error is the portfolio term when the frontier is plan-based. With single-valued leaves it is the
  missing-plan term.

**Weighted and discounted schedules — C.** For linear averaging (CFR+), DCFR and PDCFR+, the same argument needs:
* a fictitious history placed at specific time indices;
* regret weights consistent with the schedule.

Then e₀ is measured in the *weighted* regret, and the result is the carried-state term ξ of the unified theorem
(`c5-unified-optimizer.md` Thm 1.1). Without an exact embedding, e₀ is unknown and the bound is unavailable.

**Weighting the transferred history — T, E.** Scaling (R₀, X₀, W₀) jointly by w ∈ (0, 1] keeps e₀ scaled by w, so
validity is kept.
* *E (part T):* exact transport at w = 1 is valid but **slower than restart**. At w = 0.01 it is **faster** than
  restart, with a valid certificate:
  * payoff change: 0.0037 against 0.021;
  * range change: 0.016 against 0.023.
* The theoretical weight (Brown's potential condition) gave w = 1 here. It is a validity bound, not a speed choice.
* *R:* choose w by a certified projection, as for warm starts. When uncertain, run several w in parallel and accept by
  certificate.

## 2. The seven cases

| Case | Invariant | Exact transport | Bounded transport | Restart or reconstruction | Error term |
|---|---|---|---|---|---|
| **A** changed terminal payoffs | strategy space, information structure, the history's strategies | replay the history under the new payoffs. O(1) per transfer if payoffs are affine in a parameter (store regret coefficients; Brown & Sandholm 2014) | keep R₀: e₀ ≤ W₀·2Δu·π_I | — | e₀ = Σ_t (r_t′ − r_t) |
| **B** changed public beliefs / entry ranges | as in A; counterfactual values are **linear** in entry weights | per-entry-history statistics G(h) = Σ_t g_t(h): R′ = Σ_h w′(h) G(h). Exact for linear schedules | — | CFR+/PDCFR+: clipping is path-dependent, so G is not sufficient | naive reuse: e₀ = Σ_h (w′ − w)·G |
| **C** changed frontier values | as in A, at leaves | replay, or affine coefficients | ≤ W₀·Δv·mass | — | as A, restricted to leaves |
| **D** added opponent plan | old actions' regrets; the history | new action's regret = W₀·ψ(new; faced average) − S_I, with S_I = Σ_t v_t(I) stored. Uniform weights only | linear/discounted weights need the matching weighted average | CFR+: not exact (§3b of the procedural note) | zero init: e₀ = true historical regret of the new action |
| **E** added searcher plan | same | same formula from the searcher's side | same | same | same |
| **F** physical expansion (a leaf becomes a subtree) | prefix information structure; the history's prefix strategies | if leaf values were the values of a **fixed continuation profile** c: initialize the subtree as "c played W₀ times against the faced average prefix", i.e. R = W₀·r(c), S = W₀·v(c), average = c | leaf values not equal to any profile's values: e₀ ≤ W₀·max \|v_leaf − v_c\| at ancestors | new infosets with a different information partition: restart there | naive (zero subtree state): e₀ = the subtree's historical regrets |
| **G** nested resolving with changed root incentives | the gadget subtree | the gadget's terminate payoffs are terminal payoffs: Case A | ≤ W₀·Δ(alternative payoff) | — | as A |

**Changes of strategy space or information structure differ in kind from payoff changes.**
* Payoff changes (A, B, C, G) re-evaluate a history whose strategies remain legal.
* New actions or infosets (D, E, F) need a **completion** of the history: what the new parts "would have played".
* The BR completion (D) and the fixed-continuation completion (F) are the two exact completions found.
* A split infoset (I → I₁, I₂) is exactly transportable only from per-history statistics; copying R(I) to both is a
  transport error.

## 3. Experiments (E, `c5_warm` T, D, F)

Vanilla CFR. The "certificate" is Σ_I max_a R⁺/W computed from the **internal** regrets; a valid certificate must
bound the true NC.

| Case | Transport | NC at transfer | Certificate | After 50 iterations: NC / certificate |
|---|---|---|---|---|
| A payoff change (KP13, θ 0 → 0.6) | naive | 0.059 | **0.0076 (INVALID)** | 0.050 / 0.0066 (INVALID) |
| | exact (replay) | 0.059 | 0.067 | 0.049 / 0.053 |
| | exact, w = 0.01 | 0.059 | 0.067 | **0.0037** / 0.0083 |
| | restart | — | — | 0.021 |
| B range change (KP13, P0 card distribution) | naive | 0.185 | **0.0085 (INVALID)** | 0.170 / 0.0083 (INVALID) |
| | exact | 0.185 | 0.189 | 0.147 / 0.150 |
| | exact, w = 0.01 | 0.185 | 0.189 | **0.016** / 0.046 |
| | restart | — | — | 0.023 |
| D added action (RPS*, S added) | zero init | 0.172 | **0.025 (INVALID)** | 0.146 / 0.019 (INVALID) |
| | reconstructed (W₀ψ − S_I) | 0.172 | 0.190 | 0.133 / 0.148 |
| | restart | — | — | 0.012 |
| F expansion (KP13, fixed-continuation leaves) | naive (zero subtree) | 0.184 | **0.0005 (INVALID)** | 0.153 / 0.0048 (INVALID) |
| | consistent (c played W₀ times) | 0.184 | 0.309 | 0.152 / 0.248 |
| | restart | — | — | 0.021 |

**Conclusions.**
1. **Naive transport invalidates the certificate in every case**: the internal regret bound reports a small number
   while the true NC is 7–370× larger.
2. Exact transport keeps validity.
3. At full weight, exact transport is slower than restart. Down-weighting fixes that.
4. The D and F rows at full weight are slower than restart for the same reason. The w ladder applies there too; it was
   not run for D and F.

## 4. The ledger as an accumulator

Each transport event k contributes e_k⁺, measured in the regrets current at that event. Carry
E_trans = Σ_k max_a e_k⁺(I,a) per infoset alongside the regrets. The certificate is then

  Σ_I ([max_a R_T]₊ + E_trans(I)) / W_tot.

**Validity — T.** By Theorem T1 applied sequentially.

**What can be computed.**
* *Computable without the history:* the A/C bounds (2Δu·π_I·W₀), and zero for exact replays and exact completions.
* *Not computable:* e₀ of naive transport, which requires the history's true regrets. Use the bound or restart.

## 5. Status

| Result | Label |
|---|---|
| Theorem T1 (transport ledger, uniform averaging) | T |
| Weighted/discounted extension via an exact embedding | C (carried-state term) |
| Seven-case table; payoff vs structure changes | T |
| Exact completions: BR (added actions) and fixed-continuation (expansion) | T, E |
| Naive transport invalidates certificates (A, B, D, F) | E |
| Down-weighted exact transport beats restart (A, B) | E |
| Composition with the C5 strategic ledger (weights and signs) | T |
