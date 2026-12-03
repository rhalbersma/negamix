<!-- SPDX-License-Identifier: BSL-1.0 -->
# Strategy-based warm starting for regret minimizers (S10, part 1)

On #95, continuing from `c9ae489`. S9a and S9b are being implemented independently by Claude Code; nothing here
touches them.

Companion notes: `docs/c5-regret-transport.md` (the general transport ledger), `docs/c5-strategic-pruning.md`.

**Executable:** `research/c_series/c5/c5_warm.py`, output `c5_warm_out.txt` (about 10 s).
* Exact tabular optimizers on the c5_efg engine: vanilla CFR, RM+, CFR+, DCFR(1.5,0,2), PDCFR+ (#88 recurrence).
* All with alternating updates and injectable state.
* Python timings are reference-only; work is counted in terminal histories.

**Labels.** [P] published, [O] ours; T theorem, C conditional, J conjecture, E executed, R recommendation.

## 1. Literature (only what bears on warm starting)

**Brown & Sandholm 2016, Strategy-Based Warm Starting [P]** (read via Brown's thesis, §3.2).
* **Why regrets as well as the strategy.** Setting only the starting strategy overshoots: the regrets need to be
  initialized as well.
* **Substitute values.** The substitute counterfactual value v′(I,a) is built from per-infoset substitute utilities
  u′. The substitute regret is R′(I,a) = T(v′(I,a) − v′(I)).
* **Conditions on the substitute values.**
  1. v′₁ + v′₂ ≤ 0.
  2. Eq. 3.6: Σ_a [v′(I,a) − v′(I)]₊² ≤ π_{−i}(I) L(I)² |A(I)| / T.
* **Theorem 6.** Under these conditions, T′ further CFR iterations give a bound that behaves like T + T′
  iterations.
* **Corollary 1 (lossless).** If σ is the average of T genuine iterations and Eq. 3.6 holds with equality, the warm
  start reproduces T iterations' guarantee.
* **Choosing u′.** Bottom-up. Brown uses a parameter λ and a binary search that keeps v′₁ + v′₂ just below 0.
* **Choosing T.**
  * The theoretical maximum performs poorly.
  * Brown instead fits a projection of the first ≈ 10 CFR iterations and inverts it at the strategy's
    exploitability.
  * Performance "degrades dramatically" at λ = 0.5.
* **Scope.** Stated for regret matching and CFR. CFR+ is neither covered nor tested.

**Brown & Sandholm 2014, Regret Transfer [P]** (text mirror; some formulas garbled).
* Transfers regrets between games of identical structure.
* Replays the old strategy sequence under the new payoffs.
* Discounts the old iterations by a weight w chosen from a potential bound.
* Cheap when payoffs are linear in a parameter: store the coefficients.
* Corollary 2 extends this to CFR per infoset, with w = min over infosets.

**Brown & Sandholm 2019, DCFR [P].**
* Positive regrets are multiplied by t^α/(t^α+1), negative regrets by t^β/(t^β+1), and average contributions by
  (t/(t+1))^γ.
* Recommended parameters: (3/2, 0, 2).
* CFR+ = DCFR(∞, −∞, 2).
* Warm starting is not discussed.

**Compatibility.** Nothing published covers warm starting for CFR+, DCFR, PDCFR+ or R-PDCFR+. Every claim below about
them is [O].

## 2. What a strategy determines, and what it does not — T

Optimizer state, for a regret-matching family, is:
* (i) the current policy;
* (ii) cumulative regrets R (clipped Q for RM+ / CFR+ / PDCFR+);
* (iii) the predictive vector Z (PDCFR+);
* (iv) the average-strategy accumulators and their total weight W;
* (v) the iteration clock t;
* (vi) discount state, a function of t.

| Component | Recoverable from a strategy σ? |
|---|---|
| current policy | **yes**, if σ is meant as the current policy; but see the next row |
| cumulative regret | **no.** RM's policy is R₊/ΣR₊, so every positive rescaling, and any negative entries on zero-probability actions, give the same policy. *E (H):* RPS* with regrets R and 100R has the same policy (2/3, 1/3, 0) and different futures: after 10 CFR iterations, current NC 0.257 against 0.491 |
| predictive vector | **no.** It is the last instantaneous regret, a history quantity |
| average accumulators | only by **declaring** σ the average of a fictitious history of weight W |
| clock and discounting | a free choice: the fictitious history's length |

**Brown's construction** chooses one consistent fictitious history: σ played on every one of T iterations. Then
R = T·r(σ), the average is σ, W = T, and the cumulative infoset values are S = T·v(σ). One traversal per player
gives r(σ) and v(σ).

**Proportionality corollary — T [O].** Under Brown's construction R ∝ r(σ). For PDCFR+, the predicted vector
Z = [d·R + r]₊ = [(dT + 1) r]₊ points in the same direction as Q = [T r]₊. So **adding the prediction (W4) changes
nothing**.

*E:* W4 and W2 are identical to 4 digits in every row of W.

## 3. Experiments (E, `c5_warm` W, W-weight, H)

**Variants.**
* W0: uniform policy, zero regrets.
* W1: the blueprint as the first iterate, zero regrets.
* W2: Brown warm start at the theoretical maximum T_w of Eq. 3.6 (true values as substitutes, so v′₁ + v′₂ = 0).
* W3: the genuine stored state of the run that produced the blueprint.
* W4: W2 plus prediction (PDCFR+).
* W5: a genuine state from a *different* game (payoffs perturbed by 0.5).

Blueprints are CFR averages after 3 / 30 / 300 iterations, so W3 exists for each. Exploitability is measured after 20
more iterations (average / current); warm-start construction is charged as one traversal.

**KP13** (cold W0: CFR 0.052, PDCFR+ 0.0024).

| Blueprint NC | W1 CFR | W2 CFR | W3 CFR | W5 CFR | W1 PDCFR+ | W2 PDCFR+ |
|---|---|---|---|---|---|---|
| weak, 0.290 | 0.035 | **0.274** | 0.045 | 0.047 | 0.0024 | **0.250** |
| moderate, 0.035 | 0.014 | 0.035 | 0.021 | 0.037 | 0.0036 | 0.035 |
| strong, 0.0035 | **0.0002** | 0.0035 | 0.0033 | 0.016 | 0.0047 | 0.0035 |

**Leduc** (cold W0: CFR 0.906, PDCFR+ 0.305).

| Blueprint NC | W1 CFR | W2 CFR | W3 CFR | W5 CFR | W1 PDCFR+ | W2 PDCFR+ |
|---|---|---|---|---|---|---|
| weak, 3.60 | 0.82 | **3.58** | 0.83 | 0.84 | 0.31 | **3.27** |
| moderate, 0.62 | 0.65 | 0.61 | **0.38** | 0.40 | 0.37 | 0.63 |
| strong, 0.071 | 0.65 | **0.082** | **0.065** | 0.12 | **0.40** | **0.10** |

**Findings.**
1. **A warm start can be much worse than a cold start.**
   * W2 at the theoretical maximum *freezes* the average at the blueprint: KP13 weak 0.274 against cold 0.052;
     Leduc weak 3.58 against 0.91.
   * This is Brown's own observation that the maximum T "performs poorly".
2. **Strong blueprints benefit from a large weight; weak ones do not.**
   * Leduc strong: W2 CFR 0.082 against cold 0.906.
   * Leduc strong: W2 PDCFR+ 0.10 against cold 0.31.
3. **The genuine state (W3) is best or near-best for CFR.**
   * A stale state from a different game (W5) is worse, but not catastrophic here.
4. **PDCFR+ gains little from strategy-based warm starting.**
   * Cold PDCFR+ is already strong in KP13 (0.0024 at 20 iterations).
   * W1 hurts on strong Leduc: 0.40 against 0.31.
   * The weight schedule w_t = t⁵ is the reason. A fictitious history of length T_w has weight Σ_{t≤T_w} t⁵ ≈ T_w⁶/6.
     After k new iterations its share is still ≈ 1 − 6k/T_w, so the blueprint dominates for O(T_w) iterations.

**Weight sweep — E, W-weight; KP13, CFR, 20 iterations after W2 with T = f·T_w; cold 0.052.**

| Blueprint NC | 0.01× | 0.1× | 1× | 10× | 100× | Brown projection |
|---|---|---|---|---|---|---|
| weak, 0.94 | 0.054 | 0.266 | 0.742 | 0.912 | 0.934 | T = 0.8 → 0.054 |
| moderate, 0.19 | **0.042** | 0.135 | 0.180 | 0.187 | 0.188 | T = 5.4 → 0.058 |
| strong, 0.015 | 0.016 | **0.013** | 0.016 | 0.015 | 0.015 | T = 104 → **0.013** |

## 4. Theorems

**Theorem W1 (warm-start bound with transport error) — T [O; a corollary of the transport ledger].** Assume:
* vanilla CFR with uniform averaging (or RM+ without linear averaging);
* an initial state (R₀, X₀, W₀, S₀) that is consistent with a fictitious history H of weight W₀ in the **current**
  game, up to a componentwise error e₀ = R₀^H − R₀.

Then after T more iterations:

  NC(x̄, ȳ) ≤ Σ_{i,I} [ √( ‖R₀⁺(I)‖² + T·π_I² L² |A_I| ) + ‖e₀⁺(I)‖_∞ ] / (W₀ + T),

where π_I is I's counterfactual chance mass.

*Proof:* see `c5-regret-transport.md` Theorem T1. ∎

* For Brown's construction, e₀ = 0: the history "σ played W₀ times" is genuine by definition.
* The theorem then says the warm start is *valid*. It says **nothing** about whether it is faster.

**What the certificate decides — T, R.**
* Eq. 3.6 (or ‖R₀⁺‖² ≤ W₀·Σπ²L²|A|) gives the **largest valid** weight.
* The experiments show it is far from the best weight. Validity is not usefulness.
* *Recommendation:*
  1. Choose T_w by Brown's projection, applied to a **certified** upper bound U(σ) on the blueprint's
     exploitability: T_w = g(U(σ)), where g inverts a cold run's certified bound curve.
  2. This never claims more history than the certificate supports.
  3. It matched cold on the weak blueprint and was best on the strong one (0.013), but was 12% worse than cold on the
     moderate blueprint (0.058 against 0.052; best there was 0.01×, 0.042).
  4. For PDCFR+, use T_w small (≤ 10) or no state warm start. Let the blueprint enter through the **incumbent and
     the constraints**, as `c5-safe-blueprint-improvement.md` §3c recommends.

**Conjecture W2 — J.** Certificate-projected weights are never worse than cold by more than the projection's
fitting error. *Not proved:* the projection is an empirical model.

## 5. Status

| Result | Label |
|---|---|
| Recoverability table; identical policies with different futures | T, E |
| Brown regrets ∝ r(σ) ⇒ prediction is redundant (W4 ≡ W2) | T, E |
| Warm start worse than cold at the theoretical maximum weight | E (reproduces Brown's remark) |
| Strong blueprints justify larger weights; certified projection | E, R |
| PDCFR+ weight dominance ≈ 1 − 6k/T_w | T, E |
| Theorem W1 (validity with transport error) | T |
| Conjecture W2 | J |
