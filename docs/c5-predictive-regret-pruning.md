<!-- SPDX-License-Identifier: BSL-1.0 -->
# Brown's negative-regret retention for CFR+ and PDCFR+: exact equivalence, pruning and certificates

On #95, continuing from `2006e42`.
* #88 is unchanged.
* S9 is implemented independently.
* Coordination: #109 (state transport), #112 (work accounting), #115 (versioned certificates).

**Executable:** `research/c_series/c5/c5_pred_prune.py`, output `c5_pred_prune_out.txt` (about 8 min).
* Exact optimizers on c5_efg: alternating updates; the #88 recurrence for PDCFR+, read from
  `research/pdcfr_audit/phaseC/c3_engine.py` on #88.
* Work = terminal histories touched + catch-up passes + guard re-traversals.

**Labels:** [P] published, [O] ours, T theorem, C conditional, J conjecture, E executed.

## 1. The original construction [P]

Brown & Sandholm (2015, with appendix), §4.2. CFR+ stores R^T(I,a) = max{R^{T−1}(I,a) + r^T(I,a), 0}. The modification is:
* R^T(I,a) = r^T(I,a) if r^T(I,a) > 0 and R^{T−1}(I,a) ≤ 0;
* R^T(I,a) = R^{T−1}(I,a) + r^T(I,a) otherwise.

They say it "leads to identical behavior in CFR+, and also allows regret to drop below zero so actions can be pruned".

**The formulation in the request is correct.** One detail: the paper does not write the CFR+ policy equation
explicitly; it relies on the positive-part policy of eq. (7).

What the paper does and does not provide:

| Topic | In the paper |
|---|---|
| CFR+-specific skip rule | none; the CFR rule (Thm 1, eqs. 9–10) is applied to the retained negative regret |
| catch-up | one best response to the opponent's average over the window, treated as played on every skipped iteration |
| reset rule during or at the end of a window | none described |
| CFR+-specific theorem | none; the claim is that "CFR's convergence rate still applies" |
| linear averaging | "does not affect regret or influence the selection of strategies", but makes pruned CFR+ "somewhat noisier"; the experiments report the profile closest to equilibrium found so far |
| minimum skip | 25 iterations |
| results | Leduc ≈ 2× (CFR+), Leduc-5 ≈ 10× |

**Three mechanisms, kept distinct.**
* **A.** RM+ with clipped storage.
* **B.** Signed regret matching with positive-part policies: signed DCFR. This is *P8* here, and the S10 "auxiliary
  ledger" counterexamples concern it.
* **C.** Brown's retention with reset. This is the subject here. The S10 counterexample C(a) (−10 × 20, then +1) shows
  that **A** gives no window and that **B**'s window withholds play. It says nothing against **C**, whose unpruned
  trajectory is that of A (§2).

## 2. Exact unpruned equivalence — T, E

**Theorem 1 (positive-part invariant) [O, generalizing [P]].** Fix:
* a positive discount sequence d_t ≥ 0 (d ≡ 1 for CFR+; d_t = t^{2.3}/(t^{2.3}+1) for PDCFR+);
* a negative-part rule R ↦ ν·R with ν ≥ 0 (ν = 1: Brown's pure retention; ν < 1: discounted retention).

Define

  R̃_t = d_{t−1} R̃_{t−1} + g_t   if R̃_{t−1} > 0;
  R̃_t = g_t                      if R̃_{t−1} ≤ 0 and g_t > 0;
  R̃_t = ν R̃_{t−1} + g_t          otherwise.

Then [R̃_t]₊ = Q_t := [d_{t−1} Q_{t−1} + g_t]₊ for all t, **in floating point**.

*Proof.* Induction on t, with Q₀ = R̃₀ = 0.
1. If R̃_{t−1} > 0, then Q_{t−1} = R̃_{t−1}, and both sides compute fl(d·R̃_{t−1} + g) and clip it.
2. If R̃_{t−1} ≤ 0 and g > 0, then Q_{t−1} = 0, and fl(d·0 + g) = g exactly.
3. Otherwise ν R̃_{t−1} + g ≤ 0, and Q_t = [g]₊ = 0. ∎

**Corollary 1 (the whole trajectory) — T.** Every quantity of the #88 / R-PDCFR+ iteration depends on the stored
regret only through Q:
* RM policies [Q]₊/Σ;
* the #88 prediction Z_{t+1} = [d_t Q_t + g_t]₊;
* the uniform fallback when Σ Z = 0;
* average accumulators (realization × t⁵);
* the clocks;
* the realized-improvement guard (values of policies).

So C reproduces the entire unpruned trajectory, including guard decisions and fallbacks.

*E (part 1):* **EXACT** on MP, RPS, RPS*, KP3 and KP13, for CFR+, PDCFR+ and R-PDCFR+, with ν ∈ {1, ½}.
* 200 iterations each.
* Policies, Q, Z, averages and fallback counts compared with `==` at every iteration.
* The only possible bit difference is the sign of zero.

**Lemma 2 (the S10 finding, used) — T.** Under #88, R̃_t ≤ 0 implies Z_{t+1}(a) = 0.
* *Proof:* Q_t = 0 forces g_t ≤ −d Q_{t−1} ≤ 0, so Z_{t+1} = [g_t]₊ = 0.
* *Consequence:* the predictive term never reactivates a non-positive retained regret on its own. "Unplayed at t+1" is
  then R̃_t(a) ≤ 0 together with Σ_{b≠a} Z_{t+1}(b) > 0.
* The second condition matters. When every Z in the row is 0, #88 plays uniformly, so an action with R̃ ≤ 0 **is**
  played.
* Pruning must check the row, not the action alone. `c5_pred_prune` does.

## 3. What pruning changes — T, E

**Theorem 3 (divergence mechanism).** During a window, the pruned run:
* withholds a;
* does not update D(I,a);
* at the end, adds the window's **signed** sum Σ g_t(a) to R̃ (Brown's catch-up, without resets).

The pruned trajectory equals unpruned C **iff** g_t(a) ≤ 0 throughout the window (for D: iff the BR completion
reproduces D's regrets, which holds trivially when D is empty). The first divergence is at the first window iteration
with g_t(a) > 0: unpruned C resets R̃ to g > 0 and plays a one iteration later.

**Four events (E, part 2):** R̃₀ = −20, |g| ≤ Δ = 3, g = (−1, 2, −1, 1, 3, …).

| Event | Iteration |
|---|---|
| RM+ reactivation (Q > 0) | **2** |
| Brown retention recovery, unpruned (R̃ > 0) | **2**: identical by Theorem 1 |
| #88 predictive policy positive | **3**: one step later (Lemma 2) |
| RBP deadline ⌊\|R̃₀\|/Δ⌋ | **6** |
| signed-sum recovery: what pruned C reconstructs | **11** |

So the pruned action is withheld from 3 to 6 although C would play it from 3. After catch-up its retained value is the
signed sum, not the reset recursion, so it returns "later than CFR+", as the paper itself says.

**What the catch-up reconstructs.** A **genuine history**:
* a has probability 0 during the window;
* D plays a best response to the window's faced opponent sum, a choice that is free because D has own reach 0 there;
* R̃(a) receives that history's signed regret.

It is *not* the C-history of the unpruned run.

**Why the CFR+ linear-averaging guarantee does not survive — T, E.**
* The weighted bound for RM+ (Tammelin; DCFR Thm 1) rests on g_t ≤ Q_t − Q_{t−1} at every step. Summation by parts then
  gives Σ_t w_t g_t ≤ w_T Q_T.
* In a window Q(a) is frozen while g_t(a) can be positive. The retained negative regret that pays for it was earned at
  *smaller* weights.
* *E (part 8), minimal witness:* g = (−1 ×10, +0.9 ×10), deadline 10, linear weights.
  * The true weighted regret is **84.5**.
  * The pruned w_T Q_T = **0**: the bound is invalid.
  * With w_t = t⁵: **1.07e7** against 0.
* *Leduc (C-CFR+, 200 iterations):* 2 infosets violate the per-infoset inequality under pruning; 0 do without it.

**Uniform averaging — T.** Σ_t g_t ≤ R̃ still holds, because resets only increase R̃ and catch-ups add exact sums. The
RM+ potential argument goes through, because Q(a) = 0 throughout the window. So Brown's claim (the CFR rate) holds
**for uniform averaging**.

**Weighted finite-time bound — T [O].** For nondecreasing weights w_t and windows W_k of a pruned action a,

  Σ_t w_t g_t(a) ≤ w_T Q_T(a) + Σ_k Σ_{t∈W_k} w_t [g_t(a)]₊ ≤ w_T Q_T(a) + Δ_I Σ_k Σ_{t∈W_k} w_t.

*Proof:* summation by parts on the steps outside windows, where Q is constant across each window. At each window's
end the catch-up leaves Q(a) = 0 by the deadline. ∎

* The excess is **local**: one pruned (I,a), its counterfactual mass (inside Δ_I), its skipped weights.
* With t⁵ weights, an action pruned a fraction f of the time contributes ≈ f·Δ_I·T⁶/6 against W ≈ T⁶/6. **This does
  not vanish in the worst case.**

## 4. Extension to PDCFR+

| Item | Result |
|---|---|
| retained negative regret during a window | R̃_{t+m} ≤ ν^m R̃_t + Δ_I Σ_{j<m} ν^j |
| deadline | largest m with that bound ≤ 0. ν = 1: ⌊\|R̃\|/Δ_I⌋. ν = ½: ⌊log₂(\|R̃\|/(2Δ_I) + 1)⌋. *E (F92):* closed form = simulation in 18/18 cases (**erratum**: S10 wrote ⌈·⌉ − 1) |
| predictive correction | none needed under #88 (Lemma 2). The 'pred' variant's one-step shortening is conservative only |
| catch-up | R̃(a) += BR value of D against the **unweighted** faced sum − ΔS(I), and D += BR regrets (Brown). With ν < 1 the faced sum must itself be ν-discounted, or R̃ is wrong (the optimizer state only). Z(a) restarts at [d Q]₊ |
| certificate | the **exact weighted ledger** L = Σ_t w_t g_t, kept per row, with the window completed by a BR to the **weighted** faced sum |
| regret error from delayed reactivation | the excess above, charged to (I, a, window) |
| weighted averages | D's accumulators are unchanged (own reach 0). Nothing else is affected |

**Theorem 4 (certified pruning, any optimizer) — T [O].** If every window is completed by a BR to the weighted faced
opponent sum, L is the exact weighted regret of a genuine history whose weighted average is the deployed average. So
for R-PDCFR+ (seat-faced accumulation, guard Σ w r ≥ 0):

  NC(x̄, ȳ) ≤ Σ_{p,I} max_a L_p(I,a)⁺ / W.

* *E:* this certificate bounded the true NC in **every** run of part 3.
* *Unweighted catch-up into the weighted ledger is invalid* (part 8): it gives −46 against the true +84.5, and with t⁵
  weights −2.2e5 against +1.07e7.

**Placement in the C5 ledger — T.** The pruning excess is a weighted regret term. It enters the optimization part
alongside the transport error, as Σ_I max_a(L_T + e_trans + e_prune)⁺/W. It is not an extra additive term outside
the normalization. Then:

  U − V* ≤ looseness + [E − R] + NC_aug − optimism + portfolio,

with NC_aug ≤ Σ_I max_a(L_T + e_trans + e_prune)⁺ / W (`c5-regret-transport.md` §1).

**The weakest sound modifications.**

| Modification | Effect | Evidence |
|---|---|---|
| (i) weighted-ledger deadlines (P6w): keep L(a) ≤ 0 under worst-case increments | no pruning excess at all | windows are short: KP13 median 1, max 23; Leduc max 4 |
| (ii) explicit pruning budgets | prune only while the charged excess ≤ η_t·W_t, η_t → 0; the PDCFR+ asymptotics are then kept up to η_t | **R** |
| (iii) uniform averaging | Brown's theorem holds | it is a control: uniform averaging itself converges far slower (KP13 1.8e‑3 against 3e‑5) |

## 5. R-PDCFR+ and transactions — T, E

**Three guards, three purposes:**
1. the realized-improvement guard (an optimizer inequality: Σ w r ≥ 0);
2. a pruning-certificate check (the window's charged excess within budget);
3. full-game acceptance (U(cand) ≤ L(inc)).

None substitutes for another.

**Guard work under pruning.**
* r_t = u(x_{t+1}, y_t) − u(x_t, y_t) are the root values of the two seat passes.
* Subtrees pruned at seat 0 have probability 0 in both x_t and x_{t+1}, so they contribute equally to both values and
  are not visited.
* Only a fallback costs an extra seat-1 traversal against x_t.
* *E:* no fallbacks occurred in KP13 or Leduc. Guarded and unguarded pruned runs did equal work.

**Transactional semantics.**
* A speculative pruned round snapshots: regrets (retained negatives included), predictions Z, the ledger L, S and S_w,
  average accumulators and W, faced accumulators, budget, clocks, open windows and frozen sets.
* A rejection restores the snapshot and redoes the round unpruned. Work is charged to both attempts.
* *E (part 5):* 64 speculative rounds rejected. The committed state equals the unpruned run **exactly**.

## 6. Dynamic portfolios and versioned validity — T, E

Retained negative regret is a **history statistic**, so the S10 transport table applies to it unchanged.

| Change | Retained regret | RBP deadline (worst case) |
|---|---|---|
| opponent plan added | past own regrets **exact** (the plan had zero probability) | valid while Δ_I is unchanged |
| searcher plan added | others exact; the new action needs a completion (BR) | others valid |
| entry ranges change | **stale**. *E:* 6 retained negatives are positive under replay; Δ_I grew in 26 infosets (KP13) | **invalid** |
| continuation evaluation replaced | **stale**. *E:* 2 flips; Δ_I grew in 52 infosets | **invalid** |
| frontier expanded / gadget changed | as transport cases F / G | invalid |

**One versioned validity mechanism — R.** Tag every certificate with the versions its proof uses:
* game structure;
* payoff / continuation evaluation;
* entry weights;
* policy below.

This covers typed interfaces, exclusion prices, retained regrets and pruning windows. Any version change invalidates
the certificate; it is then transported or recomputed.

**Generalized LMR.** A window is a temporary reduction:
* the action stays represented;
* reactivation happens by deadline (bound) or by fairness (F94);
* chance stays enumerated wherever traversed;
* deployment stays independently certified.

## 7. Experiments (E, part 3)

**KP13**, 400 iterations.

| Variant | NC avg | Work | Notes |
|---|---|---|---|
| P1 CFR+ | 3.03e‑5 | 413k | — |
| P2 C-CFR+ | 3.03e‑5 | 413k | identical to P1 |
| P3 C-CFR+ RBP | **3.03e‑5** | **326k (−21%)** | trajectory unchanged; 2527 windows, median 2, max 124 |
| P4 PDCFR+ | 3.24e‑11 | 414k | — |
| P5 C-PDCFR+ | 3.24e‑11 | 414k | identical to P4 |
| P6 C-PDCFR+ RBP | **3.24e‑11** | **337k (−19%)** | trajectory unchanged; median window 2, max 161 |
| P6w weighted deadline | 3.24e‑11 | 403k (−3%) | median 1, max 23 |
| P7 guarded P6w | 3.0e‑11 | 403k | 0 fallbacks |
| P8 signed predictive DCFR | 3.16e‑11 | 413k | — |

KP13's pruned actions never receive positive regret inside a window, so pruning is exactly trajectory-preserving and
the saving is pure.

**Leduc**, 200 iterations.

| Variant | NC avg | Work | Work to 2e‑2 |
|---|---|---|---|
| P1 / P2 CFR+ | 9.85e‑3 | 1.21M | 771k |
| P3 C-CFR+ RBP | **3.32e‑2 (3.4× worse)** | 1.21M (catch-up 256k) | never |
| P4 / P5 PDCFR+ | 1.49e‑2 | 1.19M | 852k |
| P6 C-PDCFR+ RBP | **1.17e‑2** | 1.17M (catch-up 136k) | **990k (later)** |
| P6w | 1.50e‑2 | 1.19M | 852k (638 windows, max 4) |
| P7 guarded P6w | 1.52e‑2 | 1.19M | 852k (0 fallbacks) |
| P8 signed predictive DCFR | **1.03e‑2** | 1.16M | **767k** |

**The decisive question: does pruning improve convergence per unit of work?**
* **KP13: yes, by 19–21%, with an identical trajectory.**
* **Leduc at 200 iterations: no.**
  * Catch-up costs consume the savings.
  * P3 is 3.4× worse at equal work: this is F104.
  * P6 ends lower but reaches the target later.
* The paper's large gains are reported at long horizons and in bigger games, where windows grow linearly. They are not
  tested here.
* P8 (signed predictive DCFR), the control, was the best Leduc variant. It deserves its own study and is **not**
  adopted.

## 8. Compatibility matrix

| Optimizer | Unpruned C ≡ A | Sound pruning | Guarantee |
|---|---|---|---|
| CFR (signed) | n/a | RBP / BRP [P] | trajectory outside D exact; bound preserved |
| CFR+ / RM+, uniform average | **yes (T, E)** | C + RBP | CFR rate (T) |
| CFR+, linear average | **yes** | C + RBP | **no bound** (witnesses); certificate via the exact ledger (Theorem 4) |
| PDCFR+ (#88), t⁵ average | **yes, including the prediction (T, E)** | C + RBP + weighted catch-up | certified (Theorem 4). Asymptotics only with (i) or (ii) |
| R-PDCFR+ | **yes, including guard decisions** | as PDCFR+; the guard is evaluable on the pruned traversal | certified; fallbacks transactional |
| DCFR(β = 0) / signed predictive (P8) | not applicable (a different trajectory) | logarithmic windows | control |

## 9. Fixtures (F95–F104; F92 and F94 completed)

| ID | Fixture | Result |
|---|---|---|
| F95 | positive-part parity, C vs A, CFR+ (5 games, ν ∈ {1, ½}) | EXACT |
| F96 | parity for PDCFR+ (Z included) and R-PDCFR+ (guard decisions) | EXACT |
| F97 | divergence from a skipped positive regret: events 2 / 3 / 6 / 11 | E |
| F98 | predictive reactivation (3) before the nonpredictive deadline (6); Lemma 2; row-fallback caveat | E, T |
| F99 | weighted bound fails under pruning: 84.5 > 0 (linear), 1.07e7 > 0 (t⁵); Leduc 2 infosets against 0 | E |
| F100 | unweighted catch-up into the weighted ledger flips the sign: −46 against +84.5 | E |
| F101 | stale retained regret after a continuation evaluation is replaced: 2 flips | E |
| F102 | stale deadlines after a range change: 6 flips; Δ grew in 26 infosets | E |
| F103 | guard / speculation rollback: 64 rejections; committed state equals the unpruned run exactly | E |
| F104 | Leduc: pruning (P3) saves visits per iteration but is 3.4× worse at matched work | E |
| F92 | DCFR(β = 0) deadline formula: 18/18 (**corrected** formula) | E |
| F94 | RPS*: permanent pruning gives 0.488; a 25-iteration deadline gives 0.018 | E |

## 10. Unresolved

1. A convergence **rate** for C-PDCFR+ with RBP under t⁵ averaging without a budget. The excess can be Θ(W) in the
   worst case. Is it o(W) in practice, and under what structure?
2. Long-horizon and large-game behaviour (LD6, Mia, Leduc-5). **Not tested here**: the engines lack them.
3. Why signed predictive DCFR (P8) beat PDCFR+ on Leduc at 200 iterations.
4. Whether budgeted pruning (ii) can be tuned without a game-specific parameter.

## 11. Revised S10d contract

**S10d′ — retention, pruning and certificates.**
* *Inputs:* the C representation (Theorem 1), RBP windows (ν = 1) with the row-fallback check, Brown catch-up,
  weighted faced accumulators, the exact weighted ledger L, and transaction snapshots.
* *Invariants:*
  * unpruned parity with #88 is exact (F95–F96);
  * the ledger certificate is ≥ the true NC at every checkpoint;
  * rejected speculative rounds leave no trace (F103);
  * every window is tagged with versions and invalidated on change (F101–F102).
* *Oracle:* the unpruned run, plus an exact best response.
* *Acceptance:*
  * matched-work comparison reported both per iteration and per unit of work;
  * pruning is enabled by default only if it improves NC per unit work on the matched-cost harness (#112).
* *Counters:* terminals touched, catch-up, guard fallbacks, ledger rows, snapshot memory.
* *Failure:*
  * any parity mismatch;
  * a certificate below NC;
  * claiming linear- or t⁵-averaging convergence bounds for pruned runs without budget (ii).
