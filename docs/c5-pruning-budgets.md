<!-- SPDX-License-Identifier: BSL-1.0 -->
# Weighted pruning deadlines, certified budgets and asymptotic convergence (S10, part 4)

On #95, continuing from `d07e319`.
* The Brown-retention parity result (`c5-predictive-regret-pruning.md`) is taken as completed.
* #88 is unchanged.
* Coordination: #109, #112, #115.

**Executable:** `research/c_series/c5/c5_budget.py`, output `c5_budget_out.txt` (about 25 min in Python).
* Work = terminal histories touched + catch-up passes.
* "inc est" is the cost of the incremental ledger of §5, estimated in place of catch-up.

**Labels:** T theorem, C conditional, J conjecture, E executed, R recommendation.

## 1. Deadlines in the weighted domain — T, E

For a pruned action a at row I (player p), with averaging weights w_s, exact weighted ledger L_t(a) = Σ_{s≤t} w_s g_s(a),
and per-step bound |g_s(a)| ≤ Δ_I (payoff range × counterfactual chance mass of I):

| Domain | Deadline m | Leaves the window with |
|---|---|---|
| retained unweighted R̃ (Brown) | ⌊\|R̃_t(a)\|/Δ_I⌋ | R̃ ≤ 0 |
| retained, negatives discounted by ν < 1 | ⌊log_{1/ν}(1 + (1−ν)\|R̃\|/Δ_I)⌋; ν = ½: ⌊log₂(\|R̃\|/(2Δ_I) + 1)⌋ | R̃ ≤ 0 |
| **weighted ledger** | max{m : L_t(a) + Δ_I Σ_{s=t+1}^{t+m} w_s ≤ 0} | **L(a) ≤ 0** |

**Comparison.** Suppose a's regret rate is steady (−ρ per step in the retained regret, −ρ′ per unit of weight in the
ledger) and w_s = s^γ. Then

  m_w ≈ t·((1 + ρ′/Δ)^{1/(γ+1)} − 1) ≈ t·ρ′/((γ+1)Δ),  against  m_u ≈ t·ρ/Δ.

Both grow **linearly in t**, but the weighted deadline is shorter by a factor of about (ρ′/ρ)/(γ+1): **1/6 for t⁵**.

*E (part A, ratio on windows ≥ 4):* **0.083** (KP13) and **0.053** (Leduc). This is below 1/6 because R̃ retains only
since its last reset, while L also carries the action's earlier positive episodes (ρ′ < ρ). The median weighted window
is 0–2 iterations.

## 2. What a pruning window costs: two different excesses — T

* **Optimizer-side excess** E_pp = Σ_windows Σ w_s [g_s(a)]₊: the positive regret the optimizer never saw.
* **Certificate-side excess** E_c = Σ_windows [L(a) at window end]₊: what pruning can add to the certificate.

**Theorem 1 (interval telescoping; RM+ / CFR+ with nondecreasing weights).** Let windows end at times τ_k, with
retained Q(a) = 0 inside windows and after each catch-up. Then

  L_T(a) ≤ w_T Q_T(a) + Σ_k [L_{τ_k}(a)]₊ = w_T Q_T(a) + E_c(a).

The infosets of D are completed by a best response (non-positive window regrets) and add no excess.

*Proof.*
1. On each active interval (τ_k, τ_{k+1}), the per-step inequality g_s ≤ Q_s − Q_{s−1} holds.
2. Summation by parts from a start with Q ≥ 0 gives Σ_{s∈(τ_k, τ_{k+1}]} w_s g_s ≤ w_{τ_{k+1}} Q_{τ_{k+1}}.
3. Chaining these from the last window end, L_T ≤ max(L_{τ_last}, 0) + w_T Q_T ≤ … ∎

**Corollary 1 (weighted deadlines preserve the rate) — T.** With weighted-domain deadlines every window ends with
L ≤ 0, so E_c = 0. The pruned run then satisfies **the unpruned bound**,
NC ≤ Σ_I w_T max_a Q_T(I,a)/W, with no excess term, even though E_pp may be Θ(W).

*E (scalar witness S, t⁵ weights):* E_pp/W stays ≈ 0.46 up to T = 4000 under both deadline rules. The certificate-side
excess E_c is 0 here: E_pp does not enter the certificate.

**Unweighted deadlines.** E_c can be positive. *Witness (F99):* L ends at **+84.5** (linear weights) or **+1.07e7**
(t⁵), against a pruned bound of 0.

**Update (consolidation round):** proved. Lemma A1 of `c5-initialization-and-prediction.md` gives the interval bound
for the exact #88 recurrence from any nonnegative start, and F107 executes it. Weighted deadlines therefore preserve
the PDCFR+ certificate bound (T). The rate holds for R-PDCFR+, and for plain alternation under the #88 alternation
condition. If T lies inside a window, L_T counts as a window end. The original paragraph follows.

**PDCFR+ — C.** Theorem 1 needs only an *interval bound*: for any start state with Q ≥ 0, the optimizer's weighted
regret over (τ, T] is ≤ B(T).
* RM+ and CFR+ satisfy it.
* For the discounted, predictive #88 recurrence it is an **assumption**. The PDCFR+ analysis is stated from a zero
  start.
* Without it, the exact weighted ledger (`c5-predictive-regret-pruning.md` Thm 4) still *certifies* every run; it does
  not *predict* convergence.

## 3. Convergence conditions on E(T)/W(T) — T

Let B(T) be the unpruned interval bound and E(T) = Σ_{(I,a)} E_c(I,a) the cumulative certified pruning excess. Then

  NC(x̄_T) ≤ C_T := Σ_I max_a L_T(I,a)⁺ / W(T) ≤ (B(T) + E(T)) / W(T).

| Condition | Consequence |
|---|---|
| E(T)/W(T) → 0, with B/W → 0 | convergence |
| E(T)/W(T) = O(B(T)/W(T)) | **unpruned rate preserved** up to a constant (CFR+ with linear weights: O(1/√T)) |
| E(T) = 0 (weighted deadlines) | the unpruned rate, exactly |

**Charging.** E_c is charged to (I, a) at window creation, from the worst case e_k = [L_t(a) + Δ_I Σ_{window} w_s]₊.
* It involves only that row's counterfactual mass (inside Δ_I) and the skipped weights.
* It is zero up to the weighted deadline.

## 4. Budgets, replenishment, correction, shortening — T, R, E

**Erratum (consolidation round):** the derivation below solves C_T ≤ B/W + θ C_T for C_T. That step is circular,
because the budget is enforced at window creation against the then-current certificate, which itself contains the
pruning excess. The noncircular statement charges worst-case excess at creation and bounds M_T = max_s C_s W_s ≤
A_T/(1−θ). It is in `c5-initialization-and-prediction.md` §3; the conclusion is unchanged.

**Self-normalizing budget — T.** Extend windows beyond the weighted deadline only while E(T) ≤ θ·C_T·W(T). Then
C_T ≤ B/W + θ C_T, so

  C_T ≤ (B(T)/W(T)) / (1 − θ).

* The rate is preserved for any θ < 1, with no game-specific constant.
* **Replenishment is automatic:** the budget grows with C_T·W(T).
* **Adaptive shortening** is the per-window cut-off at the remaining budget.
* **Periodic exact correction** (reactivating everything every K iterations) is unnecessary for the certificate. It
  only resets the optimizer-side excess.

**E (part B; KP13 2000 iterations, Leduc 800 iterations).**

| Variant | KP13 NC at 2000 | KP13 work | Leduc NC at 400 / 800 | Leduc work to 1e‑2 |
|---|---|---|---|---|
| P4 PDCFR+ | 2.64e‑15 | 2.07M | 4.54e‑3 / 2.13e‑3 | 1.61M |
| P6 unweighted RBP | 2.64e‑15 (**identical trajectory**) | **1.43M (−31%)** | **1.09e‑2 / 3.24e‑3** (worse) | 2.33M (**+44%**) |
| P6w weighted deadlines | 2.64e‑15 | 1.67M (−19%) | 4.21e‑3 / 1.75e‑3 | 1.57M (−3%) |
| P6b, θ = 0.1 | 2.64e‑15 | 1.67M | 4.23e‑3 / 1.98e‑3 | 1.57M |
| P6b, θ = 0.5 | 2.64e‑15 | 1.67M | 4.66e‑3 / 2.16e‑3 | 1.63M |

*Reading the results.*
* **KP13.** The budget never extended a window: C_T ≈ 1e‑15 makes the budget ≈ 0, so P6b = P6w. Unweighted windows
  are safe there because the pruned actions are genuinely dominated (identical trajectory), and they save 31%.
* **Leduc.** Unweighted windows hurt convergence per work by 44%. Weighted and budgeted windows are safe, but save at
  most 3%, because catch-up (≈ 0.8M) consumes almost the entire traversal saving.

**Conclusion.** Weighted deadlines make pruning **sound and rate-preserving**, but at these horizons they yield little
saving. The saving must come from cheaper completion (§5), from longer horizons (windows grow linearly in t), or from
games with deep dominated subtrees.

## 5. Incremental completion, without a separate catch-up (useful return) — T, E

**Erratum (consolidation round, F110 executed):** the first disjunct of condition (i), "a is observed", is false.
* An opponent infoset reached after p's public action a also contains histories with p's other private states.
* For those, a is not pruned, so the infoset keeps positive cf weight and a moving policy.
* Measured: exact (≤ 1e‑16) when D has no decisions; up to 0.28 on Leduc when it does.
* Correct condition: D contains no opponent decision, or every opponent infoset meeting D lies inside D. See
  `c5-initialization-and-prediction.md` §4.

**Condition (closed window).**
* (i) Every opponent infoset that intersects D(I,a) lies inside D: a is observed, or D is information-closed for the
  opponent.
* (ii) Chance in D is fixed.

**Theorem 2.** Under (i)–(ii), during the window the opponent's cf weights in D are 0. So its regrets in D receive
zero updates, and its policy there is constant:
* CFR+: the regrets are unchanged;
* PDCFR+: the regrets are scaled by d, and the prediction [d Q + 0]₊ keeps the same direction.

p's own policy in D is frozen. Hence each history h ∈ I has a **constant** continuation value c(h). The window's
contributions are then exact linear functionals of quantities the traversal already computes at I:
* g_s(a) = Σ_{h∈I} w_s(h)·c(h) − v_s(I), **per step**, at O(\|hist(I)\|) cost;
* the weighted ledger update w_s g_s(a), exact, with no catch-up;
* **exact reactivation**: g_s(a) > 0 ⇔ unpruned C would play a at s+1 (Lemma 2 of the retention note). So a's own
  trajectory is identical to the unpruned one.

**Useful return.** c(h) are the child values computed in the last unpruned traversal of a: store them, rather than
recomputing them.

**What remains.** The infosets of D have frozen regrets: a lag inside D only.
* Either complete them by a best response at reactivation: one pass, needed only if D is non-empty.
* Or replay them from stored per-step entry weights: exact, at the cost of the skipped work.

**Cost — E.** Incremental beats catch-up only when \|D\| > m·\|hist(I)\|.

| Game | Incremental estimate | Catch-up | Why |
|---|---|---|---|
| KP13 | 856k | 73k | leaf actions: D is a single terminal per history |
| Leduc | ≈ 0.80M | ≈ 0.82M | about equal at these window lengths |

The incremental form pays off for deep subtrees and long windows, i.e. at longer horizons. Its main value now is
**exact reactivation**, which removes divergence altogether.

## 6. Audit: adding an opponent plan — T

**Scope.** An opponent coordinate j (plan, action or column) is added at the opponent's infoset J.

**Historical completion.** In every past iteration, j had probability 0. That history is genuine.

**Existing coordinates.**
* All searcher regrets, ledgers and retained values are **exact**.
* The searcher's counterfactual values were computed against the opponent's actual past strategies, which never used j.
* The opponent's existing coordinates at J and elsewhere are unchanged.
* This holds for **every** representation (signed, clipped, retained, discounted), because those coordinates' update
  histories are unchanged.

**New coordinate.** Its regret needs a completion, R(j) = Σ_s w_s (v_s(j) − v_s(J)), with v_s(j) evaluated against
the searcher's past iterates.
* Exact via the faced weighted sum for linear statistics.
* Not exact for clipped or discounted states (S10).
* Zero initialization is a transport error.

**Assumptions:**
* (a) The strategy spaces of existing coordinates are unchanged.
* (b) The information partition of existing histories is unchanged. If j creates new histories inside existing
  searcher infosets, those had opponent reach 0 in the past, so their past contribution is 0 and the statement stands.
  If adding j *merges or splits* existing infosets, it does not.
* (c) The payoff range is unchanged, so Δ_I and the worst-case deadlines remain valid. Average-based conditions (BRP,
  exclusion prices) do not survive.

## 7. Audit: the R-PDCFR+ guard under pruning — T

The guard uses r_t = u(x_{t+1}, y_t) − u(x_t, y_t) on the **actually played** (pruned) iterates. Pruned subtrees have
own reach 0 in both x_t and x_{t+1}.

* **Restricted guard = full-game guard.** They coincide: neither depends on D's stored policy or on any completion.
* **What is certified.** The realized-guard identity W·NC(x̄, ȳ) = R_x + R_y − Σ_alt w_t r_t holds for the played
  history, with Σ_alt w_t r_t ≥ 0. So W·NC ≤ R_x + R_y.
* **Completions do not affect the regrets.** R_x = max_x Σ w u(x, y_t) − Σ w u(x_t, y_t) does not depend on how
  unreached infosets are completed. Completions enter only through the **CFR decomposition**
  R_x ≤ Σ_I max_a L(I,a)⁺, which holds for *any* consistent completion. The BR completion minimizes D's terms.
* **Guards not to confuse:** (1) the optimizer inequality Σ w r ≥ 0; (2) budget validity (E ≤ θ C W); (3) full-game
  acceptance U(cand) ≤ L(inc). Pruning touches only (2).

## 8. Signed predictive DCFR: where the advantage comes from — E

Part C, average NC. ν is the negative-regret discount; ν = 0 is **exactly** PDCFR+.

| Variant | KP13 at 400 / 2000 | Leduc at 200 / 800 |
|---|---|---|
| ν = 0, predictive (= PDCFR+) | 3.2e‑11 / 2.6e‑15 | 1.49e‑2 / 2.13e‑3 |
| ν = 0, **no prediction** | 1.9e‑4 / 3.5e‑5 | **5.7e‑3 / 7.1e‑4** |
| ν = 0.5, predictive (P8) | 3.2e‑11 / 2.2e‑15 | 1.03e‑2 / 1.96e‑3 |
| ν = 0.5, no prediction | 2.9e‑4 / 6.2e‑5 | 6.9e‑3 / **4.7e‑4** |
| ν = 0.9, predictive | 1.8e‑4 / 1.2e‑8 | 8.3e‑3 / 1.41e‑3 |
| ν = 1, predictive | 7.1e‑12 / 7.9e‑16 | 2.8e‑1 / 1.7e‑1 (**fails**) |

**Findings.**
1. The P8 advantage on Leduc **persists but is modest**: 1.96e‑3 against 2.13e‑3 at 800 iterations, at equal work
   (identical traversal).
2. **The larger effect is the prediction itself:** on Leduc, *removing* the #88 prediction is 3× better at 800
   iterations (7.1e‑4 against 2.1e‑3); on KP13 the prediction is 10³–10¹⁰× better.
3. Undiscounted negative retention without reset (ν = 1, mechanism B) fails on Leduc.
4. ν = 0.9 is non-monotone on KP13 (1.8e‑4 at 400).

**Not adopted.** The Leduc observation concerns #88's prediction at short and medium horizons. It belongs to the #88
investigation, which is unchanged here; it is not a reason to switch optimizers.

## 9. Fixtures (F105–F112)

| ID | Fixture | Status |
|---|---|---|
| F105 | weighted deadline ≤ unweighted deadline; measured ratio ≤ 1/6 on KP13 and Leduc | E |
| F106 | weighted-deadline runs: every window ends with L(a) ≤ 0; E_c = 0 | spec, checked by construction |
| F107 | Theorem 1 inequality on random RM+ sequences with windows | **E, passes** (`c5_adapt.py`) |
| F108 | budget rule: C_T ≤ (B/W)/(1−θ); P6b = P6w when C_T is tiny (KP13) | E |
| F109 | Leduc: unweighted pruning 44% *more* work to 1e‑2; weighted −3% | E |
| F110 | incremental completion: exact per-step g(a) on closed windows; reactivation identical to unpruned | **E: exact without decisions in D; erratum otherwise** (`c5_adapt.py`) |
| F111 | opponent-plan addition: existing coordinates bit-identical; new coordinate needs completion | spec |
| F112 | signed predictive DCFR family table (part C) | E |

## 10. Implementation contracts (S10d′ split)

**S10d′.1 — negative-regret retention.**
* *Inputs:* the #88 recurrence. *Output:* the C representation.
* *Invariant:* exact unpruned parity (F95–F96). *Oracle:* #88 itself.
* *Acceptance:* `==` parity over ≥ 1000 iterations on MP, RPS, RPS*, KP3, KP13 and LP3.
* *Counters:* none. *Failure:* any mismatch.

**S10d′.2 — original Brown pruning reproduction.**
* *Inputs:* CFR and CFR+ (and RM+ with uniform averaging), Leduc and Leduc-5 if available.
* *Invariants:* RBP Thm 1 (regrets outside D unchanged); minimum window 25 as in the paper.
* *Oracle:* the unpruned run.
* *Acceptance:* report the paper's metric (nodes touched against exploitability, best-so-far profile) **and** ours
  (average profile, matched work).
* *Failure:* claiming parity with the paper's speedups without the best-so-far reporting.

**S10d′.3 — predictive pruning with exact weighted certification.**
* *Inputs:* S10d′.1 + windows + the exact weighted ledger with BR completion (or the incremental completion of §5 on
  closed windows).
* *Invariants:* certificate ≥ true NC (F100); transactional rollback exact (F103); versioned invalidation
  (F101–F102).
* *Oracle:* an exact best response.
* *Acceptance:* a certificate check at every checkpoint.
* *Failure:* a certificate below NC.
* *Closure amendments:*
  * incremental completion only when D has no opponent decisions, or with versioned straddling policies (F110,
    `c5-s10-closure.md` §2);
  * U9 is resolved, so catch-ups need no extra assumption for PDCFR+.

**S10d′.4 — convergence-preserving budgets.**
* *Inputs:* weighted-domain deadlines + the θ-budget (θ ∈ {0, 0.1, 0.5}; θ = 0 means weighted deadlines only).
* *Invariants:* E_c ≤ θ C W at all times; F106, F108.
* *Oracle:* the ledger.
* *Acceptance:* C_T ≤ (unpruned C_T)/(1−θ) + tolerance at matched iterations.
* *Failure:* unweighted windows enabled by default.

**S10d′.5 — matched-work native evaluation (#112).**
* *Inputs:* S10d′.3 and S10d′.4 on KP13, LP3, LD6 and Mia, at long horizons.
* *Output:* work to fixed relative accuracy, split into traversal, catch-up or incremental, and ledger.
* *Acceptance:* enable pruning by default only if work-to-target improves by ≥ 10% on the harness.
* *Failure:* reporting visits per iteration instead of work to target.

## 11. Status

| Result | Label |
|---|---|
| Weighted deadlines ≈ (γ+1)× shorter, linear in t | T, E |
| Two excesses; interval telescoping (RM+ / CFR+) | T |
| Weighted deadlines preserve the unpruned rate exactly | T (RM+ / CFR+); C (PDCFR+: interval bound assumed) |
| Convergence and rate conditions on E/W; θ-budget | T |
| Incremental exact completion on closed windows | T; cost E |
| Opponent-plan addition: existing coordinates exact; scope | T |
| R-PDCFR+ guard under pruning = full-game guard on played iterates | T |
| Leduc: pruning gains small or negative at ≤ 800 iterations; KP13 −19% to −31% | E |
| Signed predictive DCFR: modest gain; the prediction is the larger factor on Leduc | E |
| PDCFR+ interval bound | **T** (Lemma A1, consolidation) |
