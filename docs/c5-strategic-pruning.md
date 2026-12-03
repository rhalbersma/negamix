<!-- SPDX-License-Identifier: BSL-1.0 -->
# Strategic pruning, temporary reductions and the S10 contract (S10, part 3)

> **Follow-up** (`docs/c5-predictive-regret-pruning.md`):
> * **Clipped-optimizer conclusion qualified.** The "window 0 for clipped optimizers" conclusion applies to clipped
>   *storage* (mechanism A) and to signed side ledgers (B). Brown's retention with reset (C) reproduces CFR+,
>   PDCFR+ and R-PDCFR+ **exactly** when unpruned, and admits RBP windows. Its pruned runs are certified by the exact
>   weighted ledger.
> * **Erratum, DCFR(β = 0) deadline:** m = ⌊log₂(|R|/(2Δ) + 1)⌋ (verified 18/18), not ⌈·⌉ − 1.
> * **F92 and F94 are now executed.**
> * **S10d is superseded by S10d′.**
> * **S10d′ is split into S10d′.1–S10d′.5** (`docs/c5-pruning-budgets.md` §10), with weighted deadlines and
>   budgets.

On #95. Companion notes: `docs/c5-strategy-warm-start.md`, `docs/c5-regret-transport.md`.

**Executable:** `research/c_series/c5/c5_prune.py`, output `c5_prune_out.txt` (about 2 min).
* Work is counted in terminal histories touched.
* Partial pruning (skipping zero-reach subtrees) is included in **every** variant, so the comparisons isolate
  regret- and best-response pruning.

## 1. Literature

| Mechanism | Original result | CFR+ | DCFR | PDCFR+ / R-PDCFR+ |
|---|---|---|---|---|
| **RBP** (Brown & Sandholm 2015) | prune D(I,a) when R(I,a) ≤ 0 for m = ⌊\|R(I,a)\| / (U(I,a) − L(I))⌋ iterations. Thm 1: regrets elsewhere are unchanged, so the convergence bound is unchanged. At revisit, a best response to the opponent's average over the skipped iterations is treated as played. | **needs modified CFR+**: regrets may go negative, and R jumps to r when r > 0 after R ≤ 0. Reactivation is checked only after the window, so actions can return **later** than in CFR+; linear averaging becomes noisier | not discussed (2015) | not covered |
| **BRP** (Brown & Sandholm 2017) | prune if T·ψ^{σ̄,T}(I,a) ≤ Σ_t v^{σ_t}(I) (eq. 5), for T′ = [Σ_t v(I) − ψ]/(U − L) iterations (eq. 6). At the end, set regrets as if a near-CBR had been played on **every** iteration (eqs. 7–8). Thm 1: the bound is not worse. Thm 2: actions not in a CBR to any Nash equilibrium are asymptotically pruned. Thm 3: O(\|S\|T + \|H\| ln T) work | applies to RM+ (the experiments used RM+); **only guaranteed without linear averaging**, and does worse empirically with CFR+'s linear averaging | not discussed | not covered |
| **DCFR** (2019) | β ≤ 0 keeps negative regrets bounded (constant at β = 0), which makes RBP less compatible; β > 0 lets negative regrets go to −∞ | — | as stated | — |

## 2. Reproduction and compatibility (E, `c5_prune` P, C)

**BRP on exact full-depth games.** Work to reach the target NC, and final NC at the same iteration count.

| Game / optimizer | No pruning | BRP |
|---|---|---|
| KP13, CFR | 327k to 3e‑3; final 2.60e‑3 at 375k | **263k**; final 2.60e‑3 at **298k**; 1705 windows (median 3) |
| KP13, RM+ (uniform average) | 249k; 1.80e‑3 at 413k | **212k**; 1.80e‑3 at **333k** |
| KP13, CFR+ (linear average) | 35.7k; 3.0e‑5 at 413k | 35.1k; 3.0e‑5 at 333k |
| Leduc, CFR | — ; 7.10e‑2 at 1.12M | — ; 7.14e‑2 at 1.19M; 13724 windows (median **1**) |
| Leduc, RM+ | — ; 4.61e‑2 at 1.83M | — ; 4.57e‑2 at 1.76M |
| Leduc, CFR+ (linear average) | 554k to 3e‑2; 4.56e‑3 | 556k; **1.28e‑2** (worse) |

**What this establishes.**
* BRP saves 15–20% of the work on KP13, for CFR and RM+, with the same final exploitability.
* On Leduc at 300 iterations, windows are mostly 1 iteration, and catch-up costs eat the savings. BRP's gains are
  asymptotic (Thm 3); the horizons here are short.
* **With linear averaging (CFR+), BRP degraded Leduc's final NC by 2.8×.** This reproduces the paper's caveat.

**Four kinds of guarantee — kept distinct.**

| Mechanism | Guarantee |
|---|---|
| RBP on vanilla CFR | **exact trajectory preservation** outside D(I,a) (Thm 1); bound unchanged |
| BRP on vanilla CFR / RM+ | **bound preserved**, trajectory not preserved (D's regrets are replaced) |
| RBP on modified CFR+ / BRP with linear averaging | **asymptotic convergence** claimed for the first; no guarantee for the second |
| anything on the PDCFR+ family | **empirical only**, until the extensions of §3 |

**Counterexamples (C).**
* **(a) CFR+ clipping.**
  * Instantaneous regrets −10 (×20) then +1. The clipped Q returns to 1 > 0 on the 21st step, so CFR+ plays the action
    again.
  * The signed sum is −199. An RBP window from the signed sum (199 steps) would withhold an action CFR+ plays; a window
    from Q is 0.
  * Clipping destroys exactly the information that RBP needs.
* **(b) Prediction with signed regrets.** Combine Brown's signed CFR+ variant with the #88 prediction.
  * R_{t−1} = −10 and r_t = 9 give R_t = −0.95 < 0, yet Z_{t+1} = d·R_t + r_t = 8.05 > 0.
  * An action with negative cumulative regret is played.
* **(c) Negative result.** The hypothesized clipped-regret failure under prediction does **not** occur with the #88
  recurrence.
  * Q_t = 0 implies r_t ≤ 0, hence Z_{t+1} = 0.
  * *E:* 0 of 6944 entries in KP13.
* **(d) DCFR(β = 0).** Negative regrets are halved every iteration: R_k = R/2^k + 2Δ(1 − 2^{−k}) in the worst case.
  * So the window is k < log₂(\|R\|/(2Δ) + 1): logarithmic.
  * DCFR(β > 0) and vanilla CFR give linear windows.

## 3. Safe reactivation deadlines — T

In every case the action must stay unplayed. Here Δ bounds \|r_t(I,a)\|, i.e. the payoff range times I's
counterfactual chance mass.

| Optimizer | "Unplayed" condition | Deadline m (iterations) |
|---|---|---|
| CFR (signed) | R ≤ 0 | ⌊\|R\|/Δ⌋ |
| DCFR(α, β) | discounted R ≤ 0, negative factor d₋(t) = t^β/(t^β+1) | largest m with R·Π_{j<m} d₋ + Δ·Σ_{k<m} Π_{k<j<m} d₋ ≤ 0. For β = 0: m = ⌈log₂(\|R\|/(2Δ) + 1)⌉ − 1 |
| signed + prediction (Z = [d R + r]₊) | d_t R_t + r_t ≤ 0 at every step | the CFR/DCFR deadline evaluated against the threshold −Δ/d instead of 0: one step shorter for d ≈ 1 |
| CFR+ / PDCFR+ (clipped Q) | Q stays 0, i.e. every future r ≤ 0 | **0** from regrets alone. Positive only from a **dominance window**: a certified U(I,a) ≤ L(I) valid for the next m opponent iterates (§4) |
| R-PDCFR+ | as PDCFR+; the guard measures *realized* seat-0 improvement, which stays well-defined under pruning | the regret-bound argument needs the BRP catch-up in the faced-accumulator form — C |

**An auxiliary signed ledger beside clipped Q does not, by itself, permit pruning — T.** The optimizer plays from Q;
a negative signed sum does not stop Q from turning positive on the next positive r.

Two ways out:
1. **Change the optimizer** to a signed or delayed-reactivation variant. That is Brown's modified CFR+; it needs its
   own convergence argument (asymptotic only).
2. **Certify r ≤ 0 for a window.** This preserves the trajectory exactly, i.e. it is an exact cutoff. It requires an
   upper envelope on the action's counterfactual value below a lower bound on the infoset's value, for every opponent
   iterate in the window.
   * This is the strategic analogue of an alpha-beta cutoff.
   * It is available permanently for actions dominated against all opponent strategies.
   * In general it needs a bound on opponent drift, which PDCFR+ does not supply.

**A procedural traversal skips pruned descendants without visiting them — T, E.**
* *During* the window, nothing in D(I,a) is touched.
* *At the end*, the BRP catch-up is **one** best-response pass over D(I,a) against the faced average. The fixture
  charges it.
* Space can be released during the window (Total RBP / BRP Corollary 1).

## 4. Best-response pruning and our certificates

**ψ is our interface.** BRP's ψ^{σ̄}(I,a) is the pruned player's counterfactual best-response value of D(I,a)
against the opponent's faced average: our typed best-response interface B, evaluated at the average entry weights.
* Condition (5) says: this interface is below the cumulative realized value S_I. That is a **negative price**.
* BRP's catch-up is the **fixed-continuation completion** of the transport note (Case D/F), with the completion
  chosen as a best response.

**One traversal gives a witness and a pruning certificate — T.** The best-response pass over D(I,a) returns:
* the value ψ: the pruning certificate when T·ψ ≤ S_I;
* the plan attaining it: a searcher continuation, which is a pricing candidate;
* the opponent's counterfactual values under the same pass: interface data.

**Temporary exclusion from a portfolio — T.** Suppose a plan k has price ρ_k(ȳ) ≤ −m < 0 against the restricted
rival mixture ȳ. Prices are Lipschitz in ȳ: |Δρ_k| ≤ U·mass·TV(ȳ′, ȳ). So exclusion is valid while the cumulative
drift of ȳ stays below m/(U·mass).

**Invalidation of a pruning or exclusion certificate.**

| Event | Effect |
|---|---|
| opponent strategy (ȳ or the faced average) changes | re-evaluate when the drift budget is spent |
| entry range changes | prices are linear in entry weights: recompute |
| a new continuation (witness) is added | **invalid immediately**: ȳ can jump |
| a descendant is physically expanded | the plan's values change: recompute |
| the incumbent is replaced | prices are relative to the restricted equilibrium: recompute |

**Adversarial example: a stale certificate after portfolio expansion — E (`c5_prune` Q, RPS*).**
* Searcher plans {R, P}, rival witness {R}. The price of S is −1.0, so S is excluded.
* After the rival adds witness P, the price of S is **+0.167**: the exclusion is stale.
* At the full equilibrium, S has weight 0.429.
* **S is irrelevant to the current best response but essential to every equilibrium.** BRP's Theorem 2 speaks of
  best responses to *some Nash equilibrium*, not to the current best response.

## 5. Temporary reductions and an iterative-deepening controller

**Work items.** Each reducible item q carries a **value bound**:
* a **strategic iteration**: its ledger term [R − LB];
* an **opponent plan**: [U − R];
* a **searcher plan**: its price ρ;
* **certificate refinement**: [U − E] on the maximizing plan;
* **physical depth**: oracle looseness, i.e. the U − L of a nested interface.

It also carries a **reactivation deadline** d_q: a §3 deadline, a drift budget, or a round count. Surprise and
suspense may order equal-value items. They never set a value bound: information is not strategic importance
(`c5-information-allocation.md`).

**Controller.**
1. Start with a shallow, **complete** strategic representation: every action and chance outcome has an interface
   (exact, envelope or trivial cap). There is no chance sampling.
2. Warm-start the incumbent and constraints from the blueprint. State warm starting uses a certified-projection weight
   (`c5-strategy-warm-start.md` §4).
3. Reduce items whose value bound is below the current largest ledger term. Give each a deadline.
4. Optimize with PDCFR+ on the restricted representation.
5. Generate plans when [U − R] or ρ dominates (error decomposition).
6. Re-search items whose certificates become insufficient, by the argmax-plan rule, or whose deadline expires.
7. Deploy only certified improvements: U(cand) ≤ L(inc).

**Theorem D (deadline fairness) — T.** Assume:
* a finite game;
* exact oracles;
* every reduced item is reactivated within D rounds of its reduction;
* the controller satisfies the inexact constraint-generation theorem (`c5-procedural-frontier.md` §3a) on the
  representation in force;
* physical expansion eventually completes on items whose oracle stays ambiguous.

Then the certified bound converges to V*.

*Proof:*
1. Deadlines make every item active infinitely often.
2. Between activations the representation is fixed, so the inexact constraint-generation and double-oracle theorems
   apply to it.
3. Finitely many plans and depths exist. ∎

**Counterexample without deadlines — E (`c5_prune` S).**
* RPS*: negative-regret actions at t = 5 pruned forever gives NC **0.488** after 400 iterations, against 1.8e‑3
  unpruned.
* KP13: the same rule happens to be harmless (2.6e‑3 in both). The pruned actions there are genuinely dominated.
* BRP's own condition (5) with permanent windows was also harmless on KP13. Fairness failures are game-dependent, which
  is why the guarantee must come from deadlines.

**Exact cutoff against heuristic postponement.**
* An item may be **dropped** only by an exact certificate:
  * dominance against all opponents;
  * a negative price with an exhausted-proof drift budget;
  * a region off every maximizing plan with zero price.
* Everything else is **postponed**, with a deadline.

**Conjecture D′ — J.** Relevance-driven controllers, with deadlines that grow with the item's certified negative
value (for example m = ⌊|ρ|/(U·drift rate)⌋), converge without ever activating items whose value bound stays
negative. This is unproven: drift rates of PDCFR+ iterates are not bounded a priori.

## 6. The ten required counterexamples

| # | Counterexample | Where | Result |
|---|---|---|---|
| 1 | identical policies, different histories | `c5_warm` H | same policy; current NC after 10 iterations 0.257 against 0.491 |
| 2 | warm start worse than cold | `c5_warm` W, W-weight | KP13 weak, W2: 0.274 against 0.052; Leduc weak: 3.58 against 0.91 |
| 3 | incorrect transfer after a range change | `c5_warm` T-B | certificate 0.0085 with true NC 0.185 |
| 4 | incorrect transfer after adding an action | `c5_warm` D | certificate 0.025 with true NC 0.172 |
| 5 | pruning failure from CFR+ clipping | `c5_prune` C(a) | Q returns to 1 while the signed sum is −199 |
| 6 | pruning failure from a predictive update | `c5_prune` C(b) | R = −0.95, Z = 8.05; negative result C(c) for clipped Q |
| 7 | stale pruning certificate after portfolio expansion | `c5_prune` Q | price of S: −1.0 → +0.167 |
| 8 | irrelevant to the current best response, essential at the optimum | `c5_prune` Q | S has weight 0.429 at equilibrium |
| 9 | misleading local regret bound despite high full-game exploitability | `c5_proc` A, F70 | augmented error 5e‑13 against missing gap 0.104 |
| 10 | selective schedule stagnating without fairness | `c5_prune` S; `c5_proc` E | RPS* 0.488 against 1.8e‑3; AB static 0.9 against 0 |

## 7. Fixtures (F81–F94)

| ID | Fixture |
|---|---|
| F81 | identical-policy states (RPS*) diverge: current NC 0.257 against 0.491 after 10 CFR iterations |
| F82 | Brown regrets ∝ r(σ): W4 ≡ W2 for PDCFR+ (to 1e‑12) |
| F83 | warm start at the theoretical maximum weight is worse than cold (KP13 weak, Leduc weak) |
| F84 | weight sweep: 0.01× ≈ cold on a weak blueprint; ≤ cold at ≥ 0.1× on a strong blueprint; projection ≤ 1.15× cold (moderate: 0.058 vs 0.052) and best on the strong blueprint |
| F85 | transport ledger: naive transport gives an INVALID certificate in A, B, D, F |
| F86 | exact transport is valid; at w = 0.01 it beats restart in A and B |
| F87 | added-action reconstruction W₀ψ − S_I gives a valid certificate |
| F88 | consistent expansion (fixed-continuation completion) gives a valid certificate |
| F89 | BRP on KP13 (CFR, RM+): same final NC, ≥ 15% less work |
| F90 | BRP with linear averaging (CFR+ on Leduc): final NC worse than unpruned |
| F91 | clipping and prediction counterexamples (C a–b) and the negative result (C c) |
| F92 | DCFR(β = 0) deadline is logarithmic: closed form checked against simulation (**spec; not yet executed**) |
| F93 | stale portfolio exclusion (RPS*): price −1.0 → +0.167; equilibrium weight 0.429 |
| F94 | permanent pruning: RPS* NC ≥ 0.4 after 400 iterations (executed); the same rule with deadlines converges (**spec; not yet executed**) |

## 8. S10 implementation contract (for Claude Code; independent of S9)

> **Closure amendments (`f40bd78`):** `docs/c5-s10-closure.md` §3 amends S10b, S10c, S10e and S10f for #88
> optimizer-state reuse (a clock reset erases reused regrets; a continuing clock pays c(t₀)‖Q₀‖²; certificates stay
> sound) and §2 adds the rule that public-tree closure does not imply information-set closure.

**S10a — original-paper reproduction.**
* *Inputs:* KP3, KP13, Leduc; vanilla CFR, RM+, CFR+, DCFR.
* *Outputs:* RBP / BRP windows and work; warm-start curves (Brown construction and projection).
* *Invariants:*
  * RBP on CFR: regrets outside D(I,a) bit-identical to unpruned;
  * BRP: final NC equal within 1e‑9 at matched iterations (KP13).
* *Oracle:* an exact best response, independent code.
* *Acceptance:* F89, F90, F83, F84.
* *Counters:* terminals touched, catch-up passes, peak regret storage.
* *Failure:* any regret mismatch outside D(I,a).

**S10b — strategy-based warm starting for the existing optimizer.**
* *Inputs:* a blueprint (tabular, then a frozen NNUE policy); PDCFR+.
* *Outputs:* the warm-started state with an explicit fictitious history (weight, clock).
* *Invariants:* e₀ = 0 by construction (Brown history); W4 ≡ W2 (F82).
* *Oracle:* exact NC.
* *Acceptance:* never worse than cold by more than 15% at matched work with the projected weight (the moderate KP13
  case is 12% worse here); report W1 and W2 separately.
* *Counters:* construction traversal charged.
* *Failure:* use of the theoretical maximum weight as default.

**S10c — certified regret transport.**
* *Inputs:* the change events A–G.
* *Outputs:* the transported state and the E_trans ledger.
* *Invariants:* the certificate with E_trans bounds the true NC at every checkpoint.
* *Oracle:* exact NC, plus replay.
* *Acceptance:* F85–F88.
* *Counters:* replay and statistic work, plus memory (per-entry statistics for B).
* *Failure:* any certificate below the true NC.

**S10d — regret-based and best-response pruning.**
* *Inputs:* CFR / RM+ first. PDCFR+ only via dominance windows.
* *Outputs:* pruned traversal; deadlines.
* *Invariants:*
  * no visits inside pruned D(I,a) during a window;
  * catch-up charged;
  * trajectory identity where §2 claims it.
* *Oracle:* the unpruned run.
* *Acceptance:* F89–F92.
* *Failure:* pruning on clipped Q, or on a signed side ledger, presented as trajectory-preserving.

**S10e — compatibility with dynamic continuation portfolios.**
* *Inputs:* the S9 augmented game (read-only dependency on S9b outputs).
* *Outputs:* exclusion certificates with drift budgets.
* *Invariants:* every exclusion is invalidated on witness addition, range change, expansion or incumbent replacement.
* *Oracle:* exact prices.
* *Acceptance:* F93.
* *Failure:* an exclusion surviving a witness addition.

**S10f — selective iterative deepening and matched-cost evaluation.**
* *Inputs:* the §5 controller.
* *Outputs:* work to 25%, 50% and 90% of the full-depth gain, split into strategic / certificate / generation /
  transport work.
* *Invariants:* every reduced item has a deadline; only certified deployment.
* *Oracle:* exact.
* *Acceptance:* F94; no accepted worsening.
* *Failure:* a reduced item without a deadline.
* *Closure amendments:*
  * restart the clock at each deepening step and carry the average (with its measured e₀);
  * skipped public subtrees keep their values only under the information-closure rule (`c5-s10-closure.md` §2–3.2).

## 9. Status

| Result | Label |
|---|---|
| BRP reproduction: KP13 savings; Leduc short-horizon neutral; linear averaging harmful | E (consistent with [P]) |
| Deadline table (CFR, DCFR, signed + prediction; clipped = 0) | T |
| Signed side ledger is insufficient; dominance windows are exact cutoffs | T |
| ψ = typed interface; BRP catch-up = transport completion; one pass gives witness and certificate | T [O] |
| Portfolio exclusion with drift budget; invalidation list; stale and essential example | T, E |
| Theorem D (deadline fairness) | T |
| Conjecture D′ (relevance without fixed deadlines) | J |
