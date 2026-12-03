# C5 / S10 closure at `f40bd78`

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Status.** The C5 / S10 research stage (warm starting, regret transport, strategic pruning, predictive retention,
pruning budgets, initialization) is **closed at `f40bd78`** on PR #95.
* No further broad research rounds.
* No changes to #88, calibration or S9.
* No optimizer is adopted.
* Adaptive prediction is deferred to S11 (`docs/s11-adaptive-prediction.md`).

**Priority.** The project milestone is completing experiments **A–E on LP3 and LP13**. The S10 results below enter
that work only through the implementation contracts, as correctness rules for state reuse and incremental
computation. They do not add steps to the critical path.

## 1. What is closed

| Topic | Final label | Source |
|---|---|---|
| PDCFR+ interval bound from any nonnegative start (Lemma A1) | T | `c5-initialization-and-prediction.md` §2.1 |
| Potential with initial state; penalty c(t₀)‖Q₀‖², erased only by a clock reset | T | §2.2–2.3 |
| Weighted deadlines preserve the certificate bound for PDCFR+; rate for R-PDCFR+ | T | §3 |
| Plain alternating PDCFR+ rate | open, as in #88 | `pdcfr-proof-audit.md` |
| θ-budget, noncircular (M_T ≤ A_T/(1−θ), charges at creation) | T | §3 |
| Incremental completion: exact only without opponent decisions in D | T + counterexample (F110) | §4 |
| Prediction mechanism; fixed and adaptive λ | E; deferred to S11 | §5, `s11-adaptive-prediction.md` |

All negative results stay in place: F83, F85, F94, F99, F100, F109, F110 and F121, plus the Leduc pruning losses.

## 2. General warning (from F110): public-tree closure does not imply information-set closure

**Statement — T, with counterexample.**
* Let D be a public subtree, such as the subtree below an observed action.
* An infoset J of any player can meet D while also containing histories outside D. These are histories that differ
  only in private information, i.e. in a player's own cards.
* J's policy is driven by all of its histories, so it moves even when nothing inside D is updated.
* Any quantity computed over D that depends on J's policy is therefore **not** a function of D's state alone.

**Counterexample (F110).**
* Pruning p's public action a at one private state leaves the opponent's infosets after a reachable through p's
  other private states.
* Continuation values stored at window start drift: up to 0.28 on Leduc, 2e‑6 on KP13.
* The drift is zero (≤ 1e‑16) only when D contains no opponent decision.

**Applies to:**
* **Incremental completion** of pruned windows (S10d′.3).
* **Selective search and selective deepening:** a frozen or skipped public subtree is not frozen in value unless
  every straddling infoset is frozen too (S10f).
* **Value caching and reuse keyed by public state:**
  * continuation-value caches;
  * frontier and portfolio prices (S9/S10e, read-only here);
  * transposition-style reuse in depth-limited search (#109, #115).
* **Any claim that "the opponent's regrets in D receive zero updates".**

**Rule for implementations.** A cached or incremental quantity over a public subtree D is reusable only if one of
the following holds:
* (a) every infoset of every player whose policy enters the quantity is contained in D; or
* (b) the cache key includes a version of the policy at every straddling infoset, and the entry is invalidated when
  any of those policies changes; or
* (c) the quantity is recomputed, i.e. a catch-up.

Public-tree closure alone is never sufficient. Fixture: F110 (both classes) must pass in any implementation that
claims incremental exactness.

## 3. Nonzero initialization: implications for the implementation contracts

**State.** "#88 optimizer state" means the tuple (Q, Z, x̄, W, t, guard budget):
* Q — stored regrets;
* Z — next prediction;
* x̄ — weighted average;
* W — accumulated weight;
* t — clock;
* guard budget — R-PDCFR+ only.

Theorem A determines what each component buys when it is reused.

### 3.1 Optimizer-state reuse (all contracts)

1. **The clock decides whether reused regrets matter.**
   * *Restart the clock (t = 0):* the first update erases Q (d₀ = 0). Reusing Q is then a **no-op after one
     iteration**. Only Z (one policy) and, separately, the average survive. Do not pay to store, transport or
     certify Q in this mode.
   * *Continue the clock (t = t₀):* Q persists. Discounting removes at most 8% of ‖Q₀‖² once t₀ ≥ 10. The cost is an
     extra O(‖Q₀‖/T) in NC, which is only diluted by W.
2. **Certification is unaffected by reuse.**
   * The exact weighted ledger L = Σ w g is built from post-reuse instantaneous regrets.
   * Lemma A1 holds for any Q₀ ≥ 0, so certificates remain sound whatever Q is reused.
   * Reuse changes **speed only**: an inconsistent Q₀ cost seven orders of magnitude on KP13 at 200 iterations
     (F115).
3. **Average reuse is the cheap channel.**
   * NC is convex. A reused average x̄₀ with fictitious weight W₀ = Σ_{t≤t₀} w_t contributes
     W₀·NC(x̄₀)/(W₀ + W), where NC(x̄₀) is measured in the **current** game (e₀ of S10b/S10c).
   * This term decays like (t₀/T)^{γ+1}.
4. **The guard is not transported.** The R-PDCFR+ budget Σ w r restarts at 0 on reuse. Theorem A's rate for
   R-PDCFR+ needs no guard history.
5. **Versioning.** Q, Z, W and t are history statistics (N10): versioned with the game, range and continuation
   portfolio, and invalidated with them.

### 3.2 Iterative deepening (S10f)

* **New rows** added at the current clock with Q = 0: no penalty (Lemma A1 coordinate-wise).
* **Seeded rows** from the shallower solve, at a continuing clock, are a Q₀ for the deeper game:
  * the leaf values changed, so Q₀ are not the regrets of any history of the deeper game;
  * the certificate stays sound (§3.1 item 2);
  * the speed cost is c(t₀)‖Q₀‖².
* **Default for A–E on LP3/LP13 (R):** at each deepening step, restart the clock and carry the *average* (with its
  measured e₀). Carry Q at a continuing clock only where the change is local, i.e. the deepened rows lie inside an
  information-closed region (§2).
* **Selective deepening:** a non-deepened public subtree keeps its values only under the §2 rule.

### 3.3 Regret transport (S10c)

* The E_trans ledger and acceptance F85–F88 are unchanged.
* **Addition:** transported regrets are a Q₀.
  * With a clock reset, #88 erases them after one update, so transport reduces to strategy/average transport.
  * With a continuing clock, transport pays c(t₀)‖Q₀‖² on the optimizer side, in addition to E_trans on the
    certificate side.
  * Report both quantities.
* **Acceptance addition:** a transported run with a continuing clock is not reported as faster than strategy transport
  unless measured at matched work.

### 3.4 Strategy warm start (S10b)

* The S10b invariants stand: Brown history, e₀ = 0, W4 ≡ W2.
* **Addition:** with the #88 clock reset, the Brown construction's regret component is erased after one update. The
  warm start is carried entirely by Z₀ and the fictitious average. A continuing clock is the only mode in which the
  constructed regrets act.

### 3.5 Pruning completion and budgets (S10d′.3, S10d′.4)

* Catch-up completions write a nonnegative Q at a continuing clock. Lemma A1 applies from the catch-up time with a
  favourable term, so **U9 is resolved**. Weighted deadlines need no further assumption for PDCFR+.
* The incremental-completion option of S10d′.3 is restricted by §2: allowed only when D has no opponent decisions,
  or under rule (b).
* The S10d′.4 budget is implemented as in `c5-initialization-and-prediction.md` §3:
  * worst-case charges at window creation;
  * acceptance via M_T.

### 3.6 Dynamic portfolios (S10e)

* Adding a coordinate with Q = 0 at the current clock costs nothing; removing one is harmless.
* Exclusion invalidation rules (F93) are unchanged. Cached prices keyed by public state fall under §2.

## 4. Pointers

* Proofs and measurements: `docs/c5-initialization-and-prediction.md`.
* Deferred stage: `docs/s11-adaptive-prediction.md`.
* Ledger: `docs/c5-theorem-ledger.md` §15–16.
* Executable: `research/c_series/c5/c5_adapt.py`.
