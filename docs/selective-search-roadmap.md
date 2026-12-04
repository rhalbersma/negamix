# From calibrated full-depth teachers to selective depth-first search: a mathematical dependency roadmap

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** A prioritized roadmap only.
* No new optimizer; #88 unchanged; S11 closed; no experiments.
* It does not duplicate C5 results; it cites them by ledger ID (`docs/c5-theorem-ledger.md`) and by note.
* ChatGPT's C6 workstream (certificate transport, invalidation, selective repair, adaptive-search convergence) is
  not duplicated. Items it owns are marked **[C6]**, and only the validity conditions C5 imposes on them are listed.
* S9 (`c5-procedural-frontier.md` §8) and S10 (`c5-strategic-pruning.md` §8, amended by `c5-s10-closure.md` §3) are
  the existing implementation contracts. New fixtures below are additions, numbered G1–G10.

**Labels:**
* **T** theorem exists (proof in the cited note);
* **C** conditional, or assembly of existing theorems not yet written down;
* **O** open proof obligation;
* **J** conjecture;
* **G** required exact fixture.

**Starting point.**
* Full-depth calibration is completing (#121/#122).
* S12 (#123) found no matched-work acceleration from admitting a lagged neural policy into a complete CFR traversal,
  and recommends (supported by fixtures, not proved) putting neural knowledge **where CFR does not compute**: at
  frontier interfaces of a depth-limited, selectively expanded tree.
* That is the original Negamix objective: depth-first, unbalanced, NNUE-guided imperfect-information search with
  safe selective expansion.

## 0. Dependency graph and priority

```
P1  certified frontier interfaces (neural, typed)      ──┬─► P2  iterative deepening + valid reuse
                                                           ├─► P3  selective reductions + re-search  ─┐
                                                           │                                           ├─► P4  allocation: iterations vs expansion
P2 ───────────────────────────────────────────────────────┘                                           │
P3 ─────────────────────────────────────────────────────────────────────────────────────────────────── ├─► P5  convergence: fair repair + eventual exact expansion
P6  information-driven reductions (suspense / surprise)  ◄── P1, P3 (allocation signal only; certification via P1)
```

**Priority order:** P1 → P2 → P3 → P4 → P5 → P6.

**First point where acceleration becomes measurable:** P3's fixture G5, selective vs balanced depth-limited
search at **matched work and equal certified bound**.

## 1. What survives an unbalanced tree and a changing frontier

This table is the backbone. Every item below must respect it.

| Object | Unbalanced tree (fixed frontier) | Frontier changes between iterations | Source |
|---|---|---|---|
| Transaction certificate NC(σ′) ≤ T₀(Û) + T₁(Û) | **T**: region-wise. Needs closure for the *changed* player at region boundaries (cut at public actions); depth may differ per region | **T**, recomputed per transaction. Envelopes are reusable **iff** −i's policy in the region is unchanged, evaluated at the **new** entry weights | X1, X2 |
| Additive composition of excess | **T**: plan-weighted per region, so mixed depths add | **T** | X3 |
| CFR-D consistency NC(σ̄) ≤ (R₀+R₁)/W + Σ W_tΓ_t/W + O(Uw_T/W) | **T**: per boundary b; depth-agnostic | **C**: values used before replacement time τ must upper-bound the typed BR values of the *finally deployed* continuation. Otherwise only the provisional term (W_τ/W_T)·η_old is controlled | search-audit Thm 6.1, §6.3 (R1)–(R3); endogenous-shift §4.3 |
| Trunk incentive caps | **T**: depend only on the trunk | survive changes **below** the trunk; invalid if the trunk changes | search-audit §5.2 |
| Neural value intervals | constraints, **not** certificates | same | search-audit §5.1 |
| Optimizer state (regrets, prediction) | — | **warm start only**: transport ledger e₀ measured in the new game. Under #88: a clock reset erases Q₀; a continuing clock pays c(t₀)‖Q₀‖² | T1, T2, W1, Q6; c5-initialization Thm A; S10 closure §3 |
| Averages | — | restart, or convex mixing with fictitious weight W₀ and e₀ measured in the current game | S10 closure §3.1(3); Q4 |
| Deadlines / pruning windows | **T** for a fixed game | **invalidate** on any change affecting the row's subtree | P2, D1; pruning-budgets |
| Incremental / cached values over public subtrees | — | reusable **only** under information closure (or versioned straddling policies) | F110; S10 closure §2 |
| Argmax-plan re-search rule | **T** per round | re-evaluated after every tightening or upstream change (same trunk pass) | S4; search-transactions §2c |
| VOI ≤ U·m·√(2I) | **T** under information-only refinement with a fixed continuation | **invalid** once the continuation conditions on the reveal (structural part) | I2 (qualified) |
| Accepted certified bound | monotone by the acceptance rule | monotone | X5 |
| Internal estimates (frontier values, solver values) | no monotonicity | no monotonicity (odd/even effects) | X5 |

## 2. Items

### P1 — Balanced depth-limited CFR with certified frontier interfaces

* **Existing (T):**
  * X1/X2/X3: compositional transaction certificate;
  * Theorem 6.1: CFR-D consistency, plus the §6.2 alternation term Δ;
  * Q1: augmented game, multi-valued frontier with private-state types;
  * S6: two-sided frontier;
  * S8: own portfolio plus exact rival is safe;
  * Q8: pricing plus witnesses gives the full-depth optimum (double oracle);
  * S1/S2/S9: resolve caps, joint gift allocation, anytime acceptance rule B;
  * search-audit §5: neural intervals are constraints; trunk incentive caps;
  * endogenous-shift Thm 5: typed robustness at low-mass states;
  * followups Thm 1.1 (cross accumulation) and Thm 2.4 (sound independent acceptance).
* **Conditional / conjectured:**
  * own-solve accumulation converges (J);
  * worst-case depth growth of the high/low transfer constants (J).
* **Open obligations:**
  * **O1.1 [C6]** Conservative typed caps κ_J from neural typed CFV outputs at scale. This is the hand-off of
    endogenous-shift Thm 5. C5's validity condition: caps are degree-1 in the *defender's* reach and must not be
    discounted by the rival type's own range (search-audit §5.1).
  * **O1.2** Thm 6.1 under the exact #88 weighting (discount d_t, weights t⁵, alternation) — **C, assembly**.
    Lemma A1 (c5-initialization) supplies the weighted interval bound, so R_i in Thm 6.1 can be the #88 ledger. Write
    it down and check the Δ term under #88.
  * **O1.3** The scale bottleneck: one exact continuation pass per round (Q10). Nested oracles (Q9, J) are the open
    route. Without them P1 certifies but does not scale.
* **Fixtures:**
  * **G1:** depth-limited KP13 and LP3 at depths 1–3 with (a) exact frontier values and (b) values perturbed by a
    typed error model (centred, degree-1 in defender reach). Check Thm 6.1's inequality, with Γ_t and Δ, at every
    round under #88.
  * **G2:** interval caps used as constraints. Measure feasibility (does a continuation meeting the caps exist?) and
    usefulness (excess ≤ plan-weighted Σ 2e_J) as the error scale varies.

### P2 — Iterative deepening and valid reuse

* **Existing (T):**
  * X5 survival table and monotone accepted bound (search-transactions §2a);
  * T1 transport ledger and T2 exact completions (BR for an added action, one fixed-continuation traversal for an
    expansion);
  * W1, Q6: carrying state is sound;
  * Thm A (#88): clock reset vs continuation; the certificate is sound under any reuse;
  * S10 closure §3.2 default: restart the clock at each deepening step and carry the average with measured e₀;
  * §6.3 (R1)–(R3): frontier replacement conditions;
  * X8: transposition-table semantics need path-independence;
  * F110: information closure.
* **Unbalanced / changing frontier.**
  * Deepening one region changes the game only below that region's boundary. Envelopes of *other* regions survive
    iff −i is unchanged there.
  * The transport error e₀ is local to the deepened region plus its effect on entry weights, and it is measured by
    one trunk pass.
* **Open obligations:**
  * **O2.1** The transport ledger under #88 weights: T1 is proved for uniform averaging; "weighted variants C via
    exact embedding". **C, assembly** from T1 plus Lemma A1/A2. Deliverable: e₀ and the continuing-clock penalty in
    one bound.
  * **O2.2** Regret reuse with CFR-D consistency across ID steps. Regrets accumulated against depth-d frontier values
    are consistent for the depth-(d+1) deployment iff those values upper-bound the final typed BR values (§6.3). With
    neural values this holds only with caps (O1.1). **C.**
  * **O2.3 [C6]** A reuse policy for interfaces across paths: the transposition analogue. C5's validity condition is
    path-independence plus information closure (F110), or versioned straddling policies.
* **Fixtures:**
  * **G3** (extends the S10f closure amendments; same invariants: every reduced item has a deadline, only certified
    deployment): ID d → d+1 on KP13 and LP3, comparing (i) restart, (ii) clock-reset carry (predicted no-op after one
    update), (iii) continuing-clock carry, (iv) average transport with measured e₀. Report the certified bound and
    the work.
  * **G4:** an interface reuse across two paths into the same public subtree with and without information closure:
    the F110 pattern at the search level.

### P3 — Selective depth reductions and re-search

* **Existing (T):**
  * the argmax-plan rule: exact certification after at most #regions rounds (S4; replaces the withdrawn static
    selective sufficiency);
  * the generalized LMR rule with the corrected re-search trigger: T > target, K on the current argmax plan of T(Û),
    λ_K > 0 (search-transactions §2c; sound by X1);
  * deterrence and zero-reach handling through caps versus margins;
  * "zero sensitivity ≠ zero potential" (safe-blueprint §4.2);
  * triggers must use strategic weights × typed excess (endogenous-shift §4.4);
  * deadlines P2, deadline fairness D1, weighted pruning budgets (θ-budget, noncircular);
  * PVS fail-high = re-search (X8, perfect-information case).
* **Unbalanced / changing frontier.**
  * The rules are region-wise and per round, so unbalanced depth is native.
  * After any upstream change, envelopes are re-evaluated at the new weights and margins recomputed in the same trunk
    pass. The trigger fires automatically, with no separate importance bookkeeping.
  * Pruning windows are **invalidated** by frontier changes in their subtree (table §1).
* **Open obligations:**
  * **O3.1** Efficiency theory: when does selective search with the argmax-plan rule do less work than balanced
    search to the same certified bound? X8 notes that perfect-information efficiency depends on ordering. **No
    imperfect-information analogue exists. O.**
  * **O3.2** Re-search count across ID iterations: bounded per round (≤ #regions), but the cumulative count across
    deepening steps is unbounded in general. **J:** bounded by Σ_d #regions_d under argmax-plan ordering.
  * **O3.3** Margin tests as cheap verification (the null-window analogue): a region within its margin μ_K needs no
    exact pass. This is T (search-transactions §2b); its cost accounting under #88 is **C**.
* **Fixtures** (G5 is the depth-limited, exact-leaf analogue of S9e/S9f and S10f. Those contracts measure work to
  25/50/90% of the full-depth gain for blueprint improvement. G5 uses the same metrics and the same split of
  strategic, certificate, generation and transport work, but for **solving** a depth-limited game rather than
  improving a frozen blueprint; it does not replace them):
  * **G5 (first acceleration test):** selective (argmax-plan + LMR) vs balanced depth-limited search on LP3 and KP13
    with exact-oracle leaves, then with typed-error leaves. Matched work, equal certified bound. Report the
    expansions, re-searches, passes and the certified bound over time.
  * **G6:** deterrence and zero-reach adversarial cases (native-adversarial specifications; reuse, do not
    duplicate).

### P4 — Allocation between CFR iterations and frontier expansion

* **Existing:**
  * Q3 ledger identity U − V* = looseness + missing + optimization − optimism + portfolio (T);
  * Q7 error-decomposition schedule (R, E: a third of the certificate work of interleaving every iteration);
  * Thm 6.1 split into optimization R/W and frontier Γ (T);
  * I3 allocation rule: correctness, then certification by λ/c, then resource by β/c (R). Note the corrected
    priority: λ_K, not s·λ, which double-counted mass;
  * followups Thm 2.4 (T);
  * S12: neural work belongs at the frontier (R).
* **Open obligations:**
  * **O4.1** A certified marginal-value rule. Spend the next unit of work on the ledger term with the largest
    certified decrease per unit cost.
    * The optimization term is available free from the regret certificate (#88 ledger, Lemma A2 rate).
    * Looseness λ_K comes from the trunk pass.
    * The missing and portfolio terms need a pricing (witness) pass.
    * **C:** with fairness (each term receives work infinitely often), greedy-by-term converges (combines Thm B and
      D1). **O:** any rate.
  * **O4.2** The clock decision at a frontier change (Thm A) as part of allocation: reset (erase Q, keep the average)
    vs continue (keep Q, pay c(t₀)‖Q₀‖²). **C:** reset is preferable unless the transported Q₀ is the true regret of
    the new game.
  * **O4.3** A cost model for unbalanced trees: pass cost ∝ explicit nodes, and the per-region expansion cost c_K.
    Needed for any matched-work claim.
* **Fixtures:**
  * **G7:** schedules on LP3 and KP13: fixed iterations per depth; Q7's rule; the greedy certified-term rule (O4.1).
    Matched work, unbalanced trees. Reproduce Q7 first.

### P5 — Convergence under fair selective repair and eventual exact expansion

* **Existing:**
  * Theorem B (T): eventual full expansion, generator ε_k → 0, exact certification, rule A or B;
  * D1 (T): deadline fairness;
  * Conjecture R (J): relevance-driven, no expansion off argmax plans;
  * X7 is withdrawn (vacuous under rejection);
  * counterexamples:
    * vacuous fairness (Leduc 0.2152 vs 0.2183);
    * prefix-optimal stall (0.1598 vs E* 0.0856);
    * permanent pruning (RPS* 0.488, F94);
    * safe stagnation (1.821 vs 0.561);
  * persistent neural shift floor (endogenous-shift §4.2: warm starts and weighting do not remove it).
* **Open obligations:**
  * **O5.1** Theorem B with *transported* optimizer state across infinitely many frontier changes τ_k.
    * **C:** sufficient condition Σ_k (W_{τ_k}/W_T)·e₀^{(k)} → 0 plus a bounded Thm-A penalty per change, assembled
      from T1, endogenous-shift §4.3 and Thm A.
    * **O:** whether geometric deepening schedules satisfy it under #88's t⁵ weights.
  * **O5.2** Convergence with neural leaves that are never fully expanded: NC → (plan-weighted cap excess, X3) + the
    typed-error floor. **C, assembly.** "Eventual exact expansion" is precisely what removes the floor.
  * **O5.3 [C6]** Conjecture R. The obstacle is zero-sensitivity, high-potential regions. Research-grade; last
    priority.
  * **O5.4** Rates (any). **O.**
* **Fixtures:**
  * **G8:** frontier changing every k rounds, transport vs restart, with the certified bound over time on KP13/LP3.
    Check O5.1's condition empirically.
  * **G9:** the four counterexamples above as regression fixtures (reuse; do not duplicate).

### P6 — Information-driven reductions (ex-ante suspense, realized surprise)

* **Existing:**
  * I1 (T): range change ≤ U(|Δm| + m√(2KL));
  * I2 (T, qualified): VOI of a hidden reveal ≤ U·m·√(2I) under information-only refinement. The structural part
    (unlocked actions, defender conditioning) has no information bound;
  * I3 (R): suspense is a predictor, not a certificate;
  * E1–E3: information and significance decouple.
* **New assembly (C, short proof):**
  * Ex-ante suspense is the expected realized surprise: I = E_o[KL(posterior_o ‖ prior)].
  * With **typed** interfaces, a realized reveal changes only entry weights. Envelopes stay valid at the new weights
    (X1 sublinearity), so **realized surprise affects allocation, not validity**.
  * With **ranged** (single-valued) frontier values, I1 with KL = realized surprise s bounds the value change by
    U(|Δm| + m√(2s)). That gives a sound re-search threshold for ranged frontiers.
  * Status: **O6.1**, a short derivation to write and check.
* **Open obligations:**
  * **O6.2** Suspense-guided depth reduction in unbalanced trees. Soundness is automatic (certificate). Efficiency is
    open, and coupled to O3.1.
  * **O6.3** Structural reveals must be expanded or trivially capped; there is no information bound (I2 qualified).
    This needs a classifier of structural vs informational reveals per game. Stratego reveals are mostly structural
    for the revealed piece's own moves.
* **Fixtures:**
  * **G10:** hidden-reveal games (E1–E3) plus a realized-surprise trigger vs the argmax-plan trigger. Compare the
    certified bound and the work, on ranged and typed frontiers.

## 3. Prioritized plan

| # | Step | Depends on | Kind | Why now |
|---|---|---|---|---|
| 1 | O1.2 (#88-weighted Thm 6.1), O2.1 (#88-weighted transport) | — | C, assembly | low risk; makes every later certificate #88-native |
| 2 | G1, G2: certified frontier interfaces with exact and typed-error leaves | step 1 | fixtures | the interface contract everything rests on; S12 says neural belongs here |
| 3 | O1.1 [C6]: conservative typed caps from neural outputs | step 2 | O | the soundness gate for neural leaves |
| 4 | G3, G4: ID with reuse; clock rule; information closure | steps 1–2 | fixtures | the reuse rules are T, but untested under #88 at search level |
| 5 | **G5**: selective vs balanced at matched work and equal certified bound | steps 2–4 | fixture | **the first acceleration measurement**; decides whether P4–P6 are worth pursuing |
| 6 | O4.1 + G7: certified allocation rule | step 5 | C + fixture | only meaningful once G5 shows selective gains |
| 7 | O5.1, O5.2 + G8, G9: convergence with transport and neural floors | steps 4–6 | C + fixtures | turns "anytime sound" into "anytime sound and convergent" |
| 8 | O6.1 + G10: realized-surprise triggers | step 5 | C + fixture | allocation refinement |
| 9 | O3.1, O3.2, O5.3, O5.4 | — | O / J | research-grade; not on the critical path |

**Decision rule for G5 (R, revised).** A negative G5 result (no matched-work gain of selective over balanced
search at equal certified bound) triggers **mechanism diagnosis, not abandonment**. Diagnose in this order:
1. **Depth and branching sufficiency.** LP3 and KP13 may be too shallow and too narrow for selective-search economics.
   With few regions per level, the argmax-plan rule cannot skip much, so a null result there need not transfer.
2. **The cost model (O4.3).** Does the pass accounting charge selective search for overheads that scale differently
   in deep games (trunk passes, interface bookkeeping)?
3. **Ordering (O3.1).** Was the expansion order poor, as in alpha-beta without move ordering?
4. **Interface looseness.** Are caps too loose for the argmax-plan rule to settle early?

Only after these are understood, and if the diagnosis points to a structural rather than scale or ordering cause,
should steps 6–9 be reconsidered. A positive G5 result proceeds to steps 6–8.

**Not in scope.** The proposed sampled-self-play calibration track (kept separate from this roadmap); new optimizers; S11 (prediction); proposal-as-prediction (S12 Q7); neural training. Neural
components enter only as frontier interfaces under P1's contract.
