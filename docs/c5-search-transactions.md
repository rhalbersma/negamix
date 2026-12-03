<!-- SPDX-License-Identifier: BSL-1.0 -->
# Compositional search transactions: a certificate theorem for depth-first imperfect-information search

This note is on #95 (Tracks 1, 2, 4). Coordination:
* C6 (ChatGPT) owns transport, invalidation and repair policy;
* #115 (Claude Code) owns the native implementation.

This note supplies one theorem, the interface contract derived from it, and a minimal search
specification. **The native Kuhn negative results stand.** Nothing here claims to repair those
runs before it is tested.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_transaction.py` (about 2 s). Output is in
`c5_transaction_out.txt`.

## 0. The idea in one paragraph

Earlier certificates (S_pd, S_str) bound the change in best-response value *relative to a
teacher*. Coordinated changes along one path then pay a coupling term, and the joint improvement
of `c5-frontier-certificates.md` §3c could not be certified that way. This note bounds the new
profile's best-response values **absolutely**:
* each player's best response is an exact max–sum over a hierarchy of information-closed public
  regions;
* each region crosses its boundary only through a **typed best-response interface**: a sublinear
  function of unnormalized entry weights;
* a transaction recomputes the interfaces of regions in which the *other* player's policy changed,
  and evaluates stored envelopes of every other region at the **new** entry weights.

There is no coupling term, no teacher, and no full-game traversal. Iterative deepening, reductions
and re-search are then rules for *which* interfaces to recompute.

## 1. The transaction theorem

### 1a. Setting and the boundary objects

**Assumptions.**
* (G) A finite two-player zero-sum extensive-form game with perfect recall, payoffs |u| ≤ U.
* (H) A **region hierarchy** ℛ. Each region K is the union of the subtrees rooted at the histories
  H_K of a set of public states. Children are disjoint subtrees inside their parent. The root region
  is the trunk.
* (C) **Information closure for the changed player:** every infoset of a player whose policy the
  transaction changes, and that intersects a region, lies inside that region.
  * Closure for the *best-responding* player is needed only for **tightness**, not soundness (§1c).
  * Public-state-rooted regions satisfy (C) automatically when actions are public at region
    boundaries.

**Entry types and weights.**
* For player i and region K, partition H_K by i's information at entry. The cells are the **entry
  types** J (i's infoset or sequence plus private chance).
* The counterfactual entry weight of h ∈ J is w_i(h) = π_c(h)·π_{−i}^σ(h). It is degree 1 in the
  other player's reach; i's own reach is excluded.

**Interface.**

  B^i_{K,J}(w) = max over i's continuation plans from J of Σ_{h∈J} w(h)·u_i(h; plan, σ_{−i}|_K).

This is the typed best-response counterfactual value. It is **sublinear** in w (convex and
positively homogeneous) and U-Lipschitz in ℓ1. It depends on σ only through **−i's policy inside
K**.

**Boundary objects and their status.**

| Object | Definition | Status |
|---|---|---|
| typed best-response interface B^i_{K,J}(w) | above | **authoritative** when computed by an exact pass, or as an upper bound with a proof |
| fixed-policy envelope Ê^i_{K,J}(·) | sublinear upper envelope from certified points (per-state caps plus certification points) | **authoritative upper bound for all w**, while −i's policy in K is unchanged |
| re-solve-valid incentive constraint | caps U_J imposed on a re-solve (the S5b gadget) | authoritative only after the post-solve check B ≤ U_J (a local pass); an *intention* until then |
| own-side unnormalized typed CFVs | values of the solver's own policy, paired with accumulation (rule (C)) | authoritative for the **regret ledger**, irrelevant to the best-response bound |
| local equilibrium values | values of a selected equilibrium at given ranges | **estimates**: class (c) discontinuous; never interfaces |
| entry margins μ_K | slack before region K enters a best-response plan of the parent | **derived** from the parent pass |
| decoupling masses | Σ π span TV inside K | only for teacher-relative screens; **not needed** for this theorem |
| solve and approximation residuals | ranged gaps γ, regret certificates, neural errors | γ and regret: authoritative if computed exactly; neural errors: estimates |
| neural values and intervals | — | **not certificates** |

Rival infosets spanning several histories are handled inside B by the max over *plans* (a
per-infoset choice that aggregates over the infoset's histories). The theorem needs no per-history
independence.

### 1b. Statement

Fix σ (the incumbent) and σ′ (after the transaction). For player i, call region K
**−i-unchanged** if σ′_{−i} = σ_{−i} on K and all its descendants. For each K and type J let

* Û^i_{K,J} = Ê^i_{K,J}(w′_{K,J}) if K is −i-unchanged and carries a certified envelope. The
  envelope is evaluated at the **new** entry weights w′, which follow from σ′ above K;
* otherwise Û^i_{K,J} is computed from K's own nodes, with the interfaces of K's children
  substituted recursively by this same rule.

Let T_i(Û) be i's max–sum over the trunk with the leaf values Û at its child regions.

**Theorem 1 (compositional transaction certificate) — T, E.** Under (G), (H) and (C):

  NC(σ′) ≤ T_0(Û^0) + T_1(Û^1).

**Equality** additionally requires two things:
* every envelope used is tight at its evaluation point;
* closure for each **best responder**, or shared plan variables across the cut.

Without the second, independent regional maximization is an information relaxation. *Correction (next round,
`c5-safe-blueprint-improvement.md` §4.1):* the earlier statement claimed equality from tightness alone. Public-state
hierarchies satisfy both closures.

*Proof.*
1. **Exact decomposition.** Under perfect recall, i's best response at a region boundary depends
   only on the aggregated weights of each entry type, so BR_i(σ′_{−i}) = T_i(B′), with B′ the true
   interfaces under σ′ at w′. This uses closure: −i's changed infosets lie inside regions, so σ′ is
   a well-defined behavioural strategy region by region. Induct over ℛ.
2. **Monotonicity.** T_i is a max of sums with nonnegative coefficients, so it is monotone in leaf
   values.
3. **Validity of each leaf.** Recomputed leaves are exact (or upper bounds, inductively). Envelope
   leaves are upper bounds at every w by sublinearity, because B depends only on −i's unchanged
   policy.
4. Sum over i; NashConv = BR_0 + BR_1 in a zero-sum game. ∎

*E.*
* With exact interfaces, the trunk pass equals full-game NashConv to 4.4e‑16 on 300 random
  games and profiles.
* **Joint replacement** (prefix alone +0.086, continuation alone +0.195, joint −0.065): certified
  bounds +0.087, +0.195 and **−0.063**. The joint transaction is accepted at budget ΔNC ≤ 0.
  Certifying it traversed 7 of 15 decision nodes: the trunk, K1's own rows, and stored envelopes
  for both K2 regions.

**Cost — T.** Certification:
* traverses the trunk and the **own nodes** of every region in which −i's policy changed;
* evaluates an envelope, in O(#types × #points), for every −i-unchanged region whose entry weights
  changed;
* touches nothing else.

Unchanged descendants of changed regions are **not traversed** (nested repair). The lower bound of
`c5-procedural-spd.md` Theorem 4 still applies: every region whose policy changed must be read.

**Transactions and speculative states (1b) — T.** The theorem certifies the *final* σ′ directly.
Intermediate profiles (prefix only, continuation only) are never evaluated or deployed, and may
violate any budget.

**Layered telescoping versus the transaction certificate — T.**
* The identity BR(σ′) − BR(σ) = Σ_k [BR(σ^(k)) − BR(σ^(k−1))] is exact, and single-layer S_pd terms
  are exact (`c5-frontier-certificates.md`).
* But evaluating layer k re-evaluates everything above layer k, at new entry weights. The
  telescoped sum therefore costs **at least** the transaction certificate's traversal.
* So telescoping is a mathematical identity, not a computational saving. Its only use is
  teacher-relative (incremental) certification.

### 1c. Compositionality

**Theorem 2 (additive composition) — T, E.**
* Let Ê exceed the true interface by δ_{K,J} ≥ 0 at its evaluation point. Then the root excess
  satisfies E_i ≤ max_x Σ_{K,J} x(J)·δ_{K,J}, the maximum over i's pure plans x.
* If δ_{K,J} ≤ η_K·mass(w′_{K,J}), then E_i ≤ Σ_{levels ℓ} max_{K at ℓ} η_K ≤ L·η_max, where L
  is the number of nesting levels with envelope leaves.

*Proof.* T_i is 1-Lipschitz in leaf values along plans. For a fixed plan, the counterfactual masses
of the entry types reached at one nesting level sum to at most the probability of reaching that
level, which is ≤ 1. ∎

* **Additive, with no multiplicative or depth amplification.** It depends on the number of
  *levels* a single plan crosses, not on the number of changed regions: regions on different plans
  are combined by max.
* *E:* max excess / (mass × (δ_K1 + δ_K2)) = **1.000**. The bound is tight.

**Minimal counterexamples for omitted assumptions (E or T).**

| Omitted | What breaks | Witness |
|---|---|---|
| (a) −i unchanged before reusing an envelope | soundness | 554/2000 random instances underestimate |
| (d) evaluate at the **new** entry weights | soundness | a stale value at old weights underestimates in 986/2000 |
| interfaces are best-response values, not selected-equilibrium values | soundness | part 1 Game D (zero-range selection) |
| closure for the changed player | well-definedness (one infoset, two policies) | any region cut through an infoset of the changed player |
| closure for the best responder | tightness only: decoupled choices give the best responder more information, so T is still an upper bound | — |
| both players' interfaces present | NashConv needs both BR_0 and BR_1; own-side values bound neither | — |

## 2. Iterative deepening, selective reductions, re-search

### 2a. Balanced iterative deepening (minimal specification)

**State at depth d.**
* The deployed σ_d, with certified bound C_d.
* The hierarchy, with expanded set E_d and frontier F_d.
* Interfaces with **provenance** for every frontier region:
  * *exact*: traversed under the current policy;
  * *envelope*: certified earlier, with −i's policy unchanged since;
  * *trivial cap*: U·mass. Sound and loose.
* The optimizer state on E_d.

**Step d → d+1.**
1. Expand frontier regions. Their own nodes become explicit; their children become frontier
   regions with trivial or inherited interfaces.
2. Re-solve the expanded game with R-PDCFR+. The frontier *values* the solver uses are
   **estimates** (for example network values), not interfaces.
3. Compute C_{d+1} = T_0 + T_1 by Theorem 1 for the new σ_{d+1}.
4. **Accept** if C_{d+1} ≤ C_d (or ≤ target); otherwise keep σ_d.

**What survives the depth change.**

| Item | Survives as | Why |
|---|---|---|
| σ_d with C_d | **deployable fallback** (anytime) | its certificate does not depend on later work |
| envelopes of regions with −i's policy unchanged | **certificates**, at any new entry weights | sublinearity (Theorem 1) |
| interfaces of re-solved regions | **invalid** | −i changed |
| regrets and accumulators of E_d | **warm start** (finite carried-state term; unified Theorem 1.1) | they were computed with depth-d frontier values |
| averages | restart, or transfer under C5 §6.3 (R1)–(R3) | rule (C) |
| the previous solution | **warm start**, not a certificate of the new game | its new interfaces are not computed |

**Monotonicity — T, E.**
* For a *fixed* profile, replacing a trivial cap by any tighter sound interface cannot increase T.
  *E:* depth 0 gives 1.821, depth 1 gives 1.504, depth 2 gives 0.561, which is exact.
* The **accepted** bound is non-increasing by the acceptance rule.
* **Internal estimates** (frontier values, the solver's values) carry no monotonicity: odd/even
  effects are allowed.

### 2b. Unbalanced deepening: three distinct reasons to expand

For region K, define:
* the **sensitivity** s_K ∈ [0, mass]: whether K's interface lies on an argmax plan of the parent
  max–sum;
* the **margin** μ_K: the largest per-mass excess K's interface can carry with T unchanged;
* the **looseness** λ_K = Û_K − L_K, where L_K is a lower bound on the interface (the value of any
  fixed plan, for example the certification best-response plan, which gives a linear lower bound).

| Reason | Condition | Nature | Action |
|---|---|---|---|
| **1. invalid** | provenance violated: −i changed inside K, a weight is outside the validity domain (kind (iii)), or a stale value | **correctness** | recompute (expand or re-traverse); mandatory |
| **2. too loose** | T > target, s_K > 0, and λ_K > μ_K | **certification** | expand K. Only these regions can lower T |
| **3. resource** | valid, and T ≤ target | **allocation** | optional; priority by expected strategic improvement per unit cost (`c5-information-allocation.md`) |

**Selective sufficiency — WITHDRAWN** (`c5-safe-blueprint-improvement.md` §4.2). The static rule "expand every region
with λ_K > μ_K" is not exact in 76/400 random trunks:
* ties;
* regions that become relevant after another is tightened;
* margins that move jointly.

Two further corrections:
* The priority s_K·λ_K counted mass twice; use λ_K.
* The **replacement** is the iterative argmax-plan rule: repeatedly expand the loose regions on a maximizing plan of
  T(Û). It is exact in 400/400.
* *E:* in 400 random instances, 52% of the K2 regions carry a positive R-side margin (median 0.33
  per unit mass). A reduced search there costs nothing in certification.

### 2c. Generalized late-move reductions

**Rule (R, sound by Theorem 1).**
1. Search a selected region K at **reduced depth**. Its interface is a cap: trivial caps at its own
   reduced frontier, or envelopes.
2. Compute T for the complete transaction.
3. **Re-search trigger (fail-high analogue), corrected:** after every tightening, re-search K at full depth iff:
   * T > target;
   * K lies on the **current** maximizing plan of T(Û);
   * λ_K > 0.

   This is the argmax-plan rule of `c5-safe-blueprint-improvement.md` §4.2. The earlier static form missed ties and
   late relevance.
4. Accept only the complete certified transaction.

**Special cases.**
* **Deterrence actions.** A deterred region is off the rival's on-policy path, but whether it is
  *relevant* depends on cap versus margin. If the reduced cap exceeds the rival's alternative,
  then s_K > 0 and the trigger fires. Deterrence is handled by certificates, not by probabilities.
* **Zero-reach branches.**
  * For the rival's best response, zero own-entry weight means zero contribution: no expansion is
    needed.
  * For the zero-reach player's *own* best response, the branch enters with the rival's weights,
    and sensitivity decides.
  * Neither case is treated by probability alone.
* **Actions that become important after an upstream change.** Entry weights change, so envelopes
  are re-evaluated at w′ and margins are recomputed in the same trunk pass. The trigger fires
  automatically. There is no separate "importance" bookkeeping.

## 3. Convergence

**Four separate notions.**
1. The local optimizer (R-PDCFR+ certificate on the expanded game).
2. The expanded game (the expansion set).
3. The deployed strategy (the certified bound).
4. The neural approximation (realizability; `c5-learning-controller.md`).

**Theorem 3 (relevance-fair anytime convergence) — WITHDRAWN as stated.**
* Fairness over *accepted* transactions is vacuous when every proposal is rejected. *Counterexample:* the
  single-valued Leduc generator proposes the same rejected candidate forever (`c5-safe-blueprint-improvement.md`
  §4.3).
* The replacement is the baseline Theorem B there (T) and Conjecture R (J).

The original statement is kept below for the record. Assume:
* (A) a finite game, with a hierarchy refining to terminals, and permanent expansions;
* (B) on each expanded game, with unexpanded regions held at their fixed policies (their exact
  fixed-policy values are linear in w and serve as leaf payoffs), the R-PDCFR+ certificate → 0;
* (C) **fairness:** every region with s_K·λ_K > 0 at infinitely many accepted transactions is
  eventually expanded, where λ_K is measured against the fixed-policy value, so that it covers
  both cap looseness and internal exploitability;
* (D) deployment changes only through certified transactions.

Then the certified deployed bound → 0. Every region that remains unexpanded forever has, in the
limit, s_K = 0 (strictly within margin) or λ_K = 0.

*Proof sketch.*
1. Finitely many regions with permanent expansions: the expansion set stabilizes at E*.
2. On E*, the solver converges to an equilibrium σ* of the restricted game.
3. If the full-game NashConv of σ* were positive, some player would have a profitable deviation,
   and it must lie in an unexpanded region on its best-response plan. That gives s·λ > 0
   infinitely often, so (C) would expand the region, contradicting stability.
4. With all remaining regions at s·λ = 0, the bound equals the exact value, which → 0 by (B). ∎

**What the theorem buys.** It does not require expanding strategically irrelevant branches:
regions strictly within their margins in the limit (dominated or deterred with slack) stay
unexpanded.

**Safe stagnation without fairness — T, E.** Without (C), for example expanding only for reason 1,
the certified bound can stay positive forever while every accepted transaction is safe.
* *E (static):* for the same profile, trivial caps certify 1.821 against the exact 0.561. Without
  expansion the certificate cannot reach the exact value.
* The dynamic version (optimization without fairness) is fixture spec F47; it has not been run. **Safety is not
convergence; fairness (reason 2) is the missing assumption.**

**Persistent slack.** If a margin is exactly 0 at the limit (ties) and the cap is loose, then
s·λ > 0 and fairness forces expansion. That is a correct use of computation, not a failure.

## 4. Perfect-information reduction

With singleton private ranges, every entry type is a single history.

* **Interfaces become scalars.**
  * B^0_K(w) = w·U_K, where U_K is player 0's best-response value against player 1's fixed policy
    in K: an **upper** bound on minimax(K).
  * B^1_K(w) = −w·L_K, where L_K is the value player 0's fixed policy guarantees: a **lower**
    bound.
  * The certificate is the **interval** [L_K, U_K] ∋ minimax(K), and K's NashConv contribution is
    U_K − L_K.
* **The trunk pass is negamax on intervals.** At max nodes, U = max over children and L = L of the
  chosen child; symmetrically at min nodes.

| Search concept | In this framework |
|---|---|
| negamax value | a zero-width interval (L = U) at optimal policies |
| alpha-beta bounds | interfaces; a cutoff is **zero sensitivity**. *E:* alpha-beta's pruned nodes given trivial intervals [−1, 1] still certify the root exactly (\|L − mm\| = \|U − mm\| = 0 on 200 depth-8 trees). *Qualified next round:* this needs exact terminal values; the certificate is ex ante at the root only (root-unexploitable, not subgame-perfect); heuristic bounds are not value bounds. See `c5-safe-blueprint-improvement.md` §4.4 |
| iterative deepening | the depth step of §2a. Heuristic evaluations are estimates, not intervals; ID's value is ordering and warm start |
| PVS null-window search | a check that s_child = 0 (U_child ≤ α); **fail-high = the re-search trigger** |
| late-move reductions | reduced-depth interfaces justified iff within margin (§2c) |
| transposition table | stored interfaces. In perfect information they are path-independent scalars (Markov); in imperfect information they become **range-indexed sublinear envelopes**, valid while the stored policy is unchanged |

**Semantics versus efficiency — T and E.**
* The framework recovers minimax **semantics** exactly: sound intervals and exact certification of
  optimal play.
* It does **not** by itself recover alpha-beta's **efficiency**. The minimal tree needs good move
  ordering, which the certificate does not supply. It says which nodes are unnecessary *given*
  the policies.
* *E:* 106–110 of 256 leaves visited with unordered random trees.

**Generic skeleton (R).** One depth-first traversal over public regions, with two message types:
* **downward:** entry weights, a vector over private states (a scalar in perfect information);
* **upward:** both players' typed best-response interfaces (sublinear envelopes; an interval in
  perfect information) and own-side values.

Acceptance happens at the root by Theorem 1.

## 5. Central question

*Can a sound depth-first imperfect-information search arise from compositional certificates?*

**Yes, for the certification layer (T).** Theorem 1 gives a sound global NashConv bound for an
arbitrary transaction from one parent traversal, the changed regions' own nodes, and stored
envelopes. Iterative deepening (§2a), unbalanced expansion (§2b), LMR with a re-search trigger
(§2c) and fairness-based convergence (§3) follow as rules about which interfaces to recompute. In
perfect information it reduces to interval negamax, with alpha-beta cutoffs as zero sensitivity.

**What is not yet established.**
* (i) Efficiency: ordering and allocation remain heuristic (`c5-information-allocation.md`).
* (ii) Certified interfaces for *neural* frontier policies without traversal (C6's open problem).
  Trivial caps and stored envelopes are sound but may be loose.
* (iii) Whether the native Kuhn failures are fixed by Theorem 1 transactions. Not tested.

## 6. Fixtures for `claude/native-adversarial` (specifications)

* **F41 (decomposition exactness).** Nested game N, random games and profiles. Assert
  T_0 + T_1 = NashConv to 1e‑12.
* **F42 (joint transaction).** Pin `c5_transaction.py` seed 3. Assert:
  * prefix alone and continuation alone worsen NC, and the joint change improves it;
  * the certified joint bound ≤ 0;
  * certification traverses only the trunk and K1.
* **F43 (omitted assumptions).** Assert underestimation counts > 0 for (a) an envelope after an
  internal change and (d) a stale value at old weights.
* **F44 (additive composition).** Assert excess ≤ mass·Σ δ, and equality in some instance.
* **F45 (deepening monotone and margins).** Assert depth-0 ≥ depth-1 ≥ depth-2 = exact for a fixed
  profile, and that positive-margin regions exist.
* **F46 (perfect-information reduction).** Alpha-beta pruned nodes at trivial intervals give an
  exact root interval.
* **F47 (safe stagnation).** Trivial caps without fairness: the certified bound is constant while
  the profile is optimized.
* **F48 (closure).** A region cut through a best-responder infoset: the decoupled T is ≥ the exact
  value (sound, loose). A region cut through a changed-player infoset: the independent re-solve is
  not a behavioural strategy (pinned failure).

## 7. Status

| Result | Label |
|---|---|
| Theorem 1 (compositional transaction certificate) | T, E |
| Boundary-object classification; closure only needed for the changed player | T |
| Theorem 2 (additive composition; depth-linear in levels, no amplification) | T, E (tight) |
| Omitted-assumption counterexamples | E, T |
| Layered telescoping is no computational saving | T |
| Iterative deepening specification; survival table; monotone accepted bound | T, E |
| Reasons 1, 2, 3; LMR rule | T, R, E |
| Selective sufficiency (static); Theorem 3 as stated | **withdrawn** → argmax-plan rule, Theorem B (next round) |
| Theorem 3 (relevance-fair convergence); safe stagnation without fairness | T (sketch), E |
| Perfect-information reduction (interval negamax; cutoffs = zero sensitivity) | T, E |
| Efficiency of ordering and allocation | open (heuristic) |
| Native Kuhn repair by transactions | not tested |
