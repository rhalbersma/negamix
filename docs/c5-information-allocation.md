<!-- SPDX-License-Identifier: BSL-1.0 -->
# Information-driven allocation: what surprise and suspense can and cannot certify

This note is on #95 (Track 3). It builds on `docs/c5-search-transactions.md`: interfaces are
sublinear functions of unnormalized entry weights w = m·b (mass m, posterior b).

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_info.py` (< 1 s). Output is in `c5_info_out.txt`.

## 1. Two theorems, and one thing they do not do

Fix a region with a **fixed** continuation (the other player's policy unchanged). Let B(w) be the
rival's typed best-response value, with payoffs |v| ≤ U.

**Theorem 1 (range change) — T, E.**

  |B(m′b′) − B(m b)| ≤ U·(|m′ − m| + m′·‖b′ − b‖_1) ≤ U·(|Δm| + m′·√(2·KL(b′ ‖ b))).

*Proof.* B is U-Lipschitz in ℓ1. Split m′b′ − mb = (m′ − m)b + m′(b′ − b), then apply Pinsker. ∎

*E.* No violation in 3000 random cases.

* The **mass** term and the **posterior** term are separate. A posterior change at tiny mass is
  strategically negligible.
* A pure mass change (same posterior) is invisible to KL but moves B linearly.
* **Conditional-posterior information measures alone cannot bound certificate change.**

**Theorem 2 (value of information of a hidden reveal; suspense bounds it) — T, E.** Suppose a
reveal o ~ p splits a public state into children with posteriors b_o, where Σ p_o b_o = b. The
rival's value of information is

  VOI = Σ_o B(m p_o b_o) − B(m b),

and it satisfies

  0 ≤ VOI ≤ (span/2)·m·Σ_o p_o‖b_o − b‖_1 ≤ U·m·√(2·I),

where I = Σ_o p_o KL(b_o ‖ b) = I(X; O | public state), the **suspense** (expected information
gain).

*Proof.*
1. The lower bound is sublinearity.
2. For the upper bound, let c* maximize ⟨b, v_c⟩ and c_o maximize at b_o. Then
   VOI ≤ Σ_o ⟨m p_o(b_o − b), v_{c_o}⟩ ≤ (span/2)·m·Σ_o p_o‖b_o − b‖_1.
3. Apply Pinsker and Jensen. ∎

*E.* No violation in 3000 cases. Tightness VOI/(U m √(2I)): median 0.11, max 0.76.

**Consequence: a sound correction for coarse frontiers.** A frontier interface computed with the
reveal **hidden** from the rival underestimates the true interface by exactly VOI. Adding
U·m·√(2I) restores soundness without expanding the reveal.

*Qualification (next round, `c5-safe-blueprint-improvement.md` §4.5).* The hidden and revealed games must share:
* action sets;
* later observations (apart from o);
* defender behaviour.

That is, revealing o must only **refine the rival's information**. Counterexamples where this fails, with VOI = 1.0
at I = 0:
* a reveal that unlocks an action;
* a defender continuation that conditions on the reveal.

Structural differences need exact evaluation or a trivial cap.

This is the one place where an information-theoretic quantity is a **certificate term**. It has
three conditions (in addition to the shared structure above):
* a fixed continuation;
* I computed exactly from the chance model and the entry posterior, with chance fully enumerated;
* the reveal being the only hidden structure.

**What information quantities do not do — T.** They cannot certify a **re-solved** region. After a
re-solve the continuation depends on the ranges through equilibrium selection (class (c)), so an
arbitrarily small posterior change can flip the selection, and the interface jumps (part 1 Game
D). Surprise and suspense are **allocation signals** there, not certificates.

## 2. Examples (E)

| Example | Information | Strategic significance | Lesson |
|---|---|---|---|
| **E1** full reveal of 8 equiprobable states with state-independent continuation values | I = 2.08 nats (maximal) | VOI = 0 | large information gain, no strategic value |
| **E2** knife-edge prior (rival indifferent), tiny reveal | I = 8e‑8 … 8e‑2 | VOI = 4e‑4 … 0.4; **VOI/I = 5 … 5000** | VOI scales like √I, so small information can matter disproportionately at knife edges (margin ≈ 0) |
| **E3** rare reveal (prob 0.01) exposing a state with payoff swing 200 | I = 0.007 nats | VOI = 1.00 (bound 11.8) | significance comes from mass × span, not information. A rare reveal can require re-search because of deterrence-scale payoffs |
| **E4** chance node with 64 outcomes; heavy-tailed certificate gaps; 40% of outcomes with positive sensitivity | — | certify the residual ≤ 5% of the initial | the priority sensitivity × gap / cost expands 17 outcomes at cost 162, against 717 for uniform deepening. Every outcome stays **enumerated** (as an interface); only the relevant ones are deepened |

## 3. A generic allocation rule

The rule has no game-specific hyperparameters. For each candidate region K (or reveal), compute:
* s_K: sensitivity from the parent pass (0 if within margin);
* λ_K: certified looseness, i.e. the cap minus a lower bound. For an unexpanded reveal this
  includes U·m·√(2I) (Theorem 2);
* c_K: estimated expansion cost (the branching of the reveal times the region size);
* β_K: an **estimate** of strategic *improvement*, not of certification. Suspense is a reasonable
  default predictor: expected information gain predicts how much a re-solve could change the
  policy.

**Rule.**
1. **Correctness first:** recompute every invalid interface (reason 1).
2. **Certification second:** while T > target, expand the region with the largest s_K·λ_K / c_K
   (reason 2). This is the only step that lowers the certified bound.
3. **Resource last:** while budget remains, expand the region with the largest s_K·β_K / c_K
   (reason 3).

The only tunables are the target (the controller's ε) and the compute budget. Information enters
the certificate only through Theorem 2's correction. Otherwise it is an allocation heuristic.

**Stratego-type reveals (R).**
* Enumerate every compatible piece type exactly (no sampling).
* Give each outcome an interface: an envelope, or a trivial or VOI-corrected cap.
* Deepen only outcomes with s·λ > 0.

A reveal with large branching but small m·span·√I needs one coarse interface, not a deep search of
every type.

## 4. Fixture specifications

* **F49 (range-change bound).** Random sublinear B. Assert Theorem 1, and that the mass term is
  needed: a pure mass change with KL = 0 moves B.
* **F50 (VOI bound).** Assert 0 ≤ VOI ≤ U m √(2I), and the E1–E3 values.
* **F51 (allocation).** The E4 instance (seed 0). Assert the priority rule reaches the target at
  ≤ 25% of uniform cost and that every outcome keeps an interface.

## 5. Status

| Result | Label |
|---|---|
| Theorem 1 (mass plus posterior bound) | T, E |
| Theorem 2 (VOI ≤ U m √(2I); a sound correction for hidden reveals) | T, E (when revealing only refines the rival's information; qualified next round) |
| Information measures cannot certify re-solved regions | T (class (c)) |
| Surprise and suspense as allocation signals; generic priority rule | R, E |
