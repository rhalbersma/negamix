# G4 — Certificate-aware interface reuse and closure under exact #88

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Fixture G4 of the selective-search roadmap (#124), stacked on G1 (#126), G2 (#127) and G3 (#129). Exact
leaves and exact certification on KP13, LP3 and LD4. LD4 uses the #128 rules (`research/ld4-calibration` at
`970bc35`, `training/ld4_reference.py`). Only its game definition is reused here; it is reimplemented for the C5
engine and checked against #128 (512 infosets and 1,021 sequences per seat, 4,080 terminals, value 0.0625, LP NC 0).
LD4's neural Phase A result plays no role in this note.

**Not in scope.** Neural caps (C6), training, new optimizers, S11, and G6–G10. #88 and calibration are unchanged.

**Executable.** `research/c_series/g4/g4_interface_reuse.py`, with LD4 in `ld4_game.py`. Output is in `g4_out.txt`
and takes about 66 s.

**Labels.**
* T theorem; C conditional; E exact fixture; H heuristic; R recommendation.
* Theoretical guarantees (§2) are reported separately from the empirical results (§4–§5).

## 1. Objects and cuts

**Cuts.**
* KP13: A = publics `''` and `'c'`; B = A plus `'b'`.
* LP3: A = preflop; B = A plus board rank 0; C = B plus board rank 1 (nested).
* LD4: by bid depth. A = no bids; B = fewer than 2 bids; C = fewer than 3 bids (nested).
* Trunk infoset counts per seat: KP13 13/13 and 13/26; LP3 9, 54 and 99; LD4 4/0, 4/32 and 116/32.

**Cap representations for a boundary type J of seat i.** Each is computed against the rival's continuation
behaviour below J.

| name | definition | units |
|---|---|---|
| scalar | U_J = B_J at the entry ranges where it was computed | counterfactual value |
| floor | scalar + ε, with ε = 10⁻³·max_J M_J (a positive width floor) | cf |
| rescaled | scalar × (new cf mass of J / old cf mass of J) | cf |
| typed | Σ_o m′_o(J)·t_J(o), where t_J(o) is the best-response value per unit mass against rival private type o | cf |
| witness | the old best-response plan below J, evaluated at the new state | cf (lower bound) |

Notes on the typed representation:
* t_J(o) is read from a structural probe in which every rival row outside the boundary subtrees is uniform. Every
  structurally possible rival type therefore reaches J.
* Rival rows inside the subtrees keep the continuation.
* m′_o(J) is the new cf mass of type o at J.

## 2. Theoretical guarantees

**Theorem G4-T1 (typed caps are range-free).**

*Conditions.*
* Fix the cut and the rival's behaviour inside the subtrees below seat i's boundary types.
* Assume each pair (J, rival private type o) indexes a single history. This holds in KP13, LP3 and LD4, where chance
  acts only before the first decision and on public boards.

*Claim.* For every rival entry range r′,

  B_J(r′) = max_π Σ_o m′_o v_o(π) ≤ Σ_o m′_o max_π v_o(π) = Σ_o m′_o t_J(o).

*Consequences.*
* Equality holds if one plan is a best response for every type with positive mass.
* Every type with m′_o = 0 contributes exactly 0. A boundary type with zero rival mass therefore gets a cap of exactly
  0, structurally, and no width floor is involved.

*Proof.* Sublinearity of the max, plus positive homogeneity in the mass. ∎

*When the single-history condition fails* (several histories per (J, o), e.g. hidden chance below the trunk), the
same argument holds with types refined to rival-observable histories. This is labelled C.

**Corollary G4-T2 (what invalidates which cap).**
* *Scalar caps* are exact only at the ranges where they were computed. A range change can push B above them; a zero
  scalar cap is not a bound once the rival mass becomes positive.
* *Typed caps* are invalidated only by a change of the rival's behaviour inside the subtree (continuation
  replacement) or by a change of the cut. Repair costs one bottom-up pass per affected boundary type.
* *Witness values* are lower bounds on B under any change, because the old plan is a feasible plan.

**Proposition G4-T3 (exact contraction by composition).**
* When a trunk shrinks (B → A), the rows of B \ A move into the continuation with their current trunk policy.
* The caps of the new boundary types equal the trunk best response over B \ A, with B's boundary caps as leaves.
* With exact leaf caps the composition is exact. With upper-bounding leaf caps it is an upper bound.

**Proposition G4-T4 (closure).**
* A region's interface depends only on rows inside the region. The interface here is seat i's typed best-response
  values at its entry types.
* If the region is closed under information sets (every infoset meeting the region lies in it), freezing the region
  freezes its interface, whatever happens elsewhere.
* A region that is closed as a public subtree but not under information sets gives no such guarantee (F110).

**Carried over from G2 (T), restated for the table.**
* Every certificate is valid for any continuation and any per-round cut.
* A continuing clock gives a whole-history ledger with no transport term.
* A reset with fictitious weight λW_τ gives a concatenated ledger.
* The deployed average has a convexity transport.

## 3. Dependency and invalidation table

Status after each change:
* V = still valid (as a bound, a certificate term, or a feasible object);
* H = useful only as a heuristic (ordering, initialization);
* R = requires repair (with its cost).

The trunk is the region above the cut; "inside" means inside the subtrees below a seat's boundary types.

| object | depends on | entry-range change (incl. zero/tiny reach) | continuation replacement | nested expansion | contraction | straddling (non-closed region) |
|---|---|---|---|---|---|---|
| **typed continuation caps** | cut; rival behaviour inside the subtrees | **V** (T1; E: 0 violations) | **R**: one pass (E: up to 19 violations) | V for types that stay on the boundary; new types R (one pass) | **V** via composition (T3; E: exact) | R: rival rows straddle the region |
| scalar caps | as typed, plus entry ranges | **R** (E: violated on 60–100% of types) | R | R | R | R |
| floor caps (positive width floor) | as scalar | H: covers tiny reach only (E: 0 violations at 10⁻⁶ reach, 30–92% at real changes) | R | R | R | R |
| mass-rescaled scalar caps | as scalar | H (E: violated on 30–100% of types) | R | R | R | R |
| best-response witnesses | the plan only | **V** as lower bounds (E: 0 above exact) | V as lower bounds | V on retained types | V | V as lower bounds |
| feasible continuation strategies | none (any continuation is feasible) | V | V (G1 holds for any continuation) | V on rows still in the continuation; rows entering the trunk H (seed) | V (moved rows keep their policy) | V |
| entry ranges | trunk policy, chance | recomputed every round (trunk pass) | unchanged | recomputed | recomputed | — |
| action sets and frontier structure | cut | unchanged | unchanged | R: new boundary set, one pass | R: one pass | — |
| information-set closure | cut ∩ infoset partition | unchanged | unchanged | must be re-checked for the new cut (F110) | as expansion | interface **not** preserved (E: drift 0.35–0.87) |
| regret and prediction state (Q, Z) | clock, frontier semantics | V | trunk V; inner H | clock restart by default; continuing clock C (Theorem A cost) | as expansion | — |
| continuation solver state | rival trunk policy, cut | H | H | policy transport H (E: neutral to slightly negative); inner state with a continuing inner clock H, harmful on KP13 | — | — |
| historical averages and ledgers | clock rule, cut history | V | V | V via G2 (continuing: whole history; reset: concatenated with λ) | V via G2 | — |
| accepted bound and certified incumbent | the averages it certifies | V (anytime, X5) | V | V | V | V |

**Reading the table.**
* Only typed caps, witnesses, feasible strategies, ledgers and the certified incumbent survive range changes as
  guarantees.
* Everything tied to the optimizer's internal state is at best heuristic across a frontier change.

## 4. Results (E)

### 4.1 Cap validity under changes

Per configuration, the counts are the number of boundary types where the exact best response exceeds the cap. Typed
caps had **0 violations in every range-change configuration** (entry ranges, tiny reach opened, nested expansion with
a trunk re-solve) on all three games, both seats and all cuts.

| game, cut | change | types (seat 0 / seat 1) | scalar | floor | rescaled | typed |
|---|---|---|---|---|---|---|
| KP13 B | entry ranges | 13 / – | 12 | 12 | 8 | 0 |
| KP13 B | tiny reach | 13 / – | 11 | 0 | 8 | 0 |
| LP3 B | entry ranges | 30 / 60 | 21 / 41 | 20 / 38 | 20 / 37 | 0 / 0 |
| LP3 B | tiny reach | 30 / 60 | 21 / 41 | 0 / 0 | 21 / 32 | 0 / 0 |
| LP3 C | entry ranges | 15 / 30 | 9 / 23 | 9 / 18 | 12 / 19 | 0 / 0 |
| LD4 A | entry ranges | 112 / 32 | 96 / 32 | 73 / 30 | 66 / 32 | 0 / 0 |
| LD4 B | entry ranges | 112 / 224 | 94 / 185 | 71 / 152 | 67 / 153 | 0 / 0 |
| LD4 C | entry ranges | 280 / 224 | 216 / 189 | 85 / 140 | 88 / 141 | 0 / 0 |
| LD4 C | tiny reach | 280 / 224 | 193 / 169 | 0 / 0 | 18 / 9 | 0 / 0 |
| LP3 A→B | expansion + re-solve | 30 / 60 | 19 / 35 | 13 / 31 | 20 / 36 | 0 / 0 |
| LD4 B→C | expansion + re-solve | 280 / 224 | 216 / 188 | 98 / 93 | 99 / 95 | 0 / 0 |

**Continuation replacement** (rival rows inside the subtrees perturbed): typed caps are violated, as T2 predicts.
* LP3 B: 3 / 15.
* LP3 C: 0 / 7.
* LD4: 0–10 per seat and cut.
* KP13 B is vacuous, because no rival decision lies below seat 0's boundary at `'cb'`.

**Witnesses.** Never above the exact best response, in any configuration.

**Typed looseness** (median, per unit mass):
* KP13: 0.15–0.19;
* LP3: 0.05–0.18;
* LD4: 0.000. In LD4, one plan is optimal for all rival types at most boundary types, which is the equality case
  of T1.

### 4.2 Structurally exact zeros

Across all configurations, 741 boundary types had zero new rival mass. At **all 741** both the typed cap and the
exact best response were exactly 0.0 (floating-point equality, not a tolerance).

At the same time, zero-mass types that became positive (LP3: 6 and 3; LD4: 28–216 per seat and cut) violated the
scalar caps, while the typed caps covered them.

### 4.3 Contraction and straddling

**Contraction** (KP13 B→A, LP3 B→A and C→B, LD4 B→A and C→B).
* The composed caps for the new boundary types (13 to 224 per seat) were never below exact.
* The maximum slack was 0.0 (T3).

**Straddling.** The test freezes a region and runs 20 #88 iterations on all other rows. Maximum drift of the stored
typed interface:

| game, prefix | closed public region | non-closed region (one private value of the entry seat) | rival rows inside |
|---|---|---|---|
| KP13 `'c'`, seat 1 | 0.0 | 0.87 | 13 |
| LP3 `'bc'`, seat 0 | 0.0 | 0.55 | 27 |
| LD4 `'0'`, seat 0 | 0.0 | 0.35 | 252 |

### 4.4 Continuation-policy transport across deepening

Setup: the G3 "cold" arm, i.e. the strategic clock restarted at the deepening, continuation re-solved by K = 8 inner
#88 iterations per round. Every round asserts NC ≤ certified bound (0 failures).

Three arms:
* *reinit*, as in G3;
* *policy transport*: inner Z carried over for continuation rows that remain, the trunk's first policy seeded from
  the resolver for rows entering the trunk, inner clock reset;
* *state transport*: policy transport plus inner Q and a continuing inner clock.

| game, deepening | arm | final bound (NC) | work to accepted bound |
|---|---|---|---|
| KP13 A→B, τ = 60/300 | reinit | 1.0e-8 (8.1e-9) | 949k / 1226k / 1821k to 1e-3 / 1e-5 / 1e-7 |
| | policy | 3.9e-8 (1.3e-8) | 1003k / 1354k / 2098k |
| | state | 7.5e-3 (2.8e-3) | – / – / – |
| LP3 A→B, τ = 50/200 | reinit | 0.210 (0.112) | 4991k / 14895k / – to 0.25 / 0.21 / 0.20 |
| | policy | 0.208 (0.124) | 4991k / 15244k / – |
| | state | 0.221 (0.123) | 4991k / – / – |
| LD4 B→C, τ = 40/160 | reinit | 0.156 (0.045) | 3039k / 3039k / 8936k to 0.40 / 0.25 / 0.18 |
| | policy | 0.205 (0.060) | 3039k / 3039k / – |
| | state | 0.180 (0.050) | 3039k / 3039k / – |

## 5. Findings

1. **Typed caps are the reusable interface (T1, E).**
   * They were never violated under any entry-range change, including zero→positive and tiny reach, on three games.
   * They are exactly zero at zero mass.
   * Their only invalidators are continuation replacement and cut changes, which the fixtures confirm.

2. **The G2 zero-mass recommendation is verified (R).**
   * Enforce structurally exact zero CFVs through typed (per-rival-type) caps.
   * A positive width floor is **not** sufficient. It covers 10⁻⁶ reach, but fails on 30–92% of boundary types under
     genuine range changes.
   * Mass rescaling of a scalar cap is also only a heuristic.
   * For conservative neural coverage (C6, not attempted here): the coverage target should be per rival type at
     unit mass, and zero must be structural.

3. **Witnesses are free lower bounds and good ordering signals (V, H).** Together with typed caps they give a
   bracket [witness, typed] on every boundary type at every range, without an oracle call.

4. **Contraction is exact by composition (T3, E).** Expansion needs one pass for the new boundary types only.

5. **Public-tree closure is not enough (T4, E).** Every non-closed region drifted (0.35–0.87), every closed region
   drifted 0.0, confirming F110 on all three games. Reuse decisions must test information-set closure of the cut.

6. **Continuation-policy transport gives no acceleration (E, negative; preserved).**
   * Carrying the inner policy across deepening is neutral on LP3 and slightly worse on KP13 (+6–15% work) and LD4
     (final bound 0.205 vs 0.156; misses 0.18).
   * Carrying the inner regret state with a continuing inner clock is worse still: harmful on KP13 (floors at
     7.5e-3) and worse on LP3 and LD4. This mirrors G3's continuing-clock result.
   * Interpretation: the inner solve's state is fitted to a trunk policy that the restarted strategic clock
     immediately abandons.
   * Default for G5: reinitialize the continuation solver. Treat policy transport as an optional heuristic.

## 6. G4 gate

Correctness criteria, all met:
* typed caps valid under every range change;
* exact structural zeros (741/741);
* witnesses valid;
* contraction exact;
* closed regions preserved;
* every certificate verified each round.

**G4 passes; G5 may proceed.**

Defaults G5 inherits from G4:
* restart the strategic clock when frontier semantics change;
* reuse typed caps and witnesses across range changes;
* repair caps only after continuation replacement or cut change;
* reinitialize the continuation solver.
