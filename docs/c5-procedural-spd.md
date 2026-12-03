<!-- SPDX-License-Identifier: BSL-1.0 -->
# Procedural and incremental S_pd: representation, composition, cost hierarchy

This note is on #95 (Track 3). Coordination:
* procedural integration with C6 (ChatGPT) and #115 (native envelope integration, LP3/LD6);
* the LP3 envelope-reuse negative result (certificate construction can cost more than it saves)
  is the standing caution.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_incremental.py` (about 60 s). Output is in
`c5_incremental_out.txt`.

## 3a. Recursive representation

**Notation.** P is the fitted seat, with teacher σ and candidate σ′ = σ + Δ on P rows. R is the
rival. The base value is u_R(σ, τ).

**Theorem 1 (augmented-game representation) — T.**

  S_pd = max_τ [ Σ_z π_c(z) π^τ(z) (π_P^σ(z) + D(z)) u_R(z) + Σ_h π_c(h) π^τ(h) κ(h) ] − max_τ u_R(σ, τ),

where:
* D(z) = Σ_{k} Δ(a_k|I_k) Π_{j≠k} σ(a_j|I_j), over P's actions on the path to z, is the
  directional derivative of the realization weight (well defined at zeros);
* κ(h) = span(h)·TV_{I(h)}·Σ_{P-ancestors h′} π_P^σ(h′) TV_{I(h′)} ≥ 0 is the coupling bonus.

*Proof.*
* Summing the performance-difference first-order terms over histories equals
  Σ_z π_c π^τ D(z) u_R(z). This is the product rule for π_P^{σ+εΔ}(z) at ε = 0.
* The coupling term is as in constrained Theorem 1.1. ∎

*Consequence.* S_pd is a **rival best response in a modified game**:
* terminal payoffs u_R(z)·(π_P^σ(z) + D(z)) in counterfactual units;
* plus nonnegative node bonuses κ(h).

That is one depth-first pass with:
* **sums** at chance and P nodes;
* **maxima** at rival infosets, aggregated over histories with teacher weights.

**Dependency table — T.**

| Quantity | additive / max | depends on teacher σ | on candidate Δ | on explicit ranges | invalidated by frontier expansion |
|---|---|---|---|---|---|
| π_c, π_P^σ (realization weights) | multiplicative along paths | yes | no | **yes** (they *are* the ranges, counterfactually) | no |
| D(z) | additive over P-ancestors | yes (products of σ) | linear in Δ | through π_P^σ | no |
| κ(h) | additive over histories | span, π_P^σ | TV (bilinear in ancestor and descendant TV) | yes | no |
| rival aggregation at infoset J | **max** over rival actions; sum over h ∈ J with weights | yes | yes, through D and κ | yes (typed rival values) | yes, if J's subtree crosses the frontier |
| frontier leaf value | cap on the augmented rival value of the region | — | the region's own certificate | — | **replaced** |

**Composition across regions — T.**
1. **Nested.** A child region certified with increment δ_K enters the parent pass as a leaf bump.
   By monotonicity of the max–sum (supervision row 12), the parent's S_pd is a sound upper bound.
2. **Sibling regions under a sum node** (chance, or P actions). Increments add *before* the next
   rival max, which is super-additive (followups Proposition 2.3). Either a joint parent pass or
   the budget-allocation theorem (followups Theorem 2.4) is required for independent acceptance.
3. **Sibling regions under a rival action** combine by max (sub-additive). Independent acceptance
   is safe there.
4. **Coupling across regions.** κ couples a region with its P-ancestors in *other* regions only
   through ancestor TV. A region certified with ancestor TV = 0 must be re-checked if an
   ancestor's TV becomes positive. **This is the one cross-region interaction beyond the max–sum.**

**Relation to C6 (no transport policy proposed).**
* The teacher-side quantities, π_c π_P^σ and the rival's continuation values, are exactly the
  rival's **unnormalized typed counterfactual values** at P rows. These are degree-1 in P reach
  and class (b), so they are Lipschitz under range change.
* C6's range transport moves them, with the drift bounds of followups Proposition 2.6.
* C6's selective repair corresponds to re-running the augmented pass on regions whose transported
  certificate fails.
* §3b gives the cost of each re-run.

## 3b. Incremental verification

**Theorem 2 (full evaluation does not pay) — T.**
* A full S_pd evaluation is one traversal of the augmented game: Θ(N) nodes, plus forward-mode D in
  the same pass.
* Exact verification of the candidate (the rival's best response against σ′) is also Θ(N).
* So for a one-off full evaluation S_pd is never cheaper than exact ΔNC, and it is looser. **A
  tighter certificate does not by itself give a faster algorithm.**

**Theorem 3 (incremental cost) — T, E.** Cache the teacher's node values once (Θ(N), amortized
over all candidates against the same teacher). For a candidate differing from σ on a row set C:
* **exact incremental:** O(|∪_{p∈C} subtree(p)| + |∪_{p∈C} path(p)|) node visits. Type weights
  change below each changed row, so the rival's maxima there must be recomputed;
* **screen:** per changed row, the **decoupling (S_str-type)** increment bound π_c π_P^σ(p)·span(p)·TV(p).
  It is sound by Lemma 1's decoupling argument for arbitrary nested changes, with no coupling term
  (`c5-frontier-certificates.md` §3a). It is not a first-order S_pd quantity. Propagate it through the cached trunk gaps by the incremental max–sum. That costs
  O(|C|·depth) and reads no subtree.

*E (T(k), binary public tree with private P types; 20 candidates per row, ε = 1e‑3).* Visits are
nodes touched. "Screen accepts" counts candidates accepted at the screen stage.

| tree | family | full | exact incremental | screen | hierarchy | screen accepts |
|---|---|---|---|---|---|---|
| T(4), 511 nodes | A (one deep row, TV 0.05) | 511 | 25 | 7 | 10 | 18/20 |
| T(6), 8191 nodes | A | 8191 | 25 | 11 | 11 | 20/20 |
| T(8), 131,071 nodes | A (TV 0.3) | 131,071 | 32 | 15 | 17 | 19/20 |
| T(8), 131,071 nodes | A (TV 0.05) | 131,071 | 32 | 15 | **15** | 20/20 |
| T(8), 131,071 nodes | B (all rows, TV 0.002) | 131,071 | 131,071 | 54,612 | **185,683** | 0/20 |
| T(8), 131,071 nodes | B (all rows, TV 0.05) | 131,071 | 131,071 | 54,612 | 185,683 | 0/20 |

* Soundness (screen ≥ exact) held in all 240 candidates.
* **Family A (local changes) pays asymptotically:** O(depth) against O(N), a 10⁴× gain at T(8).
  The gain comes mostly from **caching**, which exact verification shares. The screen adds a
  further factor of about 2.
* **Family B (global changes) cannot pay.** The screen never accepts, because the summed first-order
  bounds exceed ε even at TV 0.002. The hierarchy then costs 1.42× a full pass.

**Theorem 4 (lower bound for global changes) — T.**
* Any sound verifier that may accept must read candidate row p whenever p's worst-case contribution
  (π_c π_P^σ span, with TV ≤ 1) exceeds the remaining slack. Otherwise an adversary sets TV_p = 1
  on the unread row.
* When every row changes (shared NNUE parameters) and the slack is small, this is Ω(#rows) reads.
  No verifier beats a full traversal asymptotically.
* **Sparse parameter changes do not imply sparse policy changes.** Theorem 4 applies to the set of
  rows whose *policy* changed, which for shared parameters is all rows.

**Reuse across fitting steps versus strategic iterates — T.**

| Situation | What can be reused | When it pays |
|---|---|---|
| Fitting steps against a **fixed teacher** | teacher tables computed once; each candidate needs only incremental or screen work | when candidates differ locally (head-specific or region-local parameters, local repair) |
| **Changing strategic iterates** (the teacher moves every round) | essentially nothing: every teacher reach and value changes | only through C6 transport with drift bounds, re-certifying regions whose margins absorb the drift |

## 3c. Cost hierarchy (anytime)

**The stages.**
1. **Screen:** the decoupling row bounds with cached trunk gaps, O(|C|·depth).
2. **S_pd pass**, restricted to dirty subtrees: augmented incremental.
3. **Selective exact:** exact incremental best response on dirty subtrees.
4. **Full exact** best response.

**Theorem 5 (anytime monotonicity) — T.** Keep b* = the minimum of the bounds computed so far.
Each stage's output is a sound upper bound (stages 3 and 4 are exact).
* **Accept** as soon as b* ≤ ε. Later stages can only lower b*, so an acceptance is never
  invalidated under unchanged assumptions (teacher, ranges, caps).
* **Reject** only at an exact stage. Exhausting the verification budget means "retain the previous
  network", not rejection of the candidate's value.
* **Escalation rule.** Skip stage 1 when |C| is a large fraction of the rows (Theorem 4 predicts
  failure).

**Matched-work comparison.** Let p_1 be the screen's acceptance probability.

  E[cost] = c_screen + (1 − p_1)·c_exact-incremental

against c_full for always-exact.
* *E.* Family A: about 15 visits against 131,071. Family B: 185,683 against 131,071 (worse). With
  the escalation rule, B costs the same as full.

**Implications for #115 and C6 (R).**
* Use the augmented-pass representation (Theorem 1) as the procedural certificate in depth-limited
  search.
* Cache the teacher tables per teacher.
* Gate screen use on change locality.
* Expect a gain only for localized updates: local repair, head-specific or region-specific
  parameters, or frontier regions whose own certificates are reused.

**Where S_pd uniquely pays — C.** When exact best response is **unavailable**, i.e. depth-limited
play with frontier regions known only through caps. Then:
* S_pd over the explicit region, with the frontier summarized by certified bumps (composition 1–3),
  is a sound certificate;
* exact ΔNC would require traversing every frontier subtree.

This is the scalable role. Its soundness rests on sound frontier caps, which is C6's open problem.

## Fixtures for `claude/native-adversarial` (specifications)

* **F25 (augmented representation).** On W4, W5 and random small games, assert that S_pd computed
  by the augmented single pass equals S_pd by plan enumeration to 1e‑12.
* **F26 (family A).** T(8), one changed deep row. Assert hierarchy visits < 50 and screen
  soundness.
* **F27 (family B).** T(8), all rows changed by TV 0.002. Assert that the screen never accepts, and
  that hierarchy visits > full visits without the escalation rule and equal full visits with it.

## Status

| Result | Label |
|---|---|
| Theorem 1 (augmented-game representation), dependency table, composition 1–4 | T |
| Theorem 2 (full S_pd not cheaper than exact) | T |
| Theorem 3 (incremental cost) | T, E |
| Theorem 4 (lower bound for global changes) | T, E |
| Theorem 5 (anytime monotone hierarchy) | T |
| S_pd's unique role: frontier-capped certificates | C (needs C6's sound caps) |
