<!-- SPDX-License-Identifier: BSL-1.0 -->
# Sound frontier certificates and globally safe re-solving

This note is on #95 (Track 3). Coordination:
* C6 (ChatGPT) owns transport, invalidation and repair policy;
* #115 (native envelope integration) owns the procedural implementation.

This note supplies the audit, the interface contract and exact examples.

**Labels.** T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executable:** `research/c_series/c5/c5_spd_audit.py` (about 10 s). Output is in
`c5_spd_audit_out.txt`.

**Trigger: the native Kuhn findings.**
* Full-depth PDCFR+ improves all four frozen policies.
* Every depth-1 variant worsens direct deployment.
* Exact-payoff frontier controls do not help.
* Resolve-mode local checks pass while global exploitability reaches about 84/42 mBB (KP3/KP13).

## 3a. Audit of S_pd

**Exact remainder bound (why the coupling bonus dominates the higher-order terms) — T.**
* The performance-difference identity with candidate reach above h and teacher continuation below
  is exact:

    u_R(σ′, τ) − u_R(σ, τ) = Σ_h π_c π^τ(h) · π_P^{σ′}(h) · ⟨v_R^{σ,τ}(h, ·), Δ(I_h)⟩.

* Write π_P^{σ′}(h) = π_P^σ(h) + δ(h). The first-order term uses π_P^σ.
* **All** higher-order products sit in δ(h), which telescopes along P's unique path (perfect
  recall):

    δ(h) = Σ_k [Π_{j<k} σ(a_j)]·(σ′(a_k) − σ(a_k))·[Π_{j>k} σ′(a_j)],

  so |δ(h)| ≤ Σ_k π_P^σ(h_k)·|σ′(a_k|I_k) − σ(a_k|I_k)| ≤ Σ_{P-ancestors h′} π_P^σ(h′)·TV_{I(h′)} = dec(h).
  This uses Π_{j>k} σ′ ≤ 1 and a single-action difference ≤ TV.
* |⟨v_R(h, ·), Δ(I)⟩| ≤ (max_a v − min_a v)·TV_I ≤ span(h)·TV_I, because Σ_a Δ(a) = 0.
* The remainder is therefore ≤ Σ_h π_c π^τ span(h) TV_I dec(h) = the coupling term, **exactly**.
  No term is omitted.
* The argument holds at boundary policies (zero factors are allowed; there is no division), at
  tiny weights, with several changed actions per row (TV is the max over action sets), and for
  rival infosets spanning several histories (the bound is per history for each pure τ, then
  maximized).

**Augmented single pass = enumeration — E.** The single pass is a rival backward induction over
infosets, with terminal factors π_P^σ + D and node bonuses κ.

| case | n | max \|augmented − enumeration\| | sound (≥ exact ΔBR) |
|---|---|---|---|
| Kuhn (rival infosets with 3 histories) | 150 | 4.4e‑16 | 150/150 |
| Kuhn, boundary and tiny-weight (1e‑12) policies | 150 | 5.6e‑16 | 150/150 |
| W5, nested changed rows | 100 | 3.3e‑16 | 100/100 |
| W5, random teachers with boundary policies | 100 | 5.6e‑16 | 100/100 |

**Theorem (revised) — T, E.**
* S_pd and S_str are each sound. The earlier ordering claim S_pd ≤ S_str is **withdrawn**: S_pd >
  S_str in 3 of 500 cases (boundary or random teachers). Use min(S_pd, S_str).
* **Single-layer exactness (new) — T, E.** If no changed P row lies below another changed P row
  on any path, all dec(h) are 0 at changed rows, the coupling term vanishes, and the first-order
  term is the exact difference. Then S_pd = exact ΔBR.
  * *E (Kuhn seat 0):* layer-1 only, gap ≤ 4.4e‑16. Layer-2 only, ≤ 3.3e‑16. Both layers, up to
    1.785.

**Cheap incremental screen — T, E.** The screen of `c5-procedural-spd.md` uses S_str-type
per-row increments π_c π_P^σ span TV with teacher reach, propagated through cached gaps. It is
sound for arbitrary nested changes **without** coupling terms, because S_str's decoupling argument
needs none.
* *E:* sound in 90/90 nested global changes up to TV 1.
* The ledger's statement of the screen is accordingly "S_str-type (decoupling)", not "first-order
  S_pd".

## 3b. Frontier certificate contract

**Three kinds of region certificate — T.**

| Kind | Object | Valid after what changes? |
|---|---|---|
| **(i) fixed-policy** | rival best-response value V_K(w) of region K under a **fixed** continuation, as a function of upstream entry weights w | any upstream change (w moves). It is sublinear in w (followups §3), so a compact envelope is valid for all w. Invalid after any internal change |
| **(ii) range-dependent equilibrium value** | v_K(x_0, x_1) of a re-solve at given ranges | **none** as a certificate of deployment: typed values of a *selected* equilibrium are discontinuous (C5 class (c)), and the deployed continuation is whatever was selected. Useful only as a teacher value |
| **(iii) re-solve-valid (constraint) certificate** | caps U_J per rival entry infoset, **imposed as constraints** on any re-solve (the S5b gadget) | any internal re-solve that satisfies the constraints, at any upstream range in the declared validity domain |

**Minimum interface a frontier region must expose — R, with soundness requirements T.**
1. **Rival upper bounds.** Typed rival best-response caps per rival entry infoset, in
   counterfactual units. Either:
   * kind (i): sublinear envelope points {(w_k, V_k)}, including per-private-state caps; or
   * kind (iii): the constraint caps U_J together with a proof the current continuation meets them.
2. **Own-side unnormalized typed CFVs** at the entry, for the solver's trunk updates (CFR-D values).
   They must be the values the accumulation will pair with (rule (C)).
3. **Validity domain.** The set of upstream entry ranges on which items 1–2 hold: all ranges for
   kind (i) envelopes; the feasibility domain of the constrained re-solve for kind (iii).
4. **Dependence on upstream policies.** Only through entry ranges (degree-1, Lipschitz;
   followups Proposition 2.6), **provided the internal policy is fixed**. A re-solve must declare
   the ranges it was solved at.
5. **Decoupling mass,** for simultaneous changes in ancestor and descendant regions:
   M_K = max_τ Σ_{h∈K} π_c π^τ π_P^σ(h | entry) span(h) TV(h) per entry type, for the region's
   *internal* candidate changes.
   * The parent adds M_K × (entry weight) as a leaf bump. By S_str's decoupling argument this is
     sound for ancestor and descendant changes at the same time, with **no coupling term needed**.
   * S_pd's tighter first-order terms remain usable *within* a region where changes are
     single-layer.
6. **Entry margins** are computed by the **parent** (one trunk pass), not by the region.

**Not certificates.** Neural value predictions, empirical error intervals, and equilibrium values
of a selection (kind (ii)) used as caps.

**Compact envelopes over private ranges — T.** For kind (i), the sublinear envelope (per-state caps
plus certification points) is sound for all ranges and needs O(#private states × #points)
storage. No continuation enumeration is needed after the certification pass.
* *Usefulness:* exact at the certification ranges; degrades toward per-state caps as ranges move
  away, or as states drop to zero mass (followups §3.2: 327/400 acceptances against 0/400 with
  per-state caps).
* For re-solving regions an envelope is **not** valid. Kind (iii) constraints are needed.

## 3c. Joint policy improvement

**Exact example (E).** P has a private type. Prefix rows A_X (Check/Bet); after Bet the rival
calls or folds; then continuation rows B_X; then a rival guess.

| change | NC | exact ΔBR | S_pd | S_str |
|---|---|---|---|---|
| teacher | 1.579 | — | — | — |
| prefix only | 1.630 (**worse**) | +0.051 | +0.051 | +1.678 |
| continuation only | 1.632 (**worse**) | +0.053 | +0.053 | +0.535 |
| joint | 1.275 (**better**) | −0.304 | **+0.540** | +2.214 |
| prefix, then **repaired** continuation (re-solved continuation only) | **1.153** | −0.426 | telescoped: +0.051 − 0.477 = **−0.426 (exact)** | — |

**Consequences.**
1. **Region-by-region acceptance must reject a jointly improving change (T, from the example).**
   Each part alone worsens exploitability.
2. **S_pd cannot certify the joint candidate directly when changes lie on the same path.** The
   coupling term (+0.540) exceeds the improvement.
3. **Layered telescoping is exact (T).** Order the changes top-down: prefix layer, then
   continuation layer re-based on the new prefix. Each step is single-layer, so S_pd is exact, and
   the sum telescopes to the exact ΔBR.
4. **Acceptance rule (R; sound).** Treat a coordinated change as a **transaction**:
   * intermediate states (the prefix alone) are speculative and never deployed;
   * certify the final composed candidate, by the layered telescoped certificate or the exact
     best response;
   * accept or reject the whole transaction.
5. **Nested repair recovers more than the random joint candidate** (NC 1.153 vs 1.275). It
   re-solves only the continuation region given the new prefix: no full-depth solve. This is the
   **deepening transaction**: change a prefix, then re-search the affected subtree, then certify
   the composite.

**Relation to iterative deepening, selective reductions and re-search.**
* A depth-d iteration proposes a prefix change. Deeper re-search repairs the continuations it
  exposes. Acceptance happens only at the end of the transaction.
* **Selective reductions** (not re-searching some continuations) are sound only if those regions
  keep kind (i) or (iii) certificates valid at the new entry ranges. That is the validity-domain
  check of the contract.

**Reading of the native Kuhn results (C, interpretation).** Resolve-mode local checks certify
*single-region* properties (local gap at given ranges). They omit:
1. the rival's **trunk alternatives**: entry margins, i.e. incentives outside the region;
2. **cross-region coupling**: simultaneous prefix and continuation changes.

That explains local-pass/global-fail. It also explains why exact-payoff frontier controls do not
help: the missing constraint is global incentive preservation, not frontier value accuracy (part
1 Game D; S5b gadget).

**R.** A sound global check is the parent's max–sum with:
* region bumps (kind (i) envelopes or kind (iii) caps, plus decoupling masses);
* trunk margins.

That is one trunk pass per transaction.

## Fixtures for `claude/native-adversarial` (specifications)

* **F35 (augmented = enumeration).** The four case families above. Assert 1e‑12 agreement and
  soundness.
* **F36 (ordering counterexample).** Assert ≥ 1 case with S_pd > S_str among boundary or random
  teachers. Assert min(S_pd, S_str) ≥ exact ΔBR always.
* **F37 (single-layer exactness).** On Kuhn seat 0, assert S_pd = exact ΔBR (to 1e‑12) for
  single-layer changes, and S_pd − exact > 0.5 for some two-layer change.
* **F38 (joint improvement).** Pin the instance from `c5_spd_audit.py` (seed 5, trial 356). Assert:
  * each part alone worsens NC and the joint change improves it;
  * S_pd(joint) > 0;
  * the layered telescoped certificate equals exact ΔBR;
  * the nested repair beats the joint candidate.

## Status

| Result | Label |
|---|---|
| Exact remainder bound; coupling dominates all higher-order terms | T |
| Augmented single pass = enumeration (boundary, tiny, nested, multi-history) | T, E |
| S_pd ≤ S_str | **withdrawn** (E counterexamples); use min |
| Single-layer exactness of S_pd | T, E |
| Screen sound via decoupling (no coupling term needed) | T, E |
| Three certificate kinds; minimum region interface; envelopes valid only for fixed policies | T, R |
| Joint-improvement example; region-wise acceptance rejects it; layered telescoping exact; transactional acceptance; nested repair | E, T, R |
| Native Kuhn local-pass/global-fail explained by omitted trunk incentives | C |
