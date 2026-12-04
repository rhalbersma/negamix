# G2 — Interval caps at depth-limited frontiers: feasibility and usefulness with exact oracle intervals

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Fixture G2 of the selective-search roadmap (#124), stacked on G1 (#126).
* The intervals are **exact-oracle-generated**: they contain the true typed values by construction. They are not
  neural confidence intervals.
* Conservative neural caps remain C6's. No G5–G10, no optimizer change, no training; #88 and calibration
  unchanged.

**Executable:** `research/c_series/g2/g2_interval_caps.py` (scipy/HiGHS LPs). Outputs: `g2_kp13_out.txt` (2 s) and
`g2_lp3_out.txt` (15 s).

**Labels:** T theorem; C conditional; E exact fixture.

## 1. Setup

**Cuts.** Balanced and unbalanced frontiers on KP13 and LP3, as in G1.

**Trunk profiles:**
* **eq** — the LP equilibrium;
* **pert** — 0.8·eq + 0.2·Dirichlet on trunk rows;
* **tiny** — eq with every trunk action given 10⁻⁶. This makes formerly zero-reach types *tiny*-reach.

**Reference.**
* ρ* is the LP-equilibrium continuation.
* B*_J is the exact typed best-response value of seat i's boundary type J against ρ*_{1−i} at the trunk's reach, in
  counterfactual units.
* T_i(·) is seat i's trunk certificate with the given leaves (G1 with D = 0).

**Oracle intervals.**
* v̂_J = B*_J + e_J·u with u ~ U[−1, 1]; the interval is [v̂ − e, v̂ + e], which contains B*. The cap is
  U_J = v̂_J + e_J ∈ [B*, B* + 2e].
* Width schemes:
  * **degree-1**: e_J = η·M_J, where M_J is the |payoff| mass of J's subtree, degree 1 in rival reach;
  * **uniform**: e_J = η·mean(M), a contrast that is not reach-scaled.
  * η ∈ {0.01, 0.1}.

**Re-solve.** An LP over the rival's continuation (sequence form, with the trunk part fixed), with seat i's
best-response duals, subject to caps B_J(ρ_{1−i}) ≤ U_J. Two objectives:
* **min T(U)** — minimize the certificate;
* **min BR** — the gadget objective: minimize seat i's actual best-response value under the caps.

A **slack LP**, min s subject to B_J ≤ U_J + s·M̃_J (M̃ = M floored at 10⁻⁶·max M), measures feasibility: s* ≤ 0
means feasible.

**Incompatible caps.**
* U^ind_J = min_ρ B_J(ρ): the per-type individual minimum, one LP per type, so each cap is attainable on its own.
* Blend U(λ) = λ·B* + (1−λ)·U^ind and record the joint slack s*(λ).

## 2. Results (E)

**Checks:** 96 configurations = 2 games × 2 cuts × 3 trunks × 2 width schemes × 2 η × 2 objectives.

| Check | Result |
|---|---|
| Oracle caps feasible (s* ≤ 0) | 96/96 |
| LP continuation meets every cap (exact best-response check) | 96/96 |
| Validity: BR_i ≤ T_i(U) and NC ≤ T(U) | 96/96 |
| Usefulness: T_i(U) ≤ T_i(B*) + max-plan Σ_J (U_J − B*_J) | 96/96 |

**Selected values** (LP3, η = 0.01, degree-1; NC / T(U) / T(B*)):

| Cut, trunk | min T(U) | min BR (gadget) | T(B*) | off-path share of the usefulness term (seat 0, seat 1) |
|---|---|---|---|---|
| balanced, eq | 0.229 / 0.293 | **1.6e‑15** / 0.293 | 1.3e‑15 | 0.44, 0.39 |
| balanced, pert | 0.998 / 1.241 | **0.533** / 1.241 | 0.993 | 0.43, 0.43 |
| balanced, tiny | 0.242 / 0.292 | **2.2e‑6** / 0.292 | 8.4e‑6 | 0.53, 0.53 |
| unbalanced, eq | 0.137 / 0.183 | **8.2e‑15** / 0.183 | 1.3e‑15 | 0.49, 0.55 |

**Incompatible caps (LP3).** Individually attainable minima are **jointly infeasible** for every λ < 1, in every
trunk and cut, on both seats.
* Seat 0's joint slack falls linearly: +0.27, +0.20, +0.13, +0.067, 0 for λ = 0, ¼, ½, ¾, 1 (balanced, eq).
* Seat 1's normalized slack is large (+2·10⁴), because its binding types have tiny rival mass. The sign is what
  matters: infeasible.
* **KP13 is degenerate** here. The rival's continuation cannot move any capped type's best-response value, so
  U^ind = B* (gap 0) and no incompatibility can arise. KP13 is too shallow for caps to interact.

## 3. Findings

1. **Valid caps are always feasible — T, E.** If every cap is ≥ the typed value of *some* continuation (here ρ*),
   that continuation is feasible. The intervals' only job for feasibility is to contain the reference value
   (search-audit §5.1). Joint feasibility is then automatic.
2. **Intervals cost certificate, not necessarily deployment — E.**
   * The certificate loosens by at most the max-plan sum of cap excess (usefulness, T).
   * The deployed continuation's quality depends on the re-solve objective. The certificate-minimizing re-solve
     returns an arbitrary feasible continuation, with NC up to T(U).
   * The **gadget objective (min BR under caps) recovers the reference quality** on the equilibrium trunk
     (1e‑15), and **improves on it** on the perturbed trunk while keeping the same certificate: balanced
     0.99 → 0.38–0.53, unbalanced 1.16 → 0.63–0.78.
     This is the safe-improvement semantics of S1/S2.
   * **R:** re-solve with the gadget objective, and certify with T(U).
3. **Deviation plans carry 40–60% of the usefulness cost (degree-1) — E, with G1-C.**
   * The certificate's excess is max-plan weighted, so cap width at types the deployed trunk rarely or never enters
     (zero or tiny own reach) still costs certificate through deviation plans. Uniform widths show a lower share
     (0.16–0.38), because they put relatively more width on on-policy types.
   * **Low own-reach types need tight caps for certificate quality, not for validity.**
4. **Zero rival mass gives zero-width caps — E, T.**
   * Degree-1 intervals give e_J = 0 where the rival mass is 0. The cap equals B*_J = 0 exactly: feasible, with
     **zero margin**. Seat-1 slack* = 0 in every degree-1 LP3 run on the eq and pert trunks. The tiny trunk turns
     those types into tiny-mass types, and the slack becomes slightly negative (down to −3·10⁻⁵).
   * Any approximation error at such a type would make the caps infeasible. **A practical cap scheme needs a width
     floor at zero-mass types.** This is consistent with search-audit §5.1's warning that intervals are unreliable
     exactly where caps matter.
   * Uniform widths avoid the issue (strictly negative slack) at the cost of looser certificates.
5. **Joint feasibility must be checked jointly — E.** Per-type attainability does not imply joint feasibility
   (LP3, all λ < 1). A cap vector assembled from per-type information, such as per-type network bounds, must be
   verified with one joint LP or gadget pass (search-audit §5.2).
6. **Small games are a weak test of cap interactions — E.** KP13 cannot exhibit them. LP3 can, but only through
   postflop continuations. Deeper games are needed to measure the economics (cf. the revised G5 rule).

## 4. Status

| Item | Status |
|---|---|
| Feasibility of exact-oracle caps; validity; usefulness | **E** 96/96; T (search-audit §5.1, G1) |
| The gadget objective preserves or improves deployment under caps | **E** (LP3, KP13) |
| Joint infeasibility of individually attainable caps | **E** (LP3); KP13 degenerate |
| Zero-mass width floor | **R** (input to C6) |
| Conservative caps from neural outputs | C6, not attempted |
