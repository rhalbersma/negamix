# G5 reference algorithms — completed exact continuation with simultaneous or fresh-alternating trunks

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #136. It implements the reference algorithms
specified in #136 §3.

**Unchanged.**
* #133–#136 are untouched.
* The original #88 implementation (`g1_depth_limited.DL` and `g5x` `Diag`) is imported, not modified.
* S1 is a separate experimental optimizer class, not a replacement for #88.

**Not done.** No neural training, no selective schedules, no G6–G10.

**Code and outputs** (in `research/c_series/g5r/`):
* `g5r_reference.py` — stage 1: `stage1`; stage 2: `stage2 KP13`, then `stage2 LP3`;
* outputs `g5r_stage1_out.txt`, `g5r_stage2_<GAME>_out.txt` and the JSON files;
* run single-threaded at nice 19, about 25 s in total.

Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

**Labels.** T proof; E exact measurement (one seed); S empirical log-log slope over [T/2, T], not a rate; CF
counterfactual cost model.

## 1. Stage 1 — counterfactual completion

**Procedure.**
1. Solve the exact LP equilibrium of the continuation (the `LPResolve` of #134, unchanged), with both trunks fixed.
2. For each seat, process the continuation information sets bottom-up. At every set whose own reach (the
   realization of its parent sequence) is exactly zero, play the action of maximal counterfactual value against the
   rival's realization, with children already completed.

**Proposition C1 (T). One sequential pair of completion passes suffices, in either order.**
* Completion changes seat p's behaviour only at sets that p reaches with probability zero. All descendants of such a
  set also have zero realization, so **p's realization plan is unchanged**.
* The rival's counterfactual values are linear in p's realization, so they are unchanged as well.
* Therefore:
  * the rival's completion does not depend on p's completion, or on the order of the passes;
  * a second pass changes nothing;
  * the equilibrium value and feasibility are preserved exactly.
* **Counterfactual best response everywhere.**
  * At sets with zero own reach, this holds by construction. Bottom-up processing handles nested zero-reach sets.
  * At sets with positive own reach, it holds because a sequence-form best response is counterfactually optimal on
    its support. Switching to a zero-probability action followed by the completed (best) continuation is a feasible
    deviating plan, so it cannot do better.
* This gives mutual counterfactual best responses, which is the condition required by CFR-D (Burch, Johanson and
  Bowling, AAAI 2014, pp. 602–608), and Lemma R1 of #136. ∎

**Independent tests (E).** 12 trunk states per game: the equilibrium trunk, Dirichlet trunks, trunks with exact
zeros, and pure trunks. Every check is computed independently of the completion code.

| check | KP13 | LP3 | LD4 |
|---|---|---|---|
| continuation sets with zero own reach and positive rival mass | 41 | 643 | 1,723 |
| … of which boundary types | 41 | 311 | 527 |
| nested zero-reach sets (the parent set also has zero reach) | 0 | 164 | 288 |
| sets completed | 41 | 1,477 | 8,880 |
| worst counterfactual regret, any continuation set: before → after | 8.0e-2 → 3.8e-17 | 0.99 → 1.4e-16 | 0.33 → 5.2e-18 |
| Lemma R1, max_J (B_J − ℓ_J): raw LP → completed | 8.0e-2 → 3.8e-17 | 0.99 → 1.4e-16 | 0.33 → 5.2e-18 |
| change in realization plan from completion | 0 | 0 | 0 |
| order dependence (0-then-1 vs 1-then-0) | 0 | 0 | 0 |
| change from a second iterated pass | 0 | 0 | 0 |
| change in equilibrium value | 0 | 0 | 0 |
| continuation NashConv after completion | 1.9e-16 | 2.2e-16 | 5.6e-17 |
| feasibility (row sum, negativity) | 1e-15 | 7e-16 | 7e-16 |

KP13 has no nested zero-reach sets at this cut, because each seat's continuation has a single decision level. The
nested case is covered by LP3 and LD4.

**Stage 1 passes.**

## 2. Stage 2 — arms

All arms use the G5 balanced-shallow frontier, the same seed, and the same horizons (KP13 T = 300, LP3 T = 200).
Each round runs one completed exact LP solve (two for A1).

**Learning and certification values.**
* The trunk learns from on-policy values; Lemma R1 makes them equal to the best-response values.
* Certification uses independent typed best-response evaluations through G5-D. Every round asserts
  NC ≤ bound(D_cum) ≤ bound(per-round D), with 0 failures.

**The arms.**

| arm | trunk update | averaging | Γ_t |
|---|---|---|---|
| S0 | simultaneous, plain regret matching | uniform | E_eq (≈ 0) |
| S1 | simultaneous, predictive discounted CFR+ with the #88 recurrence and w_t = t⁵ (a separate experimental class) | plain t⁵-weighted average | E_eq (≈ 0) |
| A1 | original alternating #88 (`Diag.seat` unchanged), with a fresh completed LP before each half-step | seat-faced | R_t |

D ≈ 0 for all three. S0 follows CFR-D Theorem 2's setting as closely as possible: plain regret matching, uniform
average, simultaneous updates, exact counterfactual-best-response subgames (ε_S = 0).

**Work accounting.**
* Per round: trunk pass, best-response leaf oracle, on-policy pass, a completion pass per solve, accumulation and
  certification.
* LP solves are counted and timed separately, not as node visits.
* The idealized (CF) model charges one unit per boundary type per leaf read or solve.

### 2.1 Results (E)

**KP13** (thresholds 1e-2 / 1e-4 / 1e-6)

| arm | NC | certified bound | accepted | ledger/W | Γ/W (R/W) | D/W | pred. err. | target motion | LPs (s) | sets completed | to 1e-2, actual / CF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 3.71e-3 | 8.05e-3 | 7.66e-3 | 8.05e-3 | 3e-17 | 4e-17 | 0.344 | 0.044 | 600 (1.2) | 10 | 949k / 63k |
| S1 | 6.04e-3 | 7.58e-3 | 7.53e-3 | 7.58e-3 | 4e-17 | 4e-17 | 0.329 | 0.096 | 600 (1.1) | 17 | 870k / 58k |
| A1 | 6.17e-3 | 7.68e-3 | 7.63e-3 | 7.58e-3 | 1.0e-4 | 4e-17 | 0.164 | 0.048 | 1,200 (2.5) | 34 | 1,148k / 72k |
| control: depth-limited BR, K = 8 | 2.89e-3 | 9.27e-3 | 8.08e-3 | 7.78e-3 | 1.48e-3 | 0 | 0.135 | 0.049 | — | — | 2,893k / 50k |
| control: depth-limited BR, LP (#134) | 6.30e-3 | 1.31e-2 | 1.31e-2 | 7.58e-3 | 5.56e-3 | 0 | 0.164 | 0.054 | 600 | — | – / – |
| control: full-depth #88 (G5) | 1.7e-10 | — | 1.8e-10 | — | — | — | — | — | — | — | 28k / 28k |

No KP13 arm reaches 1e-4.

**Slopes (S).**
* S0: NC −0.89, bound −0.64.
* S1 and A1: NC −0.54, bound −0.55.

**KP13 caveat (degenerate frontier).**
* The balanced-shallow trunk on KP13 has **no seat-1 rows**: S is the public `''`.
* Simultaneous and alternating updates therefore coincide on the trunk. S1, A1 and the exact-LP control all have
  ledger/W = 7.577e-3.
* A1's R/W equals the ΣwR/W measured on the #136 trajectory (9.969e-5).
* A1 improves on the exact-LP control's certificate (7.68e-3 vs 1.31e-2) only by removing the staleness S.
* KP13 cannot separate the arms' update orders.

**LP3** (thresholds 0.3 / 0.2 / 0.1 / 0.05)

| arm | NC | certified bound | accepted | ledger/W | Γ/W (R/W) | D/W | pred. err. | target motion | LPs (s) | sets completed | work to thresholds, actual | CF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 7.84e-2 | 0.103 | 0.103 | 0.103 | −2e-17 | 6e-16 | 1.51 | 2.56 | 400 (2.8) | 7,347 | 1,681k / 2,858k / – / – | 63k / 108k / – / – |
| S1 | 5.19e-2 | 5.53e-2 | 5.28e-2 | 5.53e-2 | −2e-17 | 6e-16 | 1.96 | 3.92 | 400 (2.9) | 7,031 | 673k / 841k / 2,892k / – | 25k / 32k / 109k / – |
| A1 | 5.20e-2 | 5.52e-2 | 5.29e-2 | 5.78e-2 | −2.5e-3 | 6e-16 | 1.01 | 2.16 | 800 (5.7) | 14,253 | 844k / 1,288k / 3,865k / – | 29k / 45k / 134k / – |
| control: depth-limited BR, K = 8 | 0.129 | 0.209 | 0.209 | 0.030 | 0.178 | 0 | 0.62 | 0.99 | — | — | 2,658k / – / – / – | 27k / – / – / – |
| control: depth-limited BR, LP (#134) | 0.149 | 0.229 | 0.228 | 0.062 | 0.167 | 0 | 1.05 | 1.95 | 400 | — | 1,142k / – / – / – | 95k / – / – / – |
| control: full-depth #88 (G5) | 1.52e-2 | — | 2.95e-2 | — | — | — | — | — | — | — | 495k / 706k / 1,251k / 1,870k | same |

**Slopes (S).**
* S0: NC −0.71, bound −0.75.
* S1: NC −0.84, bound −0.90.
* A1: NC −0.66, bound −0.69.

## 3. Findings

1. **(T, E) Completion works.** One pass per seat, in either order, gives mutual counterfactual best responses
   without changing the realization or the value (Proposition C1). Lemma R1 holds to 1e-16 on three games, including
   nested zero-reach sets.
2. **(E) The arms improve the depth-limited baseline on LP3, substantially.**
   * Certified bound 0.209 (K8 control) and 0.228 (LP control) fall to 0.103 (S0) and 0.055 (S1, A1).
   * Actual NC 0.129 falls to 0.078 / 0.052 / 0.052.
   * They pass the 0.1 threshold that no depth-limited schedule in G5 reached.
3. **(E) The Γ floor is gone.**
   * In S0 and S1, Γ/W ≈ 1e-17 and D/W ≈ 1e-16.
   * In A1, Γ/W = R/W = −2.5e-3, which helps slightly.
   * What remains is the trunk ledger: 0.055 (S1), 0.058 (A1), 0.103 (S0).
4. **(E) S1 ≈ A1 on LP3** (bound 0.0553 vs 0.0552). With fresh solves, alternation costs nothing in certificate
   terms here, but it needs twice the LP solves and completions.
5. **(E) S1 beats S0** (bound 0.055 vs 0.103; slope −0.90 vs −0.75). The #88-style recurrence and weighting help
   even under simultaneous updates.
6. **(E) KP13 shows a small gain only, on a degenerate frontier.** Accepted 7.5–7.7e-3 vs 8.1e-3. This frontier
   cannot distinguish the update orders (§2.1).
7. **(E, CF) Full-depth #88 still wins on actual work.**
   * LP3: full depth reaches 0.1 at 1,251k and 0.05 at 1,870k actual.
   * S1 reaches 0.1 at 2,892k (plus 2.9 s of LP) and A1 at 3,865k. Neither reaches 0.05 within T = 200.
   * Under the cheap-leaf **counterfactual** model, S1 and A1 reach 0.1 with about 9–11× less work than full depth
     (109k / 134k vs 1,251k). This is not a measured runtime.
8. **(S) Prediction error and target motion are larger** with exact continuations (LP3 target motion 2.2–3.9 vs
   0.99 for the K8 control), yet the ledger slopes are steeper (−0.70 to −0.90). These are empirical slopes over one
   seed and horizon, not proved rates.

**What is proved vs measured.**
* **Proved:**
  * Proposition C1 and Lemma R1;
  * the certificate's validity in every arm (G5-D);
  * Γ = E_eq for the simultaneous arms and Γ = R_t for A1.
* **Measured only:**
  * the improvement over the baseline;
  * the slopes;
  * the S1 ≈ A1 parity.
* **Not proved:** the a-priori #88 extensions listed in #136 §4 (adversarial weighted regret, alternation R_t,
  weighted re-solving deployment, prediction) remain open.

## 4. Status

Stage 1 passed. In Stage 2 the arms improved on the depth-limited baseline, so this is not archived as a negative
result. No tuning was done and no further arms were run.
