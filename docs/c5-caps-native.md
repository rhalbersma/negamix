# C5 trunk incentive caps and nested compositional caps: independent verification

This branch, `claude/c5-caps-native`, starts from the #109 head (c9c22fe). The engine pin is unchanged: `cpp/` stays at 78c19ed.

**What is verified.** §2 (trunk incentive caps) and §3 (nested compositional caps) of `docs/c5-followups.md` (research/c-series d6465c6, PR #95). Every acceptance is checked against an exhaustive exact best-response oracle.

**Code and data.**
- Code: `training/c5_caps_native.py`.
- Tests: `training/test_c5_caps.py`.
- Results: `results/c5-caps/`.
- Reference output: `results/c5-caps/reference/c5_caps_out.txt`, a verbatim copy of the reference script's output with its provenance.

## Provenance and independence

**Ported from `research/c_series/c5/c5_caps.py` at d6465c6**, only so that numbers can be compared:
- the S(k) instance generator: the draw order of u and σ from `default_rng(seed)`;
- the random schedules of the F2 and F3 checks (seeds and call order).

**Written here from the spec:**
- **The exact oracle** (`best_response`). Type reaches are pushed top down, then counterfactual values are combined bottom up: a sum at solver nodes, a max at exploiter nodes. It counts visited public nodes.
- **Validation of the oracle.** It is checked against brute force over all exploiter pure strategies on S(2): every public exploiter node gets an action, and all leaves consistent with the strategy are summed. Reaches tested include (1, 0) and 1e-300.
- **The trunk caps.** The trunk max–sum, the margins μ_p (top-down sum of exploiter gaps) and the slacks of Theorem 2.4.
- **The sublinear envelope in closed form.** cap(w) = Σ_X w_X κ_X − λ*(w)·(Σ_X w0_X κ_X − V(w0)), with λ* = min_{w0_X > 0} w_X / w0_X.
  - It equals the reference's LP form (kept only as a cross-check) to 1e-9.
  - It is exact on the ray through w0.
- **The envelope's guard.** It declines, falling back to the per-type plane, when λ* or λ*·excess is not finite, or when the certification point lies above the per-type plane.
- **The nested decision procedure** (`NestedCaps`, `decide`), which enforces the §3.3 validity conditions:
  - a cap is used only while the solver strategy inside its region equals the certified one, compared by value; a stale cap raises;
  - caps are evaluated at the new reach;
  - a stored sibling value is reused only if the sibling's reach is unchanged; otherwise it is recomputed exactly, and the recomputation is counted.

## 1. Fixtures F2 and F3 reproduced (`results/c5-caps/f2f3.json`)

**F2:** S(4), seed 7, frontier at public length 4 (16 regions, trunk = 2 streets).

| Check | Here | Reference (`c5_caps_out.txt`) |
| --- | --- | --- |
| exploiter BR value V | 0.5784901 | 0.57849 |
| margins (sorted, 3 decimals) | identical | 0.000 ×4, 0.010, 0.010, 0.025, …, 0.193 |
| (a) Proposition 2.2, δ ≥ 0: max \|ΔV − [δ − μ]_+\| (320 cases) | 2.2e-16 | 2.22e-16 |
| (a) δ < 0: outside [δ, 0] | 0 / 320 | 0 / 320 |
| (b) pair (1,1,0,0) + (1,1,1,1) at 0.6μ each: alone / jointly | 0, 0 / +0.018094 | 0, 0 / +0.0181 |
| (c) Theorem 2.4, 2000 random λ and perturbations: max(ΔV − ε) | 1.5e-16 | 1.72e-16 |
| (d) drift: max \|Δμ\| / (2U Σ‖Δw‖₁) | 0.0741 (≤ 1) | 0.074 |
| (d) margins halved (stale caps) | 6 | 6 |
| visits: trunk pass / full BR | 31 / 511 | 31 / 511 |

**F3:** S(4) nested, with R1 = (0, 1), R2 at public length 4 and R3 at length 6; 400 random solver changes at R1; ε = 0.002.

| Check | Here | Reference |
| --- | --- | --- |
| certification visits (R3, then R2 from R3 caps) | 1680 | 1680 |
| R2 envelope − exact BR at random reaches | [−5.6e-17, 0.164] | [−5.6e-17, 0.164] |
| per-type caps: accept / reject-unsafe / reject-conservative | 0 / 4 / 396 | 0 / 4 / 396 |
| envelope: accept / reject-unsafe / reject-conservative | **327 / 4 / 69** | 327 / 4 / 69 |
| (a) soundness violations (V_true > V̂) | 0 (min V̂ − V_true = 0) | 0 |
| (b) unsafe acceptances | 0 | 0 |
| (c) visits per decision: cap-based / full | 9 / 511 | 9 / 511 |
| (c) R2/R3 interior nodes visited after certification | none: the pass stops at the R2 roots (tested) | none |
| (d) envelope acceptance > per-type acceptance | 327 > 0 | 327 > 0 |

Every number comparable with the reference output is reproduced. The randomized checks agree up to summation-order rounding: Theorem 2.4's excess is 1.5e-16 here against 1.7e-16.

## 2. Stress tests (`training/c5_caps_stress.py`, `results/c5-caps/stress.json`)

**Setup.** S(4) with seeds 7 and 11, deterministic, about 8 s in all. Every decision is checked against the exhaustive oracle: a full best-response traversal of the changed game, or, for trunk claims, the trunk max–sum over exact frontier values. Throughout, ε = 0.002.
- **Rows marked "guarded"** respect the spec's validity conditions; the code enforces them.
- **Rows marked "unguarded"** violate a stated condition on purpose. They are not counterexamples to the spec; they show that the condition is needed, and the guarded procedure declines in exactly these cases.

Entries read seed 7 · seed 11, as accepted/decisions, unsafe acceptances, soundness violations (V_true > V̂), and visits per decision against a full traversal of 511.

**ST1, changing upstream ranges.** Each decision changes the solver's root strategy and its strategy at R1 together. The R1 reach then moves, and so do both stored siblings on the root path.

| Procedure | Result |
| --- | --- |
| guarded: caps at the new reach; moved siblings re-evaluated through their own (valid) R2 caps | 115/300 · 77/300, **0 unsafe, 0 violations**, 29 visits |
| guarded: moved siblings recomputed exactly | 207/300 · 128/300, 0 unsafe, 0 violations, 389 visits |
| unguarded: stored sibling values reused although their reach moved (§3.3 violated) | 15 · 17 unsafe, 29 · 63 violations, cap below the true value by up to 0.060 |
| unguarded: degree-1 caps (typed BR values of the plan chosen at the certification reach, parent class (b)) | 3 · 0 unsafe, 36 · 32 violations, cap below the true value by up to 0.064 |

**ST2, zero, tiny and subnormal reach.** The solver's strategy is edited at certification so that R2 certification reaches contain:
- exact zeros;
- 6.7e-302;
- subnormal entries (4.5e-311);
- both types subnormal (4.5e-313).

New reaches include 1e-300, 5e-324 and 0.

| Case | Decisions | Cap evaluations against the exact value |
| --- | --- | --- |
| zero (2 zero w0 entries) | 75/200 · 126/200, 0 unsafe, 0 violations | 800 · 800, 0 violations |
| tiny (1e-300 strategy, w0 down to 6.7e-302) | 195/200 · 179/200, 0 unsafe, 0 violations | 0 violations |
| subnormal (2 subnormal w0 entries) | 195/200 · 179/200, 0 unsafe, 0 violations | 0 violations |
| both types subnormal (λ* overflows, so the cap falls back to the per-type plane) | 200/200 · 200/200, 0 unsafe, 0 violations | 0 violations; 100 fall-backs |

- **Rounding.** The smallest V̂ − V_true is −1.1e-16 (rounding; the tolerance is 1e-12).
- **Why the closed form stays safe.** Its error is bounded by λ* times the rounding of the excess. It declines whenever λ* or λ*·excess is not finite, so a subnormal certification reach cannot produce a large negative correction.
- **The reference's LP form** (HiGHS) was also probed at certification reaches scaled by 1e-8 to 1e-300: 160 cases, 0 violations.

**ST3, multiple interacting regions.** The regions are the 16 length-4 subtrees (frontier F = 4). Region values are capped through the R3 caps, which stay valid: a change edits only the region-root solver strategies. There are 300 random multi-region changes, plus 46 adversarial pairs split at a solver node; each region's change in a pair is the one that raises its exact value most while staying within its margin.

| Rule | Result |
| --- | --- |
| joint incremental decision (Prop 2.1) | 206/346 · 186/346, **0 unsafe, 0 violations**, 57 visits |
| independent acceptance by allocated slacks (Thm 2.4, random λ) | 136/346 · 119/346, **0 unsafe** |
| per-region margin rule δ_p ≤ μ_p + ε (unsound by Prop 2.3) | 4 · 3 unsafe acceptances, all super-additive pairs |

Example (seed 7): regions (1,1,0,0) and (1,1,1,1) with δ = 0.082 and 0.041 inside margins of 0.090 each give a joint ΔV = +0.032 > ε. Prop 2.3 predicts this; the allocation rule rejects such changes.

**ST4, nested replacement.** The solver strategy changes inside one R2 (at its root) or one R3, together with R1.

| Case | Result |
| --- | --- |
| guarded: stale cap refused (it raises), then re-certified bottom up (R3, then its R2: Lemma 3.1) | refused 120/120 in all four runs; then 84/120 · 90/120 (R2) and 98/120 · 96/120 (R3) accepted, **0 unsafe, 0 violations**; re-certification costs 21 (R2) and 42 (R3) visits per change |
| unguarded: stale caps used (validity condition violated) | R2: 10 · 2 unsafe, 12 · 4 violations; R3: 1 · 2 unsafe, 1 · 4 violations |

**ST5, repeated certificate reuse.**

| Case | Result |
| --- | --- |
| one certificate reused across a 300-step random walk of the R1 strategy; accepted steps become the baseline; threshold V_0 + ε | 277/300 · 284/300, **0 unsafe, 0 violations**, 0 re-certifications, 9 visits |
| trunk margins reused after a defender-trunk change, accepting δ ≤ μ_old − 2U Σ‖Δw‖₁ (Prop 2.6) | 115 · 54 accepted, **0 unsafe** (ΔV exact at the new trunk) |
| unguarded: stale margins δ ≤ μ_old (validity condition violated) | 249 · 360 unsafe of 3200 |

**Stress findings.**
- **No counterexample.** Every acceptance by a procedure that respects the stated validity conditions is safe against the exact oracle, and no cap is violated under its conditions. Each condition was violated on purpose once, and each time the guarded procedure declined (stale caps refused, moved siblings recomputed). The unguarded shortcut failed in every case, so the guards matter.
- **Upstream range changes.** Upstream changes are absorbed by the range-robust envelope. The binding cost is the siblings whose reach moved: re-evaluating them through their own valid caps is sound at 29 visits, at a lower acceptance than exact recomputation (389 visits).
- **Zero, tiny and subnormal reaches** are handled: the closed form declines to the per-type plane when λ* is not finite.
- **Super-additive interaction** is real (Prop 2.3) and caught by both the joint rule and the allocation rule.

## 3. Measurements (`training/c5_caps_measure.py`, `results/c5-caps/measurements.json`)

**Setup.** S(4) seed 7, F3 configuration.
- Visits count public nodes touched and are deterministic.
- Seconds are medians over repeats of this pure-Python implementation, single-threaded at nice 19. They are comparable only to each other.
- Certificates are float64.

| Quantity | Per-type caps | Sublinear envelope |
| --- | ---: | ---: |
| storage per region | 16 B (κ_0, κ_1) | 40 B (κ, w0, V(w0)) |
| storage, all 80 R2 + R3 regions | 1,280 B | 3,200 B |
| storage, the 4 R2 caps a decision at R1 reads | 64 B | 160 B |
| construction (R3, then R2 from R3 caps) | 1,120 visits, 6.3 ms | 1,680 visits, 6.0 ms |
| evaluation per decision (R1 change) | 9 visits, 51 µs | 9 visits, 98 µs |
| full best-response traversal per decision | 511 visits, 712 µs | 511 visits, 712 µs |
| avoided traversal | 502 visits (98.2%), 14× faster | 502 visits (98.2%), 7.3× faster |
| acceptance (400 changes, ε = 0.002) | 0% | **81.75%** |
| certification amortized after | – | 3.3 decisions (1,680 / 502 visits) |

**Other costs.**
- **Trunk margins (§2).** Storage is 128 B of margins plus 248 B of stored trunk values, for exact incremental recomputation. Construction is one 31-visit trunk pass (13 µs) given frontier values. The frontier values themselves cost 496 visits (0.6 ms) if computed exactly.
- **Cap evaluation.** The closed form takes 9 µs, against 1.3 ms for the LP form (HiGHS): about 140× faster, with the same value to 1e-9.
- **Evaluation time.** The envelope decision is slower than the per-type one mainly because of the validity guard. Each cap use compares the solver strategy inside the region by value; this is a fixed cost that a hash or version stamp would remove.

**Where the costs move under stress** (section 2):
- Upstream range changes add the moved siblings: 29 visits per decision through their caps, or 389 if recomputed exactly.
- Interacting regions cost 57 visits with the joint incremental rule, or 26 with allocated slacks (and no trunk pass).
- Nested replacement re-certifies 21 visits (an R2) or 42 visits (an R3 and its R2) per change.

## Summary

**F2 and F3 reproduce independently**, matching every comparable number of the reference output:
- Prop 2.2 is exact for δ ≥ 0 and bracketed for δ < 0;
- the super-additive pair gives +0.0181;
- Thm 2.4 holds;
- the drift ratio is 0.074;
- the decisions split 327/4/69, with 0 unsafe acceptances and 9 against 511 visits.

**Under stress there is no counterexample.**
- With the stated validity conditions, every acceptance is safe against the exact oracle, including zero, tiny and subnormal reaches, upstream range changes, interacting and super-additive regions, nested replacement and repeated reuse.
- Each validity condition was violated on purpose once. The guarded procedure declined every time, and the unguarded shortcut produced unsafe acceptances. The conditions in §2.3 and §3.3 are necessary, not just sufficient, on these fixtures.

**Not shown:** anything beyond S(4) with two seeds; the acceptance and cost numbers are fixture properties, not general claims.

Boost Software License 1.0.
