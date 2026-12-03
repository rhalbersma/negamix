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

Boost Software License 1.0.
