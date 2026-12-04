# G5 factorial — on-policy learning over exact continuation equilibria (fourth cell)

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #134. #133 and #134 are unchanged: `g5x` is imported,
not edited.

It completes the 2 × 2 factorial on the G5 balanced-shallow control:
* the two factors are learning leaves {best response, on-policy} × continuation {K = 8 CFR-D re-solve, exact LP};
* same seed, horizons (KP13 T = 300, LP3 T = 200), initialization, averaging and #88 optimizer as the controls.

There are no sweeps, no optimizer changes and no G6–G10 work. Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

**Executable.** `research/c_series/g5y/g5y_factorial.py`, run at nice 19, about 30 s. Output: `g5y_out.txt`,
`g5y_factorial.json`.

**Labels.**
* T theorem or derivation;
* E exact measurement (one seed);
* S empirical log-log slope over [T/2, T], not a rate;
* A audit against a pinned source.

**New cell, procedure per round.**
1. Solve the exact continuation equilibrium by LP at the current trunk ranges (before the update).
2. Seat 0, then seat 1, update their trunks with #88 using that continuation's on-policy typed counterfactual values
   at the boundary.
3. Certify with independent typed best-response evaluations through G5-D's D term.

**Certificate checks.** Every run asserted NC ≤ bound(D_cum) ≤ bound(per-round D) in every round: 8 runs, 2,000
rounds, 0 failures.

**Reproduction.** Cells 1–3 reproduce #134 to every reported digit.

## 1. Results (E)

**KP13.**

| cell | NC | bound | ledger/W | Γ/W (learning) | D/W | Γ^B/W on the trajectory | E_eq/W | A/W | pred. error | target motion |
|---|---|---|---|---|---|---|---|---|---|---|
| BR, K8 | 2.89e-3 | 9.27e-3 | 7.78e-3 | 1.48e-3 | 0 | 1.48e-3 | 1.51e-3 | −2.9e-5 | 0.135 | 0.049 |
| BR, LP | 6.30e-3 | 1.31e-2 | 7.58e-3 | 5.56e-3 | 0 | 5.56e-3 | 9e-17 | 5.56e-3 | 0.164 | 0.054 |
| on, K8 | 4.45e-2 | 2.80e-1 | 4.06e-3 | −7.14e-3 | 2.83e-1 | 2.99e-3 | 2.36e-3 | 6.3e-4 | 0.133 | 0.032 |
| **on, LP** | **4.64e-2** | **2.77e-1** | 6.68e-3 | −1.27e-2 | 2.83e-1 | 6.4e-4 | 6e-17 | 6.4e-4 | 0.172 | 0.043 |

**LP3.**

| cell | NC | bound | ledger/W | Γ/W (learning) | D/W | Γ^B/W on the trajectory | E_eq/W | A/W | pred. error | target motion |
|---|---|---|---|---|---|---|---|---|---|---|
| BR, K8 | 0.129 | 0.209 | 0.030 | 0.178 | 0 | 0.178 | 0.126 | 0.053 | 0.62 | 0.99 |
| BR, LP | 0.149 | 0.229 | 0.062 | 0.167 | 0 | 0.167 | 2e-16 | 0.167 | 1.05 | 1.95 |
| on, K8 | 1.224 | 2.078 | 0.017 | −0.014 | 2.075 | 0.065 | 0.053 | 0.012 | 0.14 | 0.29 |
| **on, LP** | **1.224** | **1.954** (D_cum) / 1.979 | 0.041 | −0.032 | 1.969 (D_cum 1.945) | 0.124 | 1e-16 | 0.124 | 0.38 | 1.07 |

How to read these tables:
* Γ^B/W, E_eq and A are the best-response-leaf decomposition along each trajectory. For the on-policy cells this is
  a measurement only; the certificate uses the learning Γ plus D.
* Prediction error and target motion are second-half means.
* The two LP3 on-policy cells end with the same NC to four digits by coincidence: the full values are 1.22418 and
  1.22422, and the trajectories differ (cell 4's NC is 2.04 at t = 150).

**Work.**
* No new cell reaches any G5 threshold, under actual or idealized (counterfactual) costs. On-policy cells pay one
  extra continuation pass per seat per round.
* LP time is wall time only, not node visits: about 1 s (KP13) and 4 s (LP3) per run.
* Controls: LP3 0.3 at 2,658k actual / 27k CF (BR, K8) and 1,142k + LP / 95k CF (BR, LP). KP13 1e-2 at 2,893k /
  50k CF (BR, K8).

**Slopes (S).** For the new cell, NC and bound slopes are +0.15 / +0.04 on KP13 and −0.85 / −0.66 on LP3. The LP3
figure comes from a non-monotone trajectory (NC 1.15 at t = 50, 2.04 at t = 150, 1.22 at t = 200), so it is not a
convergence rate.

## 2. Factorial effects (E, log10, positive = larger)

| quantity | LP effect with BR leaves | LP effect with on-policy | on-policy effect with K8 | on-policy effect with LP | interaction |
|---|---|---|---|---|---|
| KP13 NC | +0.338 | +0.018 | +1.187 | +0.867 | −0.320 |
| KP13 bound | +0.152 | −0.004 | +1.480 | +1.324 | −0.156 |
| KP13 ledger/W | −0.012 | +0.216 | −0.283 | −0.055 | +0.228 |
| LP3 NC | +0.063 | +0.000 | +0.978 | +0.916 | −0.063 |
| LP3 bound | +0.041 | −0.027 | +0.998 | +0.931 | −0.067 |
| LP3 ledger/W | +0.315 | +0.393 | −0.255 | −0.178 | +0.077 |

**Reading.**
* The leaf choice dominates. On-policy learning raises actual NC by 0.9–1.2 decades and the bound by about one
  decade, with either solver.
* The exact LP mildly hurts best-response learning and is neutral for on-policy learning.
* The negative interaction on NC and bound means the exact solve recovers only a small fraction of the on-policy
  damage (KP13 0.32 decades out of 1.19; LP3 0.06 out of 0.98).
* On-policy learning lowers the trunk ledger less once the continuation is exact (positive ledger interaction).

## 3. Zero-reach private types (E, T)

**Seat 0's on-path discrepancy vanishes (T, E).** With an exact continuation equilibrium, seat 0's on-path
discrepancy Σ_J x_T(J)(B_J − ℓ_J) is 0: 9e-18 on KP13, 9e-17 on LP3.
* Reason: by interchangeability of zero-sum equilibria, the maximin continuation best-responds to the rival's
  equilibrium continuation at every type seat 0 actually reaches.
* The remaining on-path discrepancy is entirely seat 1's (KP13 1.3e-2; LP3 0.156). Seat 1 updates against x^f_t,
  while the continuation is an equilibrium for x_t (see §5).

**Off-path discrepancy dominates D.** It comes from boundary types with positive rival mass but **zero own trunk
reach**.
* With exact LP there are 5.0 (KP13) and 16.4 (LP3) such types per round, and almost all of them have B_J > ℓ_J
  (5.0 and 16.3).
* Their weighted gap is 0.270 on KP13, equal to the off-path D of 0.270; on LP3 it is 1.85, against an off-path D
  of 1.81.
* Under best-response learning the same types occur (LP3: 3.9–9.4 per round) but cost nothing, because ℓ = B.

**Mechanism.**
* The LP solution is an equilibrium of the continuation at the current entry distribution. At a type the trunk does
  not reach, the LP leaves seat p's continuation arbitrary. Its on-policy counterfactual value is the value of an
  arbitrary strategy, not of a counterfactual best response.
* #88 then learns from that value, so the action leading to that type looks worse than it is. Because regret
  matching+ produces exact zeros, those types stay unreached.
* The equilibrium under the current entry distribution therefore does **not** give optimal continuation behaviour
  for every counterfactual type. That gap is the measured D.

## 4. CFR-D correspondence audit (A)

**Source.** Burch, Johanson and Bowling, *Solving Imperfect Information Games Using Decomposition*, AAAI 2014
(arXiv:1303.4441): CFR-D, Theorem 2.

*Caveat on the source.* My reading is from a fetched summary of the arXiv PDF, which the summary itself flags as
partly garbled. The theorem statement is truncated in that source, so the rows below should be checked against the
AAAI version before they are cited.

| aspect | CFR-D (source) | this cell | match |
|---|---|---|---|
| trunk minimizer | CFR (regret matching), uniform averaging | #88: discounted, predictive, w_t = t⁵ | no |
| update order | the source says CFR updates are made "simultaneously"; alternation is not specified | alternating; seat 1 faces the updated x^f_t with a continuation solved for x_t | no |
| subgame solve | each iteration, given the current trunk strategy; CFR in the experiments | exact LP each round, given the pre-update trunk behaviours | yes (in spirit) |
| solution condition | subgame strategies must be mutual **counterfactual** best responses (root counterfactual regret ≤ ε_S); LP solutions "may need post-processing" | plain LP maximin, no post-processing; the condition fails at zero-own-reach types (§3) | **no** |
| values passed to the trunk | counterfactual values of the subgame solution at its roots | on-policy typed counterfactual values at the boundary | yes |
| averaging | trunk average kept; subgame strategies discarded and later re-solved from the stored average root values | realization average of the complete per-round profiles (trunk + continuation), seat-faced, t⁵ weights; no re-solve | no |
| guarantee | regret ≤ Δ\|I_TR\|√(AT) + T·N_S·ε_S | G5-D: W·NC ≤ ledger + Σ w Γ^on + D_cum. D plays the role of the N_S·ε_S term; Γ^on (alternation) has no counterpart in simultaneous CFR-D | structural analogue |

**Conclusion (A).**
* The fourth cell is a *CFR-D-style* depth-limited solver, **not CFR-D**. It departs on three points: the optimizer
  and averaging (#88), alternation against a stale continuation, and LP solutions that are not mutual counterfactual
  best responses.
* The measured D, almost entirely from zero-own-reach types, is exactly the quantity CFR-D's solution condition
  rules out.
* The negative result therefore does not test CFR-D. It shows that dropping that condition destroys the learning
  signal at unreached types.

## 5. Re-solving before each half-step (derivation only, T; not run)

**Notation.**
* V(x, y) is the continuation value for seat 0 when both trunks are fixed at (x, y) and the continuation is at
  equilibrium.
* The current scheme solves C_t at (x_t, y_t), once per round.
* The proposed scheme solves C^a_t at (x_t, y_t) for seat 0's half-step, and C^b_t at (x^f_t, y_t) for seat 1's
  half-step.
* The averages use the profiles each seat actually faced: ȳ from y_t ⊕ C^a_t,1 and x̄^f from x^f_t ⊕ C^b_t,0.
* G1 and G5-D apply unchanged, because they hold for any per-seat rival profiles that enter the matching averages.

**Current scheme, best-response leaves, exact LP.**
* r_0 = V(x_t, y_t).
* r_1 = max over seat 1's continuation of u_1(x^f_t ⊕ C_t,0, y_t ⊕ ·) = −V(x^f_t, y_t) + S_t, where S_t ≥ 0 is the
  staleness of seat 0's continuation (an equilibrium for x_t) against seat 1 once seat 0's trunk has moved.
* Hence A_t = R_t + S_t, where R_t = V(x_t, y_t) − V(x^f_t, y_t).

**Half-step re-solve.**
* r_1 = −V(x^f_t, y_t) exactly, so **S_t = 0 and Γ^B_t = R_t**.
* With on-policy learning, both seats' on-path discrepancies vanish, so Γ^on_t = Γ^B_t = R_t.

**Does this eliminate the identified alternation discrepancy?** Only partly. It removes the staleness S_t, which is
nonnegative. It cannot remove:

1. **R_t, the alternation term of the reduced game.** In the full game V is bilinear, and R_t is the usual
   alternation term that the #88 analysis handles (Lemma A2 applies per seat).
   * Here V(·, y) is the value of a continuation game. As a function of seat 0's trunk realization it is a max-min
     composition, positively homogeneous in seat 0's own types but not linear in general.
   * So R_t is sign-indefinite and not covered by the bilinear alternation argument. Its size relative to S_t is not
     known: Arm 1 measured only A_t = R_t + S_t (LP3 0.167, KP13 5.6e-3).
2. **D from zero-own-reach types**, with on-policy learning. This is independent of when the continuation is solved
   (§3). It vanishes only if the solutions are post-processed into mutual counterfactual best responses, i.e. CFR-D's
   condition: at each own-unreached type, seat p's continuation is replaced by its typed best response to the rival's
   equilibrium continuation. With that, D = 0 exactly.
3. **Moving-range and averaging effects.** These are not certificate terms. They act through the trunk's loss
   sequence: V is not bilinear, so each round's equilibrium is tuned to its own ranges (M̄ = 0.18 on LP3) and the
   loss sequence is non-stationary.
4. **Cost.** Two exact solves per round instead of one.

**Prediction (H, not tested).** With half-step re-solves and the CFR-D post-processing together:
* the certificate reduces to W·NC ≤ ledger + Σ_t w_t R_t;
* this is the closest analogue to CFR-D's Theorem 2 with ε_S = 0, apart from the alternation term R_t;
* whether R_t is small or harmful is the open question.
* S_t can be measured along the existing exact-LP trajectory, by one extra LP solve of V(x^f_t, y_t) per round,
  without changing the trajectory. That needs your go-ahead.

## 6. Conclusion

1. **(E)** The fourth cell is negative. On-policy learning over exact continuation equilibria is as bad as over K = 8
   continuations: NC 4.6e-2 vs 2.9e-3 for the KP13 control, 1.22 vs 0.13 on LP3.
2. **(E)** The interaction is negative but small. Leaf choice dominates; solver exactness matters little.
3. **(E, T)** The failure is localized. D comes almost entirely from zero-own-reach types, at which LP equilibria are
   not counterfactual best responses. The remaining on-path discrepancy is seat 1's stale-continuation (alternation)
   term.
4. **(A)** The cell is not CFR-D. The violated CFR-D solution condition is precisely the measured failure mode.
5. **(T)** Re-solving per half-step removes only the staleness S_t. The reduced-game alternation R_t and the
   zero-reach D remain; the latter goes only with counterfactual-best-response post-processing.
