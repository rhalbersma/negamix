<!-- SPDX-License-Identifier: BSL-1.0 -->
# S9b — procedural tabular CFR+/PDCFR+ parity on the augmented game

Contract: `docs/c5-procedural-frontier.md` §8 (S9b) at `research/c-series` c9ae489, with §1a (including the
erratum), §1b–§1c, §2a, §9 and fixtures F68–F73. No C5 code is imported, executed or copied. The C5 printed numbers
(`c5_proc_out.txt` A) are comparison targets only; the parity oracle is agent A's S9a LP.

Files:
* `training/s9_augmented.py`: the augmented game, continuation evaluator, deployment, blueprints, audit;
* `training/s9b_parity.py`: writes `results/s9/s9b/parity.json`;
* `training/test_s9_augmented.py`: invariant and parity tests (12 tests, about 6 s).

Run: `cd training && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python s9b_parity.py`
(about 31 s), and `python -m pytest -q test_s9_augmented.py test_s9_resolve.py test_s9_reference.py` (27 tests, about 11 s).

## 1. Engine choice

The augmented game is written as **game rules** (`AugmentedRules`: `root`, `units`, `edges(state, public_only)`,
`negamix_rules.State`). The repository's `negamix_implicit.ImplicitGame` wraps them. The repository's
`four_quadrant_cfr.procedural_round` then runs the CFR+/PDCFR+ schedules of `cfr_optimizer` (`apply_seat`, alternating
seats) **unchanged**. No optimizer code is modified, added or duplicated.

* `AugmentedGame` is an `ImplicitGame` subclass for two reasons only: a 256-wide path radix (as `Kuhn13Procedural`)
  and a counting `child` override.
* `s9_procedural.py` (agent B, carried in 6e8ba06) is **not** used by S9b. It is not needed: the preferred route
  works. Its test file lost only its native-module check (this base has no `native_provider`); the
  repository best-response cross-check stays.
* R-PDCFR+ does not exist in this repository and is not run.

## 2. Construction (§1a)

* **Frontier.** The first history whose public state satisfies the predicate (terminal histories stay terminal):
  * KP: after the searcher's first action (public length 1 for s=0, 2 for s=1);
  * RPS*: after P0's hidden move.
* **Types.** J_p = p's full original information at the frontier: (public state, private card, own action sequence).
  The private state is included even if p has not acted (the erratum). KP3/KP13 s=0: 6/26 rival types, each with a
  single card (F73 test).
* **Artificial nodes** per frontier history h:
  * the searcher's node at (s, J_s), choosing k ∈ P(J_s);
  * then the rival's node at (o, J_o), choosing j ∈ W(J_o);
  * then a terminal with payoff v(h; k, j).
  * One-option nodes are elided.
* **Information keys.** ImplicitGame keys are (public path, private channel).
  * Artificial nodes get their own public paths: h's path plus markers that do not depend on k or j.
  * Channels are interned original information keys.
  * So the rival's key never contains k, and the searcher's never contains j.
  * Each new infoset refines only its owner's information and its own past choice. ImplicitGame raises on
    imperfect recall.
* **Continuation evaluator.** `Continuation(h, k, j)` is an exact traversal of the original game below h under
  (π_k, τ_j), with chance enumerated, cached by (h, k, j).
* **Portfolio** (the fixtures' definition): the blueprint plus one variant per action-label group.
  * The groups are each non-aggressive label and {b, r}. Labels are collected over all of the searcher's infosets.
  * Each variant has the group's probabilities ×5 at the type's continuation infosets, renormalized.
  * KP s=0 gives 4 members per type, including one duplicate of the blueprint (the 'b' group is absent at
    check–bet). Types without own continuation have one empty plan.
  * Witnesses are {bp} (the rival blueprint continuation) or complete (all pure plans of the type; 2 in KP).
* **Deployment (§2a).**
  * The prefix uses the averaged behaviour.
  * The continuation is the realization-weighted mixture with weights λ̄(k | J_s).
  * The zero-reach completion is the blueprint, and the completed-row count is recorded: 0 in every run here.
* **Blueprints.** The C5 definition, reimplemented: (1 − ε)·minimax + ε·Dirichlet(1) per infoset, P0's infosets then
  P1's, in discovery order, from `default_rng(100 + seed)`, with seed 0.
  * The minimax comes from our own LP.
  * Identical to agent A's `s9_blueprints.profile` to 1.3e-15.

## 3. Fixtures

| ID | Target | Ours | Tolerance | Status |
|---|---|---|---|---|
| F68 | rival key excludes k, searcher key excludes j; perfect recall | audit passes (KP3, KP13); rival infosets contain every k; leaky variants (k or the searcher's card in the rival key) are detected | exact | reproduced |
| F69 | PDCFR+ average R − V_R* ≤ 1e-4 at T ≤ 1000 (RPS*, KP3), T ≤ 100 (KP13, single witness) | RPS* 0 / 3.3e-14; KP3 ≤ 1.8e-5 (max over 6 runs); KP13 {bp} 4.8e-13 (s=0), 6.3e-6 (s=1) | 1e-4 | reproduced |
| F69 (report) | KP13 complete, T = 100 | s=0 **1.5e-4** (C5 1.5e-4), s=1 1.0e-7 | — | reported, above 1e-4 as in C5 |
| F70 | ledger closes ≤ 1e-12; KP13 s=0 strong {bp}: missing > 0.1, restricted error < 1e-9 | closure ≤ 5.6e-17 on all 64 checkpoints (both optimizers); missing +0.10377, restricted 4.8e-13 | stated | reproduced |
| F71 | realization weighting = mixture value (≤ 1e-12) on 20 rivals; naive 0.75 vs 0.50 | KP3 s=0 4-member portfolio: ≤ 1e-12 on 20 rivals, and E(deployed) = R(avg); minimal counterexample 0.75 / 0.75 / 0.50, shared support 0.70 / 0.70 / 0.50 | 1e-12 | reproduced |
| F72 | zero-reach completion invariant, recorded | values unchanged under two completions; completed rows listed | 1e-15 | reproduced |
| F73 | types contain the private state | KP3: 6 rival types, KP13: 26 rival types, one card each | exact | reproduced |
| F74–F80 | S9c and later, Leduc | — | — | out of scope |

Note on F71 for KP3: each Kuhn searcher type has a single continuation infoset, so naive averaging and realization
weighting coincide there. The naive failure is shown on the explicit two-level fixture. The Leduc four-member
variant of F71 is out of scope.

## 4. Oracle agreement

| Quantity | Max disagreement over the 12 instance/witness pairs |
|---|---|
| V_R*: A's `augmented_lp` vs A's `s9_lp.Frontier.solve` vs our augmented-game LP | 1.7e-16 |
| blueprint: ours vs `s9_blueprints.profile` | 1.3e-15 |
| reconstructed E: ours vs A's `exact_E` | 1.7e-16 |
| reconstructed E: ours vs `generic_neural_tree.best_responses` | 5.6e-17 |

## 5. Parity: R − V_R* (average / current), PDCFR+ and CFR+

R is the rival's best response in the augmented game (repository `ImplicitGame.best_responses`). E is the rival's
exact best response in the original game against the reconstructed average. The average is deployed.

| Instance | W | V_R* | algo | T: R−V_R* avg / cur | E (avg, deployed) |
|---|---|---|---|---|---|
| RPS* s=0 eps=0.3 | {bp} | -0.535212 | cfr+ | 10: 1.2e-03 / 0.0e+00 · 100: 1.3e-05 / 0.0e+00 · 1000: 1.3e-07 / 0.0e+00 | -0.000002 |
| RPS* s=0 eps=0.3 | {bp} | -0.535212 | pdcfr+ | 10: 1.2e-06 / 0.0e+00 · 100: 1.5e-12 / 0.0e+00 · 1000: 0.0e+00 / 0.0e+00 | -0.000000 |
| RPS* s=0 eps=0.3 | complete | -0.500000 | cfr+ | 10: 1.5e-02 / 6.1e-02 · 100: 1.5e-03 / 3.9e-02 · 1000: 1.2e-04 / 1.9e-02 | -0.499877 |
| RPS* s=0 eps=0.3 | complete | -0.500000 | pdcfr+ | 10: 8.7e-03 / 6.3e-02 · 100: 3.1e-08 / 1.6e-09 · 1000: 3.3e-14 / 0.0e+00 | -0.500000 |
| KP3 s=0 eps=0.03 | {bp} | 0.036669 | cfr+ | 10: 9.3e-04 / -2.8e-17 · 100: 1.0e-05 / -2.8e-17 · 1000: 1.0e-07 / -2.8e-17 | 0.454571 |
| KP3 s=0 eps=0.03 | {bp} | 0.036669 | pdcfr+ | 10: 1.2e-06 / -2.8e-17 · 100: 1.6e-12 / -2.8e-17 · 1000: -1.4e-17 / -2.8e-17 | 0.454573 |
| KP3 s=0 eps=0.03 | complete | 0.055574 | cfr+ | 10: 3.6e-02 / 5.7e-02 · 100: 1.4e-03 / 5.2e-02 · 1000: 2.4e-04 / 5.8e-06 | 0.055814 |
| KP3 s=0 eps=0.03 | complete | 0.055574 | pdcfr+ | 10: 1.6e-02 / 3.4e-02 · 100: 4.1e-04 / 4.0e-04 · 1000: 1.8e-05 / 1.0e-04 | 0.055591 |
| KP3 s=0 eps=0.3 | {bp} | -0.148290 | cfr+ | 10: 5.6e-03 / 0.0e+00 · 100: 6.1e-05 / 0.0e+00 · 1000: 6.1e-07 / 0.0e+00 | 0.499998 |
| KP3 s=0 eps=0.3 | {bp} | -0.148290 | pdcfr+ | 10: 1.7e-05 / 0.0e+00 · 100: 2.1e-11 / 0.0e+00 · 1000: 5.6e-17 / 0.0e+00 | 0.500000 |
| KP3 s=0 eps=0.3 | complete | 0.055752 | cfr+ | 10: 2.2e-02 / 2.2e-02 · 100: 4.2e-04 / 4.8e-03 · 1000: 5.7e-06 / 5.6e-04 | 0.055758 |
| KP3 s=0 eps=0.3 | complete | 0.055752 | pdcfr+ | 10: 2.7e-02 / 1.6e-02 · 100: 3.7e-05 / 1.0e-03 · 1000: 2.4e-06 / 9.7e-04 | 0.055755 |
| KP3 s=1 eps=0.03 | {bp} | -0.061489 | cfr+ | 10: 1.5e-02 / 4.3e-02 · 100: 1.8e-04 / 9.8e-05 · 1000: 2.0e-06 / 9.4e-05 | 0.060648 |
| KP3 s=1 eps=0.03 | {bp} | -0.061489 | pdcfr+ | 10: 6.7e-04 / 1.8e-04 · 100: 4.9e-06 / 1.1e-04 · 1000: 6.3e-10 / -2.2e-16 | 0.060675 |
| KP3 s=1 eps=0.03 | complete | -0.055556 | cfr+ | 10: 3.8e-02 / 3.5e-02 · 100: 7.4e-04 / 4.0e-02 · 1000: 4.9e-05 / 7.4e-03 | -0.055506 |
| KP3 s=1 eps=0.03 | complete | -0.055556 | pdcfr+ | 10: 2.6e-02 / 6.4e-02 · 100: 6.7e-08 / 1.2e-09 · 1000: 6.9e-14 / 5.6e-17 | -0.055556 |
| KP13 s=0 eps=0.03 | {bp} | 0.054355 | cfr+ | 10: 1.5e-03 / -3.9e-16 · 100: 1.6e-05 / -3.9e-16 | 0.158130 |
| KP13 s=0 eps=0.03 | {bp} | 0.054355 | pdcfr+ | 10: 3.7e-07 / -3.9e-16 · 100: 4.8e-13 / -3.9e-16 | 0.158124 |
| KP13 s=0 eps=0.03 | complete | 0.064213 | cfr+ | 10: 1.5e-02 / 7.5e-03 · 100: 2.2e-04 / 4.4e-05 | 0.064434 |
| KP13 s=0 eps=0.03 | complete | 0.064213 | pdcfr+ | 10: 1.7e-02 / 1.0e-02 · 100: 1.5e-04 / 1.6e-04 | 0.064360 |
| KP13 s=1 eps=0.3 | {bp} | -0.086275 | cfr+ | 10: 1.1e-02 / 2.5e-03 · 100: 2.0e-04 / 7.4e-04 | 0.024763 |
| KP13 s=1 eps=0.3 | {bp} | -0.086275 | pdcfr+ | 10: 2.1e-03 / 6.7e-04 · 100: 6.3e-06 / 2.4e-05 | 0.024905 |
| KP13 s=1 eps=0.3 | complete | -0.064103 | cfr+ | 10: 1.7e-02 / 2.2e-03 · 100: 1.9e-04 / 4.0e-03 | -0.063908 |
| KP13 s=1 eps=0.3 | complete | -0.064103 | pdcfr+ | 10: 1.8e-02 / 5.6e-02 · 100: 1.0e-07 / 2.9e-14 | -0.064102 |

Agreement with c5_proc A's printed values:
* **Every checkpoint agrees** (average and current, CFR+ and PDCFR+):
  * RPS* ({bp}, complete);
  * KP3 s=0 ε .03 ({bp}, complete);
  * KP3 s=0 ε .3 {bp};
  * KP3 s=0 ε .3 complete, PDCFR+ and CFR+ at T ≤ 100;
  * KP13 s=0 {bp}.
* The exceptions are findings 1 and 2.

## 6. Ledger at the PDCFR+ average (§1c)

U = E: the certificate is the exact original-game best response, so the certification looseness is 0 by
construction. V_P* and V* come from agent A's LP.

| Instance | W | T | E | E−R missing | R−V_R* | V_P*−V_R* | V_P*−V* | closure |
|---|---|---|---|---|---|---|---|---|
| RPS* s=0 eps=0.3 | {bp} | 10 | -0.000024 | +5.3519e-01 | +1.2e-06 | +3.5212e-02 | +0.00e+00 | 6e-17 |
| RPS* s=0 eps=0.3 | {bp} | 100 | -0.000000 | +5.3521e-01 | +1.5e-12 | +3.5212e-02 | +0.00e+00 | 0e+00 |
| RPS* s=0 eps=0.3 | {bp} | 1000 | -0.000000 | +5.3521e-01 | +0.0e+00 | +3.5212e-02 | +0.00e+00 | 6e-17 |
| RPS* s=0 eps=0.3 | complete | 10 | -0.491305 | +0.0000e+00 | +8.7e-03 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| RPS* s=0 eps=0.3 | complete | 100 | -0.500000 | +0.0000e+00 | +3.1e-08 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| RPS* s=0 eps=0.3 | complete | 1000 | -0.500000 | +0.0000e+00 | +3.3e-14 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| KP3 s=0 eps=0.03 | {bp} | 10 | 0.454531 | +4.1786e-01 | +1.2e-06 | +1.8905e-02 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.03 | {bp} | 100 | 0.454573 | +4.1790e-01 | +1.6e-12 | +1.8905e-02 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.03 | {bp} | 1000 | 0.454573 | +4.1790e-01 | -1.4e-17 | +1.8905e-02 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.03 | complete | 10 | 0.071952 | -6.9389e-17 | +1.6e-02 | +0.0000e+00 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.03 | complete | 100 | 0.055987 | -5.5511e-17 | +4.1e-04 | +0.0000e+00 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.03 | complete | 1000 | 0.055591 | -1.3878e-17 | +1.8e-05 | +0.0000e+00 | +1.83e-05 | 0e+00 |
| KP3 s=0 eps=0.3 | {bp} | 10 | 0.499914 | +6.4819e-01 | +1.7e-05 | +2.0404e-01 | +1.97e-04 | 6e-17 |
| KP3 s=0 eps=0.3 | {bp} | 100 | 0.500000 | +6.4829e-01 | +2.1e-11 | +2.0404e-01 | +1.97e-04 | 6e-17 |
| KP3 s=0 eps=0.3 | {bp} | 1000 | 0.500000 | +6.4829e-01 | +5.6e-17 | +2.0404e-01 | +1.97e-04 | 6e-17 |
| KP3 s=0 eps=0.3 | complete | 10 | 0.083235 | +0.0000e+00 | +2.7e-02 | -8.3267e-17 | +1.97e-04 | 0e+00 |
| KP3 s=0 eps=0.3 | complete | 100 | 0.055789 | -4.1633e-17 | +3.7e-05 | -8.3267e-17 | +1.97e-04 | 0e+00 |
| KP3 s=0 eps=0.3 | complete | 1000 | 0.055755 | +0.0000e+00 | +2.4e-06 | -8.3267e-17 | +1.97e-04 | 0e+00 |
| KP3 s=1 eps=0.03 | {bp} | 10 | 0.027925 | +8.8743e-02 | +6.7e-04 | +5.9339e-03 | +0.00e+00 | 0e+00 |
| KP3 s=1 eps=0.03 | {bp} | 100 | 0.060685 | +1.2217e-01 | +4.9e-06 | +5.9339e-03 | +0.00e+00 | 0e+00 |
| KP3 s=1 eps=0.03 | {bp} | 1000 | 0.060675 | +1.2216e-01 | +6.3e-10 | +5.9339e-03 | +0.00e+00 | 0e+00 |
| KP3 s=1 eps=0.03 | complete | 10 | -0.029752 | +0.0000e+00 | +2.6e-02 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| KP3 s=1 eps=0.03 | complete | 100 | -0.055555 | +0.0000e+00 | +6.7e-08 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| KP3 s=1 eps=0.03 | complete | 1000 | -0.055556 | +0.0000e+00 | +6.9e-14 | +0.0000e+00 | +0.00e+00 | 0e+00 |
| KP13 s=0 eps=0.03 | {bp} | 10 | 0.158124 | +1.0377e-01 | +3.7e-07 | +9.8585e-03 | +1.11e-04 | 0e+00 |
| KP13 s=0 eps=0.03 | {bp} | 100 | 0.158124 | +1.0377e-01 | +4.8e-13 | +9.8585e-03 | +1.11e-04 | 0e+00 |
| KP13 s=0 eps=0.03 | complete | 10 | 0.081446 | +0.0000e+00 | +1.7e-02 | -5.5511e-17 | +1.11e-04 | 0e+00 |
| KP13 s=0 eps=0.03 | complete | 100 | 0.064360 | +1.3878e-17 | +1.5e-04 | -5.5511e-17 | +1.11e-04 | 0e+00 |
| KP13 s=1 eps=0.3 | {bp} | 10 | 0.033473 | +1.1761e-01 | +2.1e-03 | +2.2172e-02 | +0.00e+00 | 0e+00 |
| KP13 s=1 eps=0.3 | {bp} | 100 | 0.024905 | +1.1117e-01 | +6.3e-06 | +2.2172e-02 | +0.00e+00 | 0e+00 |
| KP13 s=1 eps=0.3 | complete | 10 | -0.045954 | +0.0000e+00 | +1.8e-02 | +0.0000e+00 | +0.00e+00 | 0e+00 |

* The terms −8.3e-17 and −5.6e-17 are numerical zeros; there is no sign flip beyond 1e-16.
* **F70 line:** the augmented-game regret drives [R − V_R*] to 4.8e-13. The deployed strategy (E 0.1581, against the
  blueprint's E_bp 0.0711) is still worse than the blueprint, because the missing-continuation term is +0.1038.

## 7. Work counters (PDCFR+, last checkpoint; CFR+ is identical)

* History visits are the optimizer traversals' node visits: two root visits per round plus every `child` call, split
  by node tag.
  * *prefix* counts original histories above the frontier, chance included;
  * *frontier* counts artificial nodes and frontier terminals.
* Regret rows count one update per infoset row per round.
* All continuation fills happen when the game is built, because ImplicitGame's discovery pass expands every node once.
  Every optimizer round is then served by cache hits (0 fills during rounds).
* Evaluations (best responses, deployment) run on a separate counter and are excluded.

| Instance | W | aug. rows | setup: fills / hits / fill histories | T | prefix visits | frontier visits | regret rows | cache hits | optimizer s |
|---|---|---|---|---|---|---|---|---|---|
| RPS* s=0 eps=0.3 | {bp} | 1 | 3 / 3 / 12 | 1000 | 2000 | 6000 | 1000 | 6000 | 0.1 |
| RPS* s=0 eps=0.3 | complete | 2 | 9 / 9 / 18 | 1000 | 2000 | 24000 | 2000 | 18000 | 0.2 |
| KP3 s=0 eps=0.03 | {bp} | 6 | 30 / 30 / 138 | 1000 | 14000 | 72000 | 6000 | 60000 | 0.5 |
| KP3 s=0 eps=0.03 | complete | 12 | 60 / 60 / 168 | 1000 | 14000 | 192000 | 12000 | 120000 | 1.1 |
| KP3 s=0 eps=0.3 | {bp} | 6 | 30 / 30 / 138 | 1000 | 14000 | 72000 | 6000 | 60000 | 0.5 |
| KP3 s=0 eps=0.3 | complete | 12 | 60 / 60 / 168 | 1000 | 14000 | 192000 | 12000 | 120000 | 1.1 |
| KP3 s=1 eps=0.03 | {bp} | 9 | 6 / 6 / 18 | 1000 | 74000 | 12000 | 9000 | 12000 | 0.6 |
| KP3 s=1 eps=0.03 | complete | 12 | 12 / 12 / 24 | 1000 | 74000 | 36000 | 12000 | 24000 | 0.8 |
| KP13 s=0 eps=0.03 | {bp} | 26 | 780 / 780 / 3588 | 100 | 31400 | 187200 | 2600 | 156000 | 1.1 |
| KP13 s=0 eps=0.03 | complete | 52 | 1560 / 1560 / 4368 | 100 | 31400 | 499200 | 5200 | 312000 | 2.6 |
| KP13 s=1 eps=0.3 | {bp} | 39 | 156 / 156 / 468 | 100 | 187400 | 31200 | 3900 | 31200 | 1.5 |
| KP13 s=1 eps=0.3 | complete | 52 | 312 / 312 / 624 | 100 | 187400 | 93600 | 5200 | 62400 | 2.0 |

The optimizer seconds are Python wall time on a shared host. They are not performance claims.

## 8. Findings (disagreements with c5_proc A)

**Finding 1: KP13 s=1 ε 0.3, witnesses {bp}.**
* *Numbers:* our V_R* is −0.0862747 (agent A's two LPs and ours agree to 1e-16); C5 prints −0.0879, so
  |diff| = 1.6e-3.
* *Downstream:* our missing gap is +0.1112 (C5 +0.1129), rival optimism +0.0222 (C5 +0.0238), E 0.0249 (C5 0.0250).
* *Same mechanism on KP13 s=0 ε .03:*
  * portfolio term 1.11e-4 (C5 1.02e-4);
  * E with {bp} 0.15812 (C5 0.1584);
  * missing gap +0.10377 (C5 +0.1041);
  * the complete-witness CFR+ and PDCFR+ trajectories differ slightly at T = 10 (for example, PDCFR+ current
    1.0e-2 against 1.1e-2).
* *Minimal instance:* KP13, seed 0, P0 blueprint at ε 0.3, s=1, witnesses {bp}.
* *Diagnosis (labelled as diagnosis):* the KP13 P0 equilibrium is not unique, and the blueprint inherits the LP
  vertex.
  * Six optimal P0 vertices, each with BR_1 = V* to 1e-9, give V_R*({bp}, s=1) between −0.0863 and −0.0740.
  * Across those vertices E_bp(s=1) is unchanged (0.04918), and E_bp(s=0, ε .03) moves only between 0.0689 and
    0.0720.
  * Our vertex, which is also agent A's, matches C5's E_bp at 4 decimals but evidently not C5's P0 blueprint.
  * This was checked on our side only. Confirming it would mean running C5's equilibrium, which is not allowed here.

**Finding 2: average iterate of the second-moving searcher.**
* *Numbers (current iterates agree at every checkpoint):*

  | Instance | ours (avg) | C5 (avg) |
  |---|---|---|
  | KP3 s=1 ε .03 {bp}, CFR+ | 1.5e-2 / 1.8e-4 / 2.0e-6 | 1.2e-2 / 1.4e-4 / 1.6e-6 |
  | KP3 s=1 ε .03 complete, CFR+ | 3.8e-2 / 7.4e-4 / 4.9e-5 | 3.4e-2 / 1.0e-3 / 5.2e-5 |
  | KP3 s=1 ε .03 complete, PDCFR+ | 2.6e-2 / 6.7e-8 / 6.9e-14 | 3.5e-2 / 6.3e-8 / 6.5e-14 |
  | KP13 s=1 ε .3 complete, CFR+ | 1.7e-2 / 1.9e-4 | 1.4e-2 / 1.7e-4 |

* *Minor:* KP3 s=0 ε .3 complete, CFR+ at T = 1000: 5.7e-6 / 5.6e-4 against 3.9e-6 / 5.9e-4.
* The PDCFR+ averages for s=1 {bp} agree, and all s=0 averages agree.
* *Controlled experiment* (`training/s9b_averaging.py`, results in `results/s9/s9b/averaging.json`, 32 s):
  * The engine runs unchanged. Alongside it, the script keeps 57 candidate averages built from the same iterate
    sequence, and scores each one's R − V_R* against C5's printed averages at two significant digits.
  * The candidates combine:
    * the iterate: the seat's policy before or after its own update in round t;
    * the weight t^γ, with γ ∈ {schedule (1 for CFR+, 5 for PDCFR+), 0, 1, 2};
    * seat 1's clock: t, t − 1 or t + 1;
    * the reach weighting: own reach (pre- or post-update, crossed with the iterate), none (a behavioural
      average), or the full chance × both-players reach (taken at round start, or in seat 1's own traversal after
      seat 0's update).
  * The engine's convention (pre-update iterate, schedule γ, own pre-update reach) matches the most cases, 6 of 12:
    all five s=0 cases except one, plus KP3 s=1 {bp} PDCFR+.
  * **No candidate matches** any of the other six: KP3 s=1 {bp} CFR+; KP3 s=1 complete, CFR+ and PDCFR+; KP13 s=1
    complete, CFR+ and PDCFR+; KP3 s=0 ε .3 complete CFR+.
* *Diagnosis (labelled as diagnosis):*
  * The s=1 current iterates agree with C5 at every printed checkpoint. For example, KP3 s=1 {bp} CFR+ gives
    4.3e-2 / 9.8e-5 / 9.4e-5 for both. So the iterate sequence is the same, and the difference is in what C5
    accumulates or reports as the s=1 average.
  * That difference is not a weighting, iterate-timing, clock or reach convention in the family tested. The
    remaining explanations (a different average-infoset granularity for a second-moving searcher, or a different
    averaged object) cannot be tested without reading C5's solver, which the independence rule forbids.
  * KP3 s=0 ε .3 complete CFR+ at T = 1000 is a different case: its *current* iterate also differs (5.6e-4 against
    5.9e-4), so the iterate sequences have diverged. The likely cause is round-off or tie-breaking after 1000 CFR+
    rounds. This is a diagnosis, not verified.
* The engine convention was not changed.
* Acceptance F69 is unaffected. F69 is checked on R − V_R* of the repository's own average, which converges on every
  complete-witness instance (§5). Finding 2 changes only the C5 comparison column, not any acceptance.

## 9. Limitations

* Only the seed-0 instances of §1c are covered. Leduc and F74–F80 are out of scope.
* R-PDCFR+ is not in the repository, so it is not run.
* Counters are Python-side and count depth-first-equivalent work. Timings are not native performance claims.
* The complete-witness enumeration is the full reduced pure-plan set. That is fine for KP (2 plans per type), but it
  is not a scalable witness generator (S9c).
