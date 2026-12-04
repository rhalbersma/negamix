<!-- SPDX-License-Identifier: BSL-1.0 -->
# S9b — procedural tabular CFR+/PDCFR+ parity on the augmented game

Contract: `docs/c5-procedural-frontier.md` §8 (S9b) at `research/c-series` c9ae489, with §1a (including the
erratum), §1b–§1c, §2a, §9 and fixtures F68–F73. No C5 code is imported, executed or copied. The C5 printed numbers
(`c5_proc_out.txt` A) are comparison targets only; the parity oracle is agent A's S9a LP.

Files:
* `training/s9_augmented.py`: the augmented game, continuation evaluator, deployment, blueprints, audit;
* `training/s9b_parity.py`: writes `results/s9/s9b/parity.json` (both blueprint equilibrium vertices);
* `training/s9b_vectors.py`: writes `results/s9/s9b/vectors.json` (the C5 comparison at printed precision under both
  vertices, the vector-independent invariants, and the classification; §9);
* `training/s9b_averaging.py`: writes `results/s9/s9b/averaging.json` (the earlier finding-2 search, superseded by §11);
* `training/s9b_c5_trajectory.py`: writes `results/s9/s9b/c5_trajectory_compare.json` (§11, C5's trajectories as data);
* `training/s9b_duplicates.py`: writes `results/s9/s9b/duplicates.json` (finding 3: duplicated portfolios);
* `training/test_s9_augmented.py`: invariant, parity and vector tests.

Run: `cd training && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python s9b_parity.py`
(about 55 s for both vertices), then `python s9b_vectors.py` (about 30 s), and
`python -m pytest -q test_s9_augmented.py test_s9_resolve.py test_s9_reference.py` (41 tests, about 30 s).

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
exact best response in the original game against the reconstructed average. The average is deployed. The table
uses our equilibrium vertex (eq 'ours'); §9 gives the C5-vertex numbers where they differ.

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
  * KP13 s=0 {bp} under C5's vertex. Under ours, PDCFR+ at T = 10 is 3.7e-7 against 3.8e-7.
* The exceptions are findings 1–3. Finding 1 disappears under C5's vertex (§9).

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

Every checkpoint in `parity.json` records these counters cumulatively: prefix / frontier visits, regret rows, cache
fills / hits / fill histories and chance outcomes, plus the setup counters. That is 376 checkpoints over 72
records.

The counters depend only on the augmented game's structure. They are identical across seeds, strengths and both
equilibrium vertices for each (game, s, witnesses), so this table covers the extension in §10 as well. The
extension's RPS* ε .03, KP3 s=1 ε .3, KP13 s=0 ε .3 and KP13 s=1 ε .03 have the counters of their ε-sibling rows.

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
  * **Confirmed with C5's vertex, read as data** (agent A's mapper, §9). With that vertex, every LP and ledger
    quantity of both KP13 instances agrees with c5_proc A at its printed precision:
    * V_R* −0.0878813 (C5 −0.0879);
    * rival optimism +0.0237787 (C5 +0.0238);
    * missing gap +0.112913 (C5 +0.1129);
    * E 0.025034 (C5 0.0250);
    * for KP13 s=0 ε .03 {bp}: E 0.158441 (C5 0.1584), missing gap +0.104128 (C5 +0.1041), portfolio
      1.02094e-4 (C5 1.02e-04), and V_R* 0.0543129 (C5 0.0543; ours 0.0543549).
  * Finding 1 is therefore blueprint dependence, not an engine or LP disagreement. Targets are not rebased: the
    repository default remains our vertex.

**Finding 2: average iterate of the second-moving searcher. Resolved: a C5 averaging convention, not a defect in
our engine.**
* *Numbers (the current iterates agree at every checkpoint):*

  | Instance | ours (avg) | C5 (avg) |
  |---|---|---|
  | KP3 s=1 ε .03 {bp}, CFR+ | 1.5e-2 / 1.8e-4 / 2.0e-6 | 1.2e-2 / 1.4e-4 / 1.6e-6 |
  | KP3 s=1 ε .03 complete, CFR+ | 3.8e-2 / 7.4e-4 / 4.9e-5 | 3.4e-2 / 1.0e-3 / 5.2e-5 |
  | KP3 s=1 ε .03 complete, PDCFR+ | 2.6e-2 / 6.7e-8 / 6.9e-14 | 3.5e-2 / 6.3e-8 / 6.5e-14 |
  | KP13 s=1 ε .3 complete, CFR+ | 1.7e-2 / 1.9e-4 | 1.4e-2 / 1.7e-4 |

* *Mechanism (confirmed on C5's recorded data, §11).*
  * C5's walk for seat i prunes every subtree entered through an action of the **other** seat that has probability
    exactly 0. Seat 1's walk sees seat 0's already-updated policy.
  * C5 adds w_t · π_own · σ(I) to the average **once per visited history** of I. Its average weight is therefore
    w_t · π_own(I) · n_t(I), where n_t(I) is the number of histories of I that are not pruned.
  * Our engine, like the sequence-form average, adds w_t · π_own(I) · σ(I) once per infoset.
* *Reproduction.* `s9b_c5_trajectory.py` applies C5's rule to **our own** iterate sequence. It recounts n_t(I) from
  our policies, which reproduces C5's acc_events at every (t, infoset) cell of the 13 runs without an iterate
  divergence: 36,600 cells, with 0 differences.
  The result reproduces C5's average metrics:
  * to ≤ 1.3e-15 on all 12 runs whose iterates agree to round-off: every s=1 instance, both algorithms, and the
    s=0 {bp} instances;
  * on KP3 s=0 ε .3 complete PDCFR+ (1.8e-16), and on CFR+ through T = 100;
  * where our iterates diverge from C5's (finding 3, and KP3 s=0 ε .3 complete CFR+ after t = 92), the rule
    reproduces C5's average only up to that divergence.
  * Our own convention leaves the averages different by up to 29 % (KP3 s=1 complete CFR+ at T = 100: 7.43e-4
    against 1.049e-3; KP3 s=1 {bp} CFR+ at T = 10: 1.493e-2 against 1.198e-2).
  * `test_c5_averaging_rule_reproduces_printed_metrics` checks this to 1e-15.
* *Minimal instance:* KP3 s=1 ε .03 {bp}, CFR+, t = 1, infoset P1 holding card 1 after a check.
  * Seat 0's t = 1 CFR+ update puts probability exactly 0 on check for P0 holding card 0 or 2, so both histories of
    that P1 infoset are pruned in seat 1's walk.
  * C5 adds 0 to P1's average there. We add w_1 · σ = (0.5, 0.5).
* *Why it differs from realization-weighted averaging.*
  * The regret bound applies to the w-weighted average of the **realization plans**. Its behaviour at I is
    Σ_t w_t π_own,t(I) σ_t(I) / Σ_t w_t π_own,t(I), which has no opponent term.
  * C5's weight carries the extra, time-varying factor n_t(I), an opponent-support count. The resulting behaviour is
    not the behaviour of any fixed-weight average of the iterates' realization plans, so the folk-theorem guarantee
    does not cover it as stated.
  * A **constant** factor per infoset would cancel in the normalisation. Only the time variation of n_t(I) matters,
    and n_t(I) varies only when some opponent action probability on a path into I is **exactly 0**.
  * Exact zeros are frequent under CFR+ and PDCFR+, because regret matching on clipped regrets assigns 0 to every
    action with non-positive regret. This is why the s=1 averages (the second-moving seat, whose walk sees seat 0's
    fresh zeros) differ while all the current iterates agree.
  * For the s=0 searcher no opponent action precedes its infosets in these instances, so n_t(I) is constant and the
    two conventions give identical searcher averages.
* *Regret-side counterpart (PDCFR+ only):* an infoset with n_t(I) = 0 is not updated at all by C5 (R and Z frozen,
  §11), whereas our engine applies the discount with a zero gain. This changes our policy only at
  zero-opponent-reach infosets (KP3 s=1 {bp}: [1, 1, 'b'], up to 0.019). It moves no printed metric
  (|Δcur| ≤ 1.1e-16).
* *Engine unchanged.* F69 and all S9b acceptances are evaluated with our realization-weighted convention.
* *KP3 s=0 ε .3 complete CFR+ at T = 1000 (the "minor" row):* this is iterate divergence through round-off growth
  (first relative difference > 1e-9 at t = 92), not averaging.
  * C5's own recorded rerun of this instance gives 4.06e-6 / 6.71e-4, against its printed 3.9e-6 / 5.9e-4. So C5
    does not reproduce itself here across environments either.
  * The earlier convention search (`s9b_averaging.py`, 57 candidates, no match) is superseded. Its candidates all
    lacked the opponent-support factor.

**Finding 3: KP13 s=0 ε .03 complete, CFR+ trajectory. Resolved: an exact payoff tie at t = 1, broken by round-off.
The cause is not portfolio multiplicity.**
* *Numbers (C5's vertex; the LP quantities agree):*
  * CFR+ avg / cur, ours against C5: 1.5e-2 / 6.1e-3 against 1.4e-2 / 1.9e-2 at T = 10, and 2.1e-4 / 1.5e-4
    against 2.3e-4 / 9.8e-5 at T = 100.
  * PDCFR+ agrees at 2 digits (1.8e-2 / 1.1e-2 and 1.5e-4 / 1.5e-4), but not at 3 (ledger optimization 1.518e-4
    against 1.51e-04).
* *Our portfolio is C5's.* The key map (§11) matches every member of every type to C5's ordered portfolio, to
  ≤ 2.2e-16 and with the same 9 duplicated members on 9 of the 26 types (C5's `exact_duplicate_pairs_on_type`). The
  earlier multiplicity hypothesis is withdrawn; the scratch probe's closeness to C5 after de-duplication was
  coincidental.
* *First divergence (§11):* t = 1, field pol, frontier row ('F', 0, (3, 'c')), i.e. P0 holding card 3 after a check.
  * Ours: (0.4, 0.2, 0, 0.4). C5: (0, 0.707, 0.293, 0).
  * At t = 1 the rival's complete-witness mix is uniform. The four members differ only in P0's call/fold at 'cb'.
    With card 3 of 13, P0 beats exactly 3 of the 12 rival cards, so EV(call) = 2 · 3/12 − 2 · 9/12 = −1 = EV(fold).
  * All four members are tied exactly. Their regrets are pure round-off: ours (1.4e-17, 6.9e-18, 0, 1.4e-17), C5's
    (0, 1.3e-17, 5.2e-18, 0).
  * CFR+ and PDCFR+ normalise that noise into an O(1) policy. The tie-break differs because the noise does.
* *Controlled check with C5's exact member floats* (`c5_floats=True`: the manifest's member behaviours replace ours,
  which differ by ≤ 2.2e-16 because the blueprint mix is the same formula evaluated in a different order):
  * The t = 1 tie-break still differs (summation order).
  * Under CFR+ the difference then stays confined to that row at t = 1. Our CFR+ reproduces C5's printed current
    metrics to ≤ 3.2e-15, and, with C5's averaging rule (finding 2), its average metrics to ≤ 9.7e-17 at T = 10
    and 100.
  * With our own floats the CFR+ divergence spreads to 27 rows (35 under PDCFR+ with either float source).
  * PDCFR+ stays sensitive with either float source (agreement at 2 digits).
  * So the residual is round-off at an exact tie, not a convention.
* The LP quantities, V_R* and the restricted optimum do not depend on any of this, so the parity acceptance is
  unaffected. The engine is unchanged.

**Duplicated portfolios: value invariance, trajectory non-invariance** (`training/s9b_duplicates.py`,
`results/s9/s9b/duplicates.json`, 28 s). Every instance with exact duplicates is included: KP13 s=0 ε .03 and KP3
s=0 ε .3, {bp} and complete. The three representations:
* (a) the ordered portfolio with duplicates, which is C5's;
* (b) the de-duplicated portfolio;
* (c) (a)'s augmented game started from an explicit initial policy in which every *distinct* plan has (b)'s mass,
  1 / #distinct split equally among its copies. Regrets and averages start at zero, and the state is passed to
  `run(..., state=...)`.

On (c), and why the full version needs an engine change:
* Only the t = 1 iterate can be matched without changing the engine. From t = 2 on, copies have identical values and
  hence identical regrets, so regret matching gives a plan with m copies m times the share of its (b) counterpart.
  The all-zero fallback is also uniform over copies.
* Matching (b)'s aggregate mass at every t would need regret matching per distinct plan, a change of the update
  rule. (c) is therefore reported as the closest engine-preserving variant.

| Instance | algo | rep. | V_R* | R − V_R* avg / cur (T = 10 · 100) | E deployed (T = 10 · 100) |
|---|---|---|---|---|---|
| KP13 s=0 eps=0.03 {bp} | cfr+ | a | 0.0543129351 | 1.501e-03 / -2.498e-16 · 1.635e-05 / -2.498e-16 | 0.158995 · 0.158447 |
| KP13 s=0 eps=0.03 {bp} | cfr+ | b | 0.0543129351 | 1.506e-03 / -2.498e-16 · 1.640e-05 / -2.498e-16 | 0.159008 · 0.158447 |
| KP13 s=0 eps=0.03 {bp} | cfr+ | c | 0.0543129351 | 1.506e-03 / -2.498e-16 · 1.640e-05 / -2.498e-16 | 0.159002 · 0.158447 |
| | cfr+ | Δ deployed | | a−b 1.2e-02 / 1.2e-02 · a−c 1.2e-02 / 1.2e-02 · b−c 1.0e-04 / 1.1e-06 | |
| KP13 s=0 eps=0.03 {bp} | pdcfr+ | a | 0.0543129351 | 3.758e-07 / -2.498e-16 · 4.839e-13 / -2.498e-16 | 0.158441 · 0.158441 |
| KP13 s=0 eps=0.03 {bp} | pdcfr+ | b | 0.0543129351 | 3.771e-07 / -2.498e-16 · 4.851e-13 / -2.498e-16 | 0.158441 · 0.158441 |
| KP13 s=0 eps=0.03 {bp} | pdcfr+ | c | 0.0543129351 | 3.771e-07 / -2.498e-16 · 4.844e-13 / -2.498e-16 | 0.158441 · 0.158441 |
| | pdcfr+ | Δ deployed | | a−b 1.2e-02 / 1.2e-02 · a−c 1.2e-02 / 1.2e-02 · b−c 1.0e-07 / 1.3e-13 | |
| KP13 s=0 eps=0.03 complete | cfr+ | a | 0.0642046582 | 1.480e-02 / 6.103e-03 · 2.144e-04 / 1.487e-04 | 0.079000 · 0.064419 |
| KP13 s=0 eps=0.03 complete | cfr+ | b | 0.0642046582 | 1.464e-02 / 1.773e-02 · 2.305e-04 / 3.556e-05 | 0.078842 · 0.064435 |
| KP13 s=0 eps=0.03 complete | cfr+ | c | 0.0642046582 | 1.488e-02 / 3.097e-03 · 2.117e-04 / 8.401e-05 | 0.079081 · 0.064416 |
| | cfr+ | Δ deployed | | a−b 6.4e-02 / 5.8e-02 · a−c 1.8e-02 / 9.5e-03 · b−c 6.5e-02 / 6.7e-02 | |
| KP13 s=0 eps=0.03 complete | pdcfr+ | a | 0.0642046582 | 1.774e-02 / 1.054e-02 · 1.518e-04 / 1.546e-04 | 0.081941 · 0.064356 |
| KP13 s=0 eps=0.03 complete | pdcfr+ | b | 0.0642046582 | 1.763e-02 / 1.062e-02 · 1.497e-04 / 1.677e-04 | 0.081832 · 0.064354 |
| KP13 s=0 eps=0.03 complete | pdcfr+ | c | 0.0642046582 | 1.774e-02 / 1.054e-02 · 1.515e-04 / 1.544e-04 | 0.081940 · 0.064356 |
| | pdcfr+ | Δ deployed | | a−b 8.1e-03 / 3.2e-02 · a−c 5.5e-04 / 5.6e-04 · b−c 8.3e-03 / 3.2e-02 | |
| KP3 s=0 eps=0.3 {bp} | cfr+ | a | -0.1482897767 | 5.595e-03 / 0.000e+00 · 6.093e-05 / 0.000e+00 | 0.478515 · 0.499766 |
| KP3 s=0 eps=0.3 {bp} | cfr+ | b | -0.1482897767 | 5.509e-03 / 0.000e+00 · 6.000e-05 / 0.000e+00 | 0.479255 · 0.499774 |
| KP3 s=0 eps=0.3 {bp} | cfr+ | c | -0.1482897767 | 6.100e-03 / 0.000e+00 · 6.644e-05 / 0.000e+00 | 0.476163 · 0.499740 |
| | cfr+ | Δ deployed | | a−b 4.4e-03 / 2.1e-03 · a−c 1.4e-02 / 2.1e-03 · b−c 1.9e-02 / 2.0e-04 | |
| KP3 s=0 eps=0.3 {bp} | pdcfr+ | a | -0.1482897767 | 1.670e-05 / 0.000e+00 · 2.148e-11 / 0.000e+00 | 0.499914 · 0.500000 |
| KP3 s=0 eps=0.3 {bp} | pdcfr+ | b | -0.1482897767 | 1.463e-05 / 0.000e+00 · 1.882e-11 / 0.000e+00 | 0.499925 · 0.500000 |
| KP3 s=0 eps=0.3 {bp} | pdcfr+ | c | -0.1482897767 | 2.004e-05 / 0.000e+00 · 2.577e-11 / 0.000e+00 | 0.499897 · 0.500000 |
| | pdcfr+ | Δ deployed | | a−b 2.1e-03 / 2.1e-03 · a−c 2.1e-03 / 2.1e-03 · b−c 1.7e-04 / 2.2e-10 | |
| KP3 s=0 eps=0.3 complete | cfr+ | a | 0.0557522808 | 2.209e-02 / 2.187e-02 · 4.175e-04 / 4.783e-03 | 0.077843 · 0.056170 |
| KP3 s=0 eps=0.3 complete | cfr+ | b | 0.0557522808 | 2.156e-02 / 1.970e-02 · 4.341e-04 / 1.484e-03 | 0.077309 · 0.056186 |
| KP3 s=0 eps=0.3 complete | cfr+ | c | 0.0557522808 | 2.164e-02 / 1.974e-02 · 4.383e-04 / 1.346e-03 | 0.077395 · 0.056191 |
| | cfr+ | Δ deployed | | a−b 7.3e-03 / 3.0e-04 · a−c 6.5e-03 / 4.0e-04 · b−c 8.4e-04 / 9.4e-05 | |
| KP3 s=0 eps=0.3 complete | pdcfr+ | a | 0.0557522808 | 2.748e-02 / 1.570e-02 · 3.716e-05 / 1.044e-03 | 0.083235 · 0.055789 |
| KP3 s=0 eps=0.3 complete | pdcfr+ | b | 0.0557522808 | 2.718e-02 / 1.547e-02 · 2.160e-05 / 6.568e-04 | 0.082934 · 0.055774 |
| KP3 s=0 eps=0.3 complete | pdcfr+ | c | 0.0557522808 | 2.718e-02 / 1.552e-02 · 2.165e-05 / 6.577e-04 | 0.082935 · 0.055774 |
| | pdcfr+ | Δ deployed | | a−b 1.7e-03 / 9.5e-05 · a−c 1.8e-03 / 9.5e-05 · b−c 7.4e-05 / 3.4e-07 | |

Δ deployed is the max |Δ| of the deployed original-game behaviour at T = 10 / 100.
* **Equilibrium-value invariance holds.** V_R*(a) = V_R*(b) = V_R*(c) to 0.0e+00 (our LP), and to 0.0e+00
  against agent A's LP on (a). Duplicates do not change the convex hull of the portfolio.
* **Deployment invariance holds exactly.** For any (a) or (c) profile, summing the duplicates' frontier
  probabilities and deploying in (b) gives the same original-game strategy, to ≤ 3.3e-16 at every checkpoint.
  The set of deployable strategies is identical, and so are the optimal value and the optimal deployed strategies.
  The optimum need not be unique; for example, KP13 {bp} PDCFR+ ends at the same E 0.158441 with deployed
  strategies that differ by 1.2e-2.
* **Optimizer-trajectory invariance does not hold.** Regret matching treats duplicates as separate actions, which
  doubles a duplicated plan's prior and posterior mass.
  * The deployed strategies along (a) and (b) differ by up to 6.4e-2 (KP13 complete CFR+, T = 10). The averages'
    R − V_R* differ, for example 1.480e-2 against 1.464e-2 (KP13 complete CFR+, T = 10), and the current iterates
    by 6.1e-3 against 1.8e-2.
  * (c) is closer to (b) than (a) is on 5 of the 8 instance–algorithm pairs at T = 10, and on 7 of 8 at T = 100.
    It cannot coincide with (b) because of the per-copy regret matching above.
  * `test_duplicates_value_invariance_and_trajectory_non_invariance` asserts the difference (not a tolerance) on
    KP3 s=0 ε .3 complete.

## 9. Both equilibrium vectors (S9a mapper)

Agent A's `s9_blueprints.equilibrium_profile(sf, 'c5')` maps C5's equilibrium realization vectors (read as data from
`results/s9/s9a/c5-equilibrium/c5_equilibrium.json`; the extractor is never imported or run) onto repository rows.

How the C5-vertex blueprint is built:
* `s9b_parity.Instance(..., eq='c5')` builds the blueprint with our own recipe (`s9_augmented.blueprint(...,
  eq=...)`), starting from that vertex.
* It is checked against `s9_blueprints.profile(sf, eps, 100 + seed, eq='c5')`: max |diff| = 0 on every instance.
* The two vertices coincide on RPS* and KP3: every number in §5 is bit-identical across the vectors. They differ
  only on KP13.

**Key cases: R − V_R* (avg / cur), E and the ledger** (PDCFR+ ledger at T = 100):

| Case | quantity | eq ours | eq c5 | c5_proc A |
|---|---|---|---|---|
| KP13 s=1 ε .3 {bp} | V_R* | −0.0862747 | −0.0878813 | −0.0879 |
| | CFR+ 10 / 100 | 1.1e-2 / 2.5e-3 · 2.0e-4 / 7.4e-4 | 9.9e-3 / 2.2e-3 · 1.1e-4 / 7.6e-4 | 1.0e-2 / 2.2e-3 · 1.5e-4 / 7.6e-4 |
| | PDCFR+ 10 / 100 | 2.1e-3 / 6.7e-4 · 6.3e-6 / 2.4e-5 | 2.5e-3 / 1.4e-4 · 2.4e-6 / 3.0e-4 | 2.8e-3 / 1.4e-4 · 2.4e-6 / 3.0e-4 |
| | E (deployed avg) | 0.024905 | 0.025034 | 0.0250 |
| | missing / optimization / rival optimism / portfolio | +0.111174 / 6.29e-6 / +0.022172 / 0 | +0.112913 / 2.41e-6 / +0.023779 / 0 | +0.1129 / 2.37e-06 / +0.0238 / 0 |
| KP13 s=0 ε .03 {bp} | V_R* / V_P* | 0.0543549 / 0.0642134 | 0.0543129 / 0.0642047 | 0.0543 / 0.0642 |
| | PDCFR+ 100 | 4.8e-13 / −3.9e-16 | 4.8e-13 / −2.5e-16 | 4.8e-13 / 0 |
| | E (deployed avg) | 0.158124 | 0.158441 | 0.1584 |
| | missing / rival optimism / portfolio | +0.103769 / +0.009858 / 1.108e-4 | +0.104128 / +0.009892 / 1.021e-4 | +0.1041 / +0.0099 / 1.02e-04 |
| KP13 s=0 ε .03 complete | CFR+ 10 / 100 | 1.5e-2 / 7.5e-3 · 2.2e-4 / 4.4e-5 | 1.5e-2 / 6.1e-3 · 2.1e-4 / 1.5e-4 | 1.4e-2 / 1.9e-2 · 2.3e-4 / 9.8e-5 |
| | PDCFR+ 10 / 100 | 1.7e-2 / 1.0e-2 · 1.5e-4 / 1.6e-4 | 1.8e-2 / 1.1e-2 · 1.5e-4 / 1.5e-4 | 1.8e-2 / 1.1e-2 · 1.5e-4 / 1.5e-4 |
| | E / optimization / portfolio | 0.064360 / 1.464e-4 / 1.108e-4 | 0.064356 / 1.518e-4 / 1.021e-4 | 0.0644 / 1.51e-04 / 1.02e-04 |

**Comparison at printed precision** (`vectors.json` → `mismatches`; |ours − printed| ≤ 0.51 in the last printed
place; R-PDCFR+ columns skipped):
* 41 mismatches under our vertex, 22 under C5's.
* Under C5's vertex, every LP quantity (V_R*, V_P*, V*, E_bp) and every ledger E / missing / rival-optimism /
  portfolio term on all 12 instance–witness pairs agree.
* The 22 that remain are:
  * the s=1 averages (finding 2): KP3 s=1 CFR+ ×6 and PDCFR+ complete ×2; KP13 s=1 complete ×4; KP13 s=1 {bp}
    CFR+ avg T=100, PDCFR+ avg T=10, and the 3-digit ledger optimization;
  * KP3 s=0 ε .3 complete CFR+ at T = 1000 ×2 (finding 2, minor);
  * KP13 s=0 complete CFR+ ×4 and the 3-digit ledger optimization (finding 3).

**Classification (F-VR style).**
* *Must agree across vectors, and does* (`vectors.json` → `invariants`; 24 instance × witness × vector cells):
  * F68: `audit_information` returns no violations in any cell. The augmented row counts are identical.
  * F73: every frontier type holds a single private state.
  * F69 acceptance: PDCFR+ average R − V_R* ≤ 1e-4 on every RPS*/KP3 cell at T = 1000 and every KP13 {bp} cell at
    T = 100. The maximum is 1.75e-5 (KP3 s=0 ε .03 complete). KP13 {bp} gives 4.8e-13 (s=0) and 6.3e-6 / 2.4e-6
    (s=1, ours / c5).
  * Ledger closure: ≤ 5.6e-17 at every checkpoint.
  * Reconstruction = mixture value: |deployed − mixture| ≤ 1.1e-16 on 5 random rivals per cell. With complete
    witnesses, |E − R| ≤ 4.2e-17.
* *Identical across vectors:* V* and every T = 1000 number. Only RPS* and KP3 run to T = 1000, and their vertices
  coincide.
* *Blueprint-dependent (KP13 only, as expected):*
  * V_R*: up to 1.6e-3 (s=1 {bp}). V_P*: 8.7e-6.
  * E_bp: 1.9e-5 (s=0); unchanged for s=1.
  * Every CFR+/PDCFR+ trajectory number on the KP13 instances whose blueprint enters the augmented game. KP13 s=1
    complete is identical: its rival witnesses are complete and the searcher portfolio is unchanged.
  * The deployed E: up to 3.2e-4.
  * The ledger terms: missing up to 1.7e-3, rival optimism up to 1.6e-3, portfolio 8.7e-6.

## 10. Extension: seeds 1–2 and the other strengths (eq 'ours')

Run with `python s9b_parity.py --eq ours --seeds 1 2` (55 s) and
`python s9b_parity.py --extra --eq ours --seeds 0 1 2` (61 s).
* The extension covers the six c5_proc A instances at seeds 1 and 2, plus RPS* ε .03, KP3 s=1 ε .3, KP13 s=0 ε .3
  and KP13 s=1 ε .03 at seeds 0–2.
* Seed n means the blueprint stream default_rng(100 + n). c5_proc A prints only seed 0, so there is no C5 target
  here; the oracle is agent A's LP throughout.
* Oracle agreement over all 72 records:
  * V_R* (three ways) ≤ 1.7e-15;
  * blueprint vs `s9_blueprints.profile` ≤ 1.3e-15;
  * E: repository BR ≤ 1.1e-16, A's `exact_E` ≤ 1.8e-16;
  * ledger closure ≤ 5.6e-17 at all 376 checkpoints.

Last checkpoint per instance and seed. The "avg · avg / cur" columns are PDCFR+ average · CFR+ average / CFR+ current,
as R − V_R*. E is the PDCFR+ deployed average.

| Instance | seed | E_bp | V_R* {bp} | {bp}: PDCFR+ avg · CFR+ avg / cur | E {bp} (deployed) | complete: PDCFR+ avg · CFR+ avg / cur | E complete |
|---|---|---|---|---|---|---|---|
| RPS* s=0 eps=0.3 (T=1000) | 0 | -0.44396 | -0.535212 | 0.0e+00 · 1.3e-07 / 0.0e+00 | -0.00000 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=0 eps=0.03 (T=1000) | 0 | 0.06699 | 0.036669 | -1.4e-17 · 1.0e-07 / -2.8e-17 | 0.45457 | 1.8e-05 · 2.4e-04 / 5.8e-06 | 0.05559 |
| KP3 s=0 eps=0.3 (T=1000) | 0 | 0.16174 | -0.148290 | 5.6e-17 · 6.1e-07 / 0.0e+00 | 0.50000 | 2.4e-06 · 5.7e-06 / 5.6e-04 | 0.05575 |
| KP3 s=1 eps=0.03 (T=1000) | 0 | -0.03233 | -0.061489 | 6.3e-10 · 2.0e-06 / 9.4e-05 | 0.06067 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.03 (T=100) | 0 | 0.07108 | 0.054355 | 4.8e-13 · 1.6e-05 / -3.9e-16 | 0.15812 | 1.5e-04 · 2.2e-04 / 4.4e-05 | 0.06436 |
| KP13 s=1 eps=0.3 (T=100) | 0 | 0.04918 | -0.086275 | 6.3e-06 · 2.0e-04 / 7.4e-04 | 0.02491 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |
| RPS* s=0 eps=0.03 (T=1000) | 0 | -0.49440 | -0.503521 | 0.0e+00 · 1.3e-08 / 0.0e+00 | -0.00000 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=1 eps=0.3 (T=1000) | 0 | 0.17672 | -0.112332 | 8.6e-06 · 1.5e-06 / 1.3e-03 | 0.20082 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.3 (T=100) | 0 | 0.13015 | -0.047986 | 6.6e-13 · 2.2e-05 / -1.8e-16 | 0.13462 | 1.2e-04 · 2.3e-04 / 3.3e-04 | 0.06499 |
| KP13 s=1 eps=0.03 (T=100) | 0 | -0.05420 | -0.066963 | 8.8e-05 · 1.6e-04 / 6.3e-05 | 0.00833 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |
| RPS* s=0 eps=0.3 (T=1000) | 1 | -0.39943 | -0.566158 | 0.0e+00 · 1.4e-07 / 0.0e+00 | -0.33333 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=0 eps=0.03 (T=1000) | 1 | 0.07370 | 0.047353 | 5.6e-17 · 1.5e-07 / 2.8e-17 | 0.45170 | 4.9e-06 · 1.6e-04 / 1.5e-03 | 0.05591 |
| KP3 s=0 eps=0.3 (T=1000) | 1 | 0.22841 | -0.052036 | -2.8e-17 · 2.1e-07 / -2.8e-17 | 0.33333 | 6.9e-06 · 2.3e-05 / 5.3e-04 | 0.05993 |
| KP3 s=1 eps=0.03 (T=1000) | 1 | -0.04332 | -0.067852 | 6.8e-10 · 3.9e-06 / 5.8e-04 | 0.05410 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.03 (T=100) | 1 | 0.07167 | 0.055853 | 4.8e-13 · 1.6e-05 / -1.8e-16 | 0.14671 | 1.0e-04 · 2.1e-04 / 5.4e-04 | 0.06449 |
| KP13 s=1 eps=0.3 (T=100) | 1 | 0.04411 | -0.088674 | 5.1e-09 · 1.1e-04 / -9.7e-17 | 0.07692 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |
| RPS* s=0 eps=0.03 (T=1000) | 1 | -0.48994 | -0.506616 | 0.0e+00 · 1.4e-08 / 0.0e+00 | -0.33333 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=1 eps=0.3 (T=1000) | 1 | 0.06676 | -0.145725 | 1.0e-14 · 5.3e-05 / 1.6e-02 | 0.26301 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.3 (T=100) | 1 | 0.13569 | -0.040098 | 6.9e-13 · 2.3e-05 / -2.6e-16 | 0.15385 | 1.5e-04 · 2.4e-04 / 1.2e-03 | 0.06556 |
| KP13 s=1 eps=0.03 (T=100) | 1 | -0.05457 | -0.067490 | 2.3e-04 · 1.5e-04 / 3.1e-05 | -0.01003 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |
| RPS* s=0 eps=0.3 (T=1000) | 2 | -0.48326 | -0.525137 | 0.0e+00 · 6.6e-08 / 0.0e+00 | -0.33333 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=0 eps=0.03 (T=1000) | 2 | 0.06718 | 0.044706 | -6.9e-18 · 6.8e-08 / 0.0e+00 | 0.45258 | 8.3e-05 · 1.6e-04 / 3.0e-02 | 0.05587 |
| KP3 s=0 eps=0.3 (T=1000) | 2 | 0.16760 | -0.052621 | 2.1e-17 · 3.0e-07 / 2.8e-17 | 0.45437 | 1.2e-05 · 7.4e-05 / 4.0e-03 | 0.05811 |
| KP3 s=1 eps=0.03 (T=1000) | 2 | -0.04175 | -0.058459 | 1.0e-07 · 1.9e-06 / 7.4e-06 | 0.05598 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.03 (T=100) | 2 | 0.07208 | 0.055106 | 4.8e-13 · 1.6e-05 / 5.7e-16 | 0.14359 | 5.4e-05 · 2.2e-04 / 1.7e-04 | 0.06438 |
| KP13 s=1 eps=0.3 (T=100) | 2 | 0.04707 | -0.096190 | 1.2e-04 · 2.0e-04 / 8.3e-05 | 0.04079 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |
| RPS* s=0 eps=0.03 (T=1000) | 2 | -0.49833 | -0.502514 | 0.0e+00 · 6.6e-09 / 0.0e+00 | -0.33333 | 3.3e-14 · 1.2e-04 / 1.9e-02 | -0.50000 |
| KP3 s=1 eps=0.3 (T=1000) | 2 | 0.08245 | -0.084773 | 3.3e-15 · 4.2e-06 / 5.8e-04 | 0.06017 | 6.9e-14 · 4.9e-05 / 7.4e-03 | -0.05556 |
| KP13 s=0 eps=0.3 (T=100) | 2 | 0.14558 | -0.046971 | 7.0e-13 · 2.4e-05 / -2.8e-17 | 0.14729 | 1.4e-04 · 2.8e-04 / 7.5e-04 | 0.06606 |
| KP13 s=1 eps=0.03 (T=100) | 2 | -0.05416 | -0.066623 | 2.4e-04 · 1.3e-04 / 4.7e-05 | -0.00531 | 1.0e-07 · 1.9e-04 / 4.0e-03 | -0.06410 |

* *Seed- and ε-independent rows (structural):*
  * With complete witnesses, RPS* s=0 and every Kuhn s=1 instance are identical across seeds and ε.
  * In both, the searcher has no decision below the frontier (RPS*: one simultaneous move; Kuhn P1: every P1
    infoset is above L = 2). So the portfolio is {blueprint continuation} = {nothing to choose}, and with complete
    rival witnesses the game no longer depends on the blueprint.
* *F69 over the extension* (`parity.json` → `summary.F69`; the contract's thresholds applied to every RPS*/KP3 cell
  and every KP13 {bp} cell):
  * 55 of 58 cells pass.
  * The 3 misses are KP13 s=1 {bp} at T = 100: seed 1 ε .03 2.3e-4, seed 2 ε .3 1.2e-4, seed 2 ε .03 2.4e-4.
  * All three pass by T = 200 (6.6e-5, 8.8e-6, 4.5e-5). At T = 1000 they reach 3.1e-7, 7.3e-8 and 6.3e-6 (scratch
    probe, PDCFR+ unchanged).
  * F69's T = 100 threshold is stated for the KP13 s=0 strong {bp} instance only. That instance passes at every seed
    (4.8e-13 to 7.0e-13), as do KP13 s=0 ε .3 {bp} at every seed.
* *CFR+ current-iterate failures* (`summary.cfr_plus_current_failures`: CFR+ current R − V_R* > 1e-4 at the last
  checkpoint; 39 records over both vertices):
  * Complete witnesses, every seed and ε:
    * RPS* 1.9e-2 at T = 1000;
    * Kuhn s=1: KP3 7.4e-3 at T = 1000, KP13 4.0e-3 at T = 100;
    * the averages converge (1.2e-4, 4.9e-5, 1.9e-4), and PDCFR+'s current iterate converges to ≤ 3e-14.
    These are the bold entries of c5-procedural-frontier §1c, reproduced exactly at seed 0.
  * Kuhn s=0 complete, most seeds:
    * KP3 5.3e-4 to 3.0e-2 at T = 1000;
    * KP13 1.5e-4 to 1.2e-3 at T = 100.
    * Here PDCFR+'s current iterate also stays above 1e-4 in several cells (KP3 s=0 ε .3: 9.7e-4, 2.3e-3,
      4.4e-3), so current-iterate non-convergence is not CFR+-only on these instances.
  * Single witness:
    * KP3 s=1 {bp}: ε .3 seed 0 1.3e-3, seed 1 1.6e-2, seed 2 5.8e-4; ε .03 seed 1 5.8e-4;
    * KP13 s=1 ε .3 {bp} at seed 0: 7.4e-4 (ours) and 7.6e-4 (c5 vertex).
  * Every RPS* and Kuhn s=0 {bp} cell has a converged current iterate (≤ 6e-16): the single-witness game with an
    s=0 searcher has a pure optimum.

## 11. C5 trajectory data: key map and first divergence

Data: `results/s9/s9b/c5-trajectory/`, i.e. `c5_trajectory.json` and one `<instance>__<algo>.npz` per run (C5's
per-iteration state, t = 1..200, plus the checkpoints).
* Its provenance extractor `extract_c5_trajectory.py` is the only code that runs C5's solver. S9 never imports or
  runs it, and reads its outputs as data.
* `training/s9b_c5_trajectory.py` writes `results/s9/s9b/c5_trajectory_compare.json`. It takes 90 s for 32 runs: 8
  instances × 2 algorithms × 2 float sources.

**Key map** (asserted as a bijection on all 8 instances):
* C5 original keys (player, card, history) map to our `pre` rows. Our public action tuple maps to C5's history
  string as check/bet before a bet and fold/call after.
* C5 frontier keys ('F', player, (card, fpub)) map to our `own` row (the searcher) or our `riv` row (the rival).
* Inside frontier rows, the k / j order follows the manifest's member order. Every one of our portfolio and witness
  members is matched to a C5 member to ≤ 2.2e-16, in order and with duplicates kept, so our portfolio **is** C5's
  ordered portfolio (§8, finding 3).
* C5 keeps one-option frontier choices, which our game elides. Every C5 key left unmapped has width 1.

**Comparison** of our engine (unchanged), round by round, with C5's pol_pre, R, Z, pol, avg_inc and avg:
* Our average is rescaled to C5's raw weights (ours · t^γ) and multiplied by the constant per-infoset scale |I|, the
  number of histories of the infoset.
* R and Z use one payoff scale per instance, which is 1.
* Tolerances are rtol 1e-9 and atol 1e-12, with averages scaled by w_t.
* A divergence is reported as the first (iteration, coordinate), with both values.

| Instance | algo | first iterate divergence: t field key action, ours vs C5 | first average divergence (C5 events) | acc_events equal / differ | C5 avg R − V_R* (T = 10 · 100 · 1000) | our iterates + C5 rule |
|---|---|---|---|---|---|---|
| KP3 s=1 eps=0.03 {bp} | cfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 1 vs 0 (0) | 1800 / 0 | 1.198e-02 · 1.448e-04 · 1.613e-06 | 1.198e-02 · 1.448e-04 · 1.613e-06 |
| KP3 s=1 eps=0.03 {bp} | pdcfr+ | t=8 R [1, 2, 'b'] a1: 0.175476 vs 0.177474 | t=1 avg_inc [1, 1, 'c']: 1 vs 0 (0) | 1800 / 0 | 6.654e-04 · 4.942e-06 · 6.309e-10 | 6.654e-04 · 4.942e-06 · 6.309e-10 |
| KP3 s=1 eps=0.03 complete | cfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 1 vs 0 (0) | 2400 / 0 | 3.410e-02 · 1.049e-03 · 5.249e-05 | 3.410e-02 · 1.049e-03 · 5.249e-05 |
| KP3 s=1 eps=0.03 complete | pdcfr+ | t=7 R [1, 2, 'b'] a1: 0.177474 vs 0.180354 | t=1 avg_inc [1, 1, 'c']: 1 vs 0 (0) | 2400 / 0 | 3.522e-02 · 6.343e-08 · 6.511e-14 | 3.522e-02 · 6.343e-08 · 6.511e-14 |
| KP13 s=1 eps=0.3 {bp} | cfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 6 vs 0 (0) | 3900 / 0 | 1.026e-02 · 1.471e-04 | 1.026e-02 · 1.471e-04 |
| KP13 s=1 eps=0.3 {bp} | pdcfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 6 vs 0 (0) | 3900 / 0 | 2.803e-03 · 2.368e-06 | 2.803e-03 · 2.368e-06 |
| KP13 s=1 eps=0.3 complete | cfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 6 vs 0 (0) | 5200 / 0 | 1.359e-02 · 1.661e-04 | 1.359e-02 · 1.661e-04 |
| KP13 s=1 eps=0.3 complete | pdcfr+ | none (t ≤ 200) | t=1 avg_inc [1, 1, 'c']: 6 vs 0 (0) | 5200 / 0 | 1.829e-02 · 9.548e-08 | 1.829e-02 · 9.548e-08 |
| KP13 s=0 eps=0.03 {bp} | cfr+ | none (t ≤ 200) | none | 2600 / 0 | 1.501e-03 · 1.635e-05 | 1.501e-03 · 1.635e-05 |
| KP13 s=0 eps=0.03 {bp} | pdcfr+ | none (t ≤ 200) | none | 2600 / 0 | 3.758e-07 · 4.834e-13 | 3.758e-07 · 4.837e-13 |
| KP13 s=0 eps=0.03 complete | cfr+ | t=1 pol ['F', 0, [3, 'c']] a0: 0.4 vs 0 | t=1 avg_inc ['F', 1, [1, 'c']]: 24 vs 0 (0) | 4103 / 1097 | 1.417e-02 · 2.330e-04 | 1.480e-02 · 2.144e-04 |
| KP13 s=0 eps=0.03 complete | pdcfr+ | t=1 pol ['F', 0, [3, 'c']] a0: 0.4 vs 0 | t=1 avg_inc ['F', 1, [1, 'c']]: 24 vs 0 (0) | 4379 / 821 | 1.771e-02 · 1.512e-04 | 1.774e-02 · 1.518e-04 |
| KP3 s=0 eps=0.3 {bp} | cfr+ | none (t ≤ 200) | none | 1200 / 0 | 5.595e-03 · 6.093e-05 · 6.148e-07 | 5.595e-03 · 6.093e-05 · 6.148e-07 |
| KP3 s=0 eps=0.3 {bp} | pdcfr+ | none (t ≤ 200) | none | 1200 / 0 | 1.670e-05 · 2.148e-11 · 8.327e-17 | 1.670e-05 · 2.148e-11 · 1.110e-16 |
| KP3 s=0 eps=0.3 complete | cfr+ | t=92 pol [0, 2, ''] a0: 0.00110276 vs 0.00110276 | t=1 avg_inc ['F', 1, [1, 'c']]: 4 vs 0 (0) | 2382 / 18 | 2.209e-02 · 4.175e-04 · 4.062e-06 | 2.209e-02 · 4.175e-04 · 5.706e-06 |
| KP3 s=0 eps=0.3 complete | pdcfr+ | t=5 R ['F', 1, [2, 'b']] a1: 0.184805 vs 0.192425 | t=1 avg_inc ['F', 1, [1, 'c']]: 4 vs 0 (0) | 2400 / 0 | 2.748e-02 · 3.716e-05 · 2.380e-06 | 2.748e-02 · 3.716e-05 · 2.380e-06 |

How to read the table:
* **Iterates (pol_pre, pol):** identical to round-off through t = 200 on 12 of the 16 runs (max |Δpol| ≤ 3.4e-12).
  The exceptions:
  * KP3 s=1 {bp} PDCFR+ differs only at [1, 1, 'b'], an infoset with zero opponent reach. No printed metric moves
    (|Δcur| ≤ 1.1e-16).
  * KP13 s=0 complete (finding 3): an exact tie at t = 1.
  * KP3 s=0 ε .3 complete CFR+: round-off growth. The relative difference first exceeds 1e-9 at t = 92 (0.00110275579278
    against 0.00110275579658).
* **PDCFR+ R/Z rows** (KP3 s=1 at t = 7 or 8, KP3 s=0 complete at t = 5) diverge only at infosets with 0 C5 events.
  * There C5 leaves R and Z frozen: C5's value equals its previous value on every such row checked (all of them,
    0 exceptions).
  * Our engine applies the PDCFR+ discount with a zero gain instead. That is C5's regret-side pruning convention
    (§8, finding 2). CFR+ has no discount, so it does not arise there.
* **The first average divergence** is at t = 1 on every s=1 instance and on every complete s=0 instance (rival rows).
  * It is always an infoset where C5 recorded **0 accumulation events** because every history was pruned.
  * Example: KP3 s=1 {bp}, P1 holding card 1 after a check. After seat 0's t = 1 update, P0 checks with probability
    exactly 0 holding 0 or 2.
  * Our once-per-infoset, own-reach rule adds w_1 σ there. C5 adds nothing.
* **acc_events:** recomputed from our own iterates, the number of histories with no opponent action at probability
  exactly 0 equals C5's count at every (t, infoset). The exceptions are the iterations after an iterate divergence:
  KP13 s=0 complete from t = 2, and KP3 s=0 ε .3 complete CFR+ from t = 174.

## 12. Limitations

* Seeds 0–2 and the eight (game, s, ε) instances above are covered. C5 targets exist only for seed 0. Leduc and
  F74–F80 are out of scope.
* R-PDCFR+ is not in the repository, so it is not run.
* Counters are Python-side and count depth-first-equivalent work. Timings are not native performance claims.
* The complete-witness enumeration is the full reduced pure-plan set. That is fine for KP (2 plans per type), but it
  is not a scalable witness generator (S9c).
* The C5 trajectory comparison covers C5's 8 recorded instances (seed 0, C5's vertex), with per-iteration state for
  t ≤ 200 and full state at the checkpoints.
* The PDCFR+ regret freeze and the per-history average are described from C5's recorded state, not from C5's
  code.
