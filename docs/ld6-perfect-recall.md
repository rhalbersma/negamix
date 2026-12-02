# LD6: perfect-recall Liar Die reference

Status: independent sequence-form LP reference; Q1–Q4 training not run.

## Game

Use the six-sided Liar Die rules of Neller and Lanctot (2013), [An Introduction to Counterfactual Regret Minimization](https://www.ma.imperial.ac.uk/~dturaev/neller-lanctot.pdf), sections 5.1.2 and 5.3. Two players, zero sum, terminal utility +1 to the winner and -1 to the loser. Player 0 starts. Each claimant rolls an independent fair die in private and announces a number strictly above the preceding claim (initial lower bound zero), not necessarily the actual roll. The responder doubts or accepts. Doubt terminates: claimant wins iff the most recent die roll is at least the claim. Accept transfers the role, rolls a new private die and requires a higher claim. Claim 6 forces doubt. There are at most six rolls. This is not Dudo or Mia.

Use perfect recall, not the tutorial's 57-node shared-role abstraction. An information-set key is (seat, decision phase, complete public claim tuple, complete own private roll tuple). Prior accepts and own claims are implicit in the claim tuple and phase. Never expose the opponent's rolls. A public state identifies phase and claim tuple; private types are complete own roll histories. Include forced decisions. Chance is enumerated, never sampled.

## Sequence-form reference

For seat i, assign empty sequence index zero and one sequence per legal information-set action. Each information set I has a unique own parent sequence p(I), asserted during exhaustive enumeration. Realization constraints are x(empty)=1 and sum_a x(I,a)=x(p(I)), with x>=0. Denote the two systems Ex=e and Fy=f. For each terminal history z add its chance probability times player-0 utility to A[s0(z),s1(z)]. Then the expected utility is x^T A y.

Solve max f^T v subject to Ex=e, x>=0, F^T v <= A^T x, with v unrestricted. Solve the analogous problem for player 1 using -A^T, swapping the flow systems. Sparse SciPy HiGHS, primal and dual feasibility tolerances 1e-9. Recover behavioral rows by child/parent realization ratios when parent mass is positive; zero-parent rows can use any legal distribution for the realization-equivalent strategy. Such rows are not unique off-path belief targets.

Independent best response: compute q=A y (or -A^T x), traverse own information sets in reverse parent-before-child allocation order, add max child q to parent q, and return q(empty). Report both security endpoints and half-NashConv = (BR0+BR1)/2 in native payoff units. Numerical LP values are not an exact rational certificate.

## Recorded reference results

| Quantity | Value |
|---|---:|
| Roll nodes | 16,807 |
| Claim nodes | 100,842 |
| Response nodes | 117,648 |
| Terminal nodes | 117,648 |
| Total histories | 352,945 |
| Information sets P0/P1 | 2,292 / 948 |
| Total information sets | 3,240 |
| Sequences P0/P1 (including empty) | 3,139 / 1,290 |
| Sparse payoff nonzeros | 117,648 |
| LP values P0/P1 | 0.36666666666666664 / -0.3666666666666666 |
| Independent BR values P0/P1 | 0.36666666666666664 / -0.36666666666666664 |
| Half-NashConv | 0.0 (reported floating-point precision) |
| Max flow residual P0/P1 | 5.55e-17 / 2.22e-16 |
| Prior local construction + LP + BR time | 0.412 s |

The numerical value is consistent with 11/30 (not a rational proof), or first-player win probability 41/60. Counts include forced actions. With k claims, there are C(6,k) public claim sequences and 6^k private roll tuples; each has one response and one possible terminal doubt. Summing k=1..6 gives 7^6-1=117648. A player can have up to three rolls, or 216 private types. These counts are not the compact imperfect-recall FSICFR graph counts.

## Four-quadrant follow-up

Q1 materialized tabular, Q2 procedural depth-first tabular: identical keys, full chance/action enumeration, alternating frozen-policy passes, CFR+ and published predictive DCFR+; preserve reduction order and realization weighting; compare policy, regret, average arrays and exact BR after matched rounds. Report timing, topology bytes and strategic bytes separately. No depth cutoff or selective budgets.

Q3 materialized and Q4 procedural with the three-head architecture in PR #64. Policy-only proposal network and external exact strategic scaffolding retained as controls. Start with W64, persistent Adam, batch 17 strategic rounds, 128 fit steps, seeds 0/42, equal normalized belief/value/policy weights; report any necessary changes. Private types vary with public phase; independent chance permits factorized range posterior, so avoid a padded dense 216x216 joint input unless justified. Maintain compatibility and counterfactual mass conventions; explicit zero-reach handling. Report teacher-context, own-propagated and learned-context exploitability separately. A frozen LP teacher is an additional Phase A reference, not a unique off-path belief oracle. Follow with sequential teacher, closed loop and learned-belief consumption. Verify Q3/Q4 parity under the same arithmetic before interpreting speed differences. Keep QRE, abstraction, selective search and larger dice out of scope.

The LP reference was run locally before this PR. No new tabular or neural training measurements are claimed here.
