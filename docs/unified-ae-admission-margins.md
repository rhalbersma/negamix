# Rare-branch admission with W1 and deterrence margins

This analytical experiment uses [#150 §3.1–3.3 and §3.6](https://github.com/rhalbersma/negamix/blob/f3286e29b68eba10e642a608089f39163b210498/docs/neural-representation-complexity.md). Only the opponent chooses a branch; the responder chooses safe (0) or unsafe (-1 to itself). The executed #149 fixture gives the rare branch zero occupancy; its earlier prose described 0.001. Both versions are measured. A shared, ungated max-row-TV sequence supplies all 32 offers. Actual committed movement and deterioration are measured relative to each arm's incumbent. Cumulative tests use a fixed verified anchor.

Occupancy merit accepts nonincreasing occupancy-weighted unsafe probability within its numerical envelope. W1 charges 2U times the sum of anchor own reach × chance × row TV. Both rows have own reach and chance equal to one, independent of opponent reach. The experiment converts the one-seat BR bound to half-NashConv by dividing by two. The oracle computes exact changes of both forced opponent plans, subtracts their anchor deterrence margins and takes the maximum residual. This handles signed changes even when the incumbent best plan gets worse for the opponent. Proposition H's nonnegative single-path case gives the positive hinge.

| Arm | Accepted/32 | Final score | Largest committed one-step deterioration | Cumulative positive deterioration | Sum of committed max-row TV |
|---|---:|---:|---:|---:|---:|
| Occupancy | 32 | 3.906250 | 0.122070 | 3.007788 | 0.00781250 |
| W1 | 0 | 0.900000 | 0 | 0 | 0 |
| Margin oracle | 8 | 0.976563 | 0.078101 | 0.078101 | 0.00195313 |

Scores are milli-native. All offers are scored, including rejects. Offers 1–7 improve exact play and offer 9 crosses 1 milli-native. Occupancy's reached-state error falls from 0.001800 to 0.001786 and rare error rises to 0.0078125. The 0.001 rare-occupancy probe has the same decisions. Raw traces include per-row committed and offered movement, reached movement, signed deterioration and each decision.

W1 is a global opponent-independent bound on deterioration. It can admit a bounded step without a new best response if a justified anchor bound leaves sufficient slack. It can also bound incremental deterioration from an uncertified anchor when an incremental allowance is specified. Here the anchor has a verified score of 0.9 and 0.1 milli-native slack. The first charge is 0.24458 milli-native. Even the tighter known local span charges 0.12229, so W1 rejects the first improving offer. Smaller proposals can meet the inequality. The bound supplies neither proof of improvement nor an absolute certificate without justified anchor information.

## Shared margin

The opponent can opt out for 1/5 or enter a fair chance split between two public subtrees. Continuation values start at zero. Raising either to 3/10 spends 3/20 of the shared 1/5 margin and has zero global BR effect. Raising both spends 3/10 and raises BR value by 1/10. Independent tests against the whole margin would accept a harmful combination. A sufficient allocation is 1/10 per subtree. If those continuations are mutually exclusive opponent choices instead of chance-coexistent subtrees, the maximum gain is 3/20, and the margin suffices. Charge coexistent gains jointly before applying the shared hinge; maximize over mutually exclusive plans. This is the shared-ancestor qualification of #150's per-subtree sufficient rule. Exact joint margin accounting remains an oracle control.

Run `PYTHONPATH=training python training/audit_admission_margins.py`. Assertions check signed margin and direct BR equality, continuation-span dominance over the complete offer path, and exact rational shared-budget arithmetic. No training or production certification is invoked.
