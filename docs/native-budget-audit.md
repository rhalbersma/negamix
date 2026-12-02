<!-- SPDX-License-Identifier: BSL-1.0 -->
# Native prediction budget audit

The original N0–N2 milestone is pinned at #91, commit `f09a5cd`. The updated implementation keeps B as the full-prediction control and BH as the half-prediction average-policy candidate.

## Clock assumptions

Checkpoint parity and the convergence theorem are separate. A checkpoint holds the four strategic arrays, account, guard kind, both clocks, accepted-rule counts and precision telemetry. A resumed run with independent regret and averaging offsets is bitwise identical to an uninterrupted run with those same offsets. Its account always fades on the averaging clock and its predictions always discount on the regret clock.

The convergence proof in #88 applies to the synchronized schedule from uniform policies and zero accumulators, in a fixed finite game, with the predicted policies actually played. In particular the weighted-regret argument uses the coupling of (w_{t+1}d_t) and (w_t) across the same timeline. The independent-clock checkpoint test, arbitrary warm states, and neural overwrites provide no such theorem. The NNUE observer starts a fresh numerical account at a checkpoint and treats its sign as a diagnostic even when its clocks coincide.

## Floating-point deficits

The first two candidates are accepted only when the extended-precision signed account is nonnegative. Monotone fallback can lose this sign by cancellation at a theoretical zero. The implementation reports the number of clamped deficits and the largest absolute deficit in the units of the normalized account. An exception is raised when a monotone deficit exceeds 64 binary64 machine epsilons times the sum of absolute candidate terms and raw counterfactual action values. The latter accounts for centering cancellation when action values share a large common component. This is a roundoff policy for the code, while the convergence proof assumes exact arithmetic. Neither Leduc nor LD6 hit this branch in the optimized comparison. The synthetic test accepts a deficit of one machine epsilon against two cancelling unit terms, and rejects a unit deficit. The five-field snapshot remains readable. Full checkpoint snapshots include both telemetry fields and new reads accept the old format.

## Exception safety and candidate reuse

Before committing a guarded round, seat 0's proposed policy and old own reach live in scratch. The existing action-value and reward buffers hold its new centered gains and accumulator. The accepted candidate's sequence reach is reused in the seat-1 backup, which writes only seat 1's action values. Only after both backups succeed are the four strategic arrays and account committed. An injected exception after the seat-1 backup verified that the failed round leaves all strategic arrays, counts, precision telemetry and clocks unchanged. Previously completed rounds remain committed.

The unguarded P and H controls can now take the same reach-reuse path. This makes three materialized history passes per round available to all four predictive schedules in the comparison. The procedural backend uses candidate sequence reach in the seat-1 recursion and still visits both full passes. The matched-work controls are bitwise to the older P/H route and allocate no candidate-policy scratch.

## Reported cost

| Game | Schedule | Original (s) | Unguarded reuse (s) | Guarded reuse (s) |
| --- | --- | ---: | ---: | ---: |
| Leduc, 30,000 | P / B | 1.387 | 0.741 | 0.976 |
| Leduc, 30,000 | H / BH | 1.345 | 0.882 | 0.958 |
| LD6, 3,000 | P / B | 28.187 | 26.369 | 23.623 |
| LD6, 3,000 | H / BH | 12.347 | 9.464 | 10.056 |

Single-thread, one measurement per arm, optimization time after setup. State arrays matched bitwise to the original P or H in every row. The revised persistent budget occupies 72 bytes. Dynamic scratch is 9,280 bytes in Leduc and 181,552 bytes in LD6. These figures count the staged policy, old own reach and fallback breakpoints. [Raw reach-reuse controls](../results/nnue-budget-shadow/reuse.json)
