<!-- SPDX-License-Identifier: BSL-1.0 -->
# C4 handoff: errors in learned improvement accounts

This handoff uses the frozen N3 replays, including 4,352 proposal-override and 1,632 no-override guarded updates. The exact B/BH guard chose every observed update. Both value estimators were read-only observers. Exact-range inputs still feed an approximate value network.

## Error accounting

Let (J_t) be the accepted candidate's exact seat-0 improvement, (hat J_t) its value-head estimate, and (epsilon_t=hat J_t-J_t). The warm replay starts a fresh account at the saved clock. Its cumulative quantities use (W=\sum_{kext{ in window}} w_k), with (w_t=t^5) and numerical recurrence (W_t/w_t=f_t(W_{t-1}/w_{t-1})+1). The raw traces also divide the same window numerators by the total weight of the entire clock, with no imputed pre-window numerator.

For candidate own reach (r_t^+(I)), current row policy (p_t) and candidate (p_t^+), the row error is exactly

[
epsilon_{t,I}=r_t^+(I),(p_t^+-p_t)\cdot(\hat Q_t-Q_t)_I.
]

It follows by centering both action-value rows against the same played policy. In exact arithmetic,

[
|epsilon_{t,I}|\le r_t^+(I)\operatorname{TV}(p_t^+,p_t)\operatorname{span}((\hat Q_t-Q_t)_I).
]

This suggests a prospective certificate for C4. Bound the **unseen** action-value error span for every information state reached by a candidate, then propagate a weighted error budget for past accepted candidates and the currently tested proposal. An estimated nonnegative balance certifies acceptance only if it clears that prospective error envelope and the numerical tolerance. The observed signed bias is not an envelope. Cancellations across updates and rows cannot certify future decisions. Changing which candidates are accepted also changes the sampled path.

## Decision errors versus one-step signs

Below, `exact ranges / learned ranges` identify the two estimators. Update counts are unweighted. Strict compares the signs of both cumulative **preferred-candidate** balances. Material false rejects have estimated balance below (-10^{-12}) in the implementation's (A/w_t) units. A material false accept would have an estimated surplus and exact deficit of at least (10^{-12}). The recorded flip margins are both the exact and estimated magnitudes, divided by the cumulative window weight at the crossing.

| Group | Updates | Strict false accepts | Strict false rejects | Material false rejects | Peak normalized estimated rejection margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leduc, override | 1,088 | 0 / 0 | 80 / 0 | 80 / 0 | 3.92e-7 / 0 |
| Leduc, no override | 1,088 | 0 / 0 | 591 / 175 | 591 / 175 | 6.15e-5 / 1.17e-5 |
| LD6, override | 544 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| LD6, no override | 544 | 0 / 0 | 248 / 248 | 245 / 244 | 4.80e-13 / 4.60e-13 |

The exact Leduc surplus on a rejected preferred proposal was as large as **8.45e-5** in the no-override controls. Leduc override illustrates the distinction between local signs and the guard decision. The learned-range estimator missed **492 of 1,088** one-step signs while making **zero** cumulative decision mistakes in that group. LD6 override had **220 of 544** learned-range sign disagreements and also zero cumulative mistakes. The override windows provide little coverage of materially unsafe preferred proposals. The absence of false accepts therefore provides weak evidence about safety.

## Cumulative discrepancy, movement, and type attribution

The signed and absolute columns average per-window normalized errors over the windows in each group. The peak column uses all iteration budgets normalized by the window weight accumulated by that iteration.

| Group | Weighted signed error | Weighted absolute error | Peak cumulative absolute error |
| --- | ---: | ---: | ---: |
| Leduc, override | -6.95e-7 / -4.72e-7 | 1.87e-6 / 1.82e-6 | 1.62e-5 / 1.82e-5 |
| Leduc, no override | -1.83e-5 / -1.42e-5 | 1.83e-5 / 1.42e-5 | 1.46e-4 / 9.61e-5 |
| LD6, override | +2.17e-8 / -1.54e-10 | 2.19e-8 / 3.53e-10 | 4.66e-7 / 2.35e-9 |
| LD6, no override | +3.12e-13 / +3.18e-13 | 4.18e-12 / 4.24e-12 | 1.77e-10 / 1.80e-10 |

Movement is the candidate-own-reach-weighted mean row TV. In Leduc override, learned-range weighted absolute one-step error was **3.85e-8** for movement in ((10^{-8},10^{-5}]) and **3.18e-6** in ((10^{-5},10^{-3}]). The same estimator reached **5.64e-5** above (10^{-3}) in the Leduc no-override windows. Bins and all case-level weights are archived.

A rare private type has a positive posterior below 1% at the played public state. Across the override Leduc cases, these types explain at most **6.1e-8 of row-wise absolute error** for either estimator. They account for zero observed LD6 error under this definition. The analysis logs zero-probability types and small or unreachable public states separately. High-reach types dominate these particular paths. Leduc observation 20, private channel 0 accounted for about 27% for either estimator. LD6 observation 0, private channels 0 and 1 accounted for about 81% under exact ranges and 92% under learned ranges. These are aggregate contributions, not bounds on tail sensitivity. The per-window attribution records contain signed and absolute values for each observation/type pair.

The largest symmetry error in the original direct utility-difference check was below (6\times10^{-16}). C4 should use the exact admission decision as reference and target prospective, movement-weighted error bounds, including forced low-reach deviations. Learned-budget safeguarding remains disabled.

[Aggregated decision and attribution data](../results/nnue-budget-shadow/attribution-summary.json) · [Experimental setup and full traces](nnue-budget-shadow.md)
