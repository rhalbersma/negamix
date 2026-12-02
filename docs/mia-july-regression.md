<!-- SPDX-License-Identifier: BSL-1.0 -->
# Mia regression against 14 July 2026

The July regression changes only the challenged-claim stake to one. The canonical rules from #93 are otherwise identical in both runs. Looking is private and free, the roller may discard and reroll within the inherited budget, throws replace the dice, claims strictly increase, and Mia must be challenged. The canonical cash-game code is unchanged.

| Ruleset | Opening LP value | Independent rational bracket, rounded outward |
| --- | ---: | --- |
| Canonical cash, ordinary ±0.5 and Mia ±1 | 0.2224503725673593 | [0.222450372567359257, 0.222450372567359411] |
| Uniform ±1, same current rules | 0.39585008608017813 | [0.395850086080177965, 0.395850086080178375] |

Both runs solve 61 local LPs by backward induction. The independent evaluator checks the resulting complete policies using rational dice probabilities, exactly normalized policy probabilities, and separate Bellman and signal-mass best responses. The maximum local LP primal residual was approximately 5.55e-17 in both runs.

The full uniform-stakes bracket rounds to the July LP reference **0.395850086080** at 12 decimal places. The reevaluated LP point exceeds the rounded reference by **1.7813e-13**. Uniform terminal utilities imply a first-player win probability between **69.7925043040088982% and 69.7925043040089188%**, which rounds to the July figure **69.7925043%**.

The historical CFR+ value **0.395829099997** is about **2.09861e-5** below the certified equilibrium. It remains a historical numerical reference. This regression reran the LP and rational certification. Since the uniform-stakes result agrees to the reported precision, no looking, blind-claim, reroll or Mia-response variant was needed to account for the difference between July and G1. Matching the value alone does not establish that every historical rule was identical.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training \
  python research/mia_july_regression.py
```

[Machine-readable results](../results/mia-july-regression/results.json)
