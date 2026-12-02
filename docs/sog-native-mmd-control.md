# Bounded tabular MMD control in native SoG

Both search agents store their local strategic state in tables and use the same frozen #76 exact-belief NNUE continuation and policy heads. The branch starts from the frozen reference in #79. It changes the active public-row update only. PUCT, the predictive DCFR+ opponent gadget, the two alternating seat passes, the per-iterate CFV handoff, and fifth-power realization averaging stay common. Growth decisions can differ as the policies change.

The MMD arm uses the conditional-Q moving-magnet operator from the archived spectral control. The original (.1, 1, .05) chip-coordinate controls become (.2, .5, .05) in BB. With opponent/chance reach (d_I), the force is the centered absolute action-CFV vector divided by (d_I) when positive. A zero denominator supplies zero force. Policy and magnet logits start with zero gauge. Each active row is updated in its own seat pass, then its magnet moves toward the new logits. Subtracting the arithmetic mean removes the redundant logit gauge and decoding uses stable softmax. This is the alternating behavioral control under a shared predictive gadget. The older spectral results concern a different deployment setting and also test simultaneous updates.

The C++ row test checks the first-update logit difference, magnet update, common-offset invariance, payoff-unit scaling, probability normalization and zero-reach behavior. No parameter tuning was applied to the deployed comparison.

## Deployment results

| Training seed | Simulations | PDCFR+ mixture (mBB/hand) | MMD mixture (mBB/hand) | PDCFR+ seconds | MMD seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 300 | 4.736 | 29.731 | 1.211 | 1.261 |
| 42 | 300 | 4.466 | 38.065 | 1.228 | 1.275 |
| 0 | 1,000 | 0.494 | 10.118 | 3.889 | 4.051 |
| 42 | 1,000 | 0.428 | 12.861 | 3.874 | 4.099 |

Each mixture is scored by exact best responses to the complete two-resolver realization mixture. The fixed grid is 0, 33, 100, 300 and 1,000 simulations on both frozen training seeds, with resolver seeds 0 and 42 in every cell. Each pair uses the two-seat deployment clock, excluding the independent best-response scoring. Historical work and action counts are in the raw rows. The fixed MMD operator improves with more search in this grid and remains much more exploitable than PDCFR+ at similar time. This result is limited to the tested operator, predictor and budgets.

```sh
ctest --test-dir build-cpp -R test_sog_mmd
PYTHONPATH="$PWD/build-cpp:$PWD/training" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 0 python training/benchmark_sog_mmd.py --output /tmp/sog-mmd-control.jsonl
```

[Raw deployment, work and timing](../results/sog-native-mmd-control/trace.jsonl)
