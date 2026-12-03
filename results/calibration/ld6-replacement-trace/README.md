# LD6 per-round proposal diagnostics

Scores in the table are milli-native. Every admitted branch starts from that seed’s certified Phase B checkpoint. Each branch executes one normal 17-round batch and one regular playing fit. The full trace records all per-round probes, per-seat centering costs on the encountered counterfactual values, and digest/entry-count checks for the exact strategic state. No production recipe or certification threshold changed.

| Seed | Mechanism | α | Initial normalized joint TV | Own-reach TV sums by seat | Immediate current | Teacher average after batch | Post-fit worst deployment |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | exact | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.490583 |
| 0 | played | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.490583 |
| 0 | played | 0.000244140625 | 0.000092 | 0.001801 / 0.004607 | 0.142722 | 0.000898 | 51.210847 |
| 0 | played | 0.0009765625 | 0.000369 | 0.007217 / 0.018422 | 0.570819 | 0.003591 | 50.770915 |
| 0 | played | 0.015625 | 0.005912 | 0.120235 / 0.293598 | 9.110728 | 0.057327 | 92.392381 |
| 0 | played | 0.0625 | 0.023699 | 0.541249 / 1.159471 | 39.713542 | 0.236073 | 82.580117 |
| 0 | played | 0.25 | 0.095409 | 3.084404 / 4.393962 | 162.760883 | 1.009750 | 83.690532 |
| 0 | played | 1 | 0.390605 | 22.544195 / 13.059917 | 601.290789 | 3.989449 | 58.684683 |
| 0 | shadow | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.490583 |
| 0 | shadow | 0.000244140625 | 0.000092 | 0.001801 / 0.004607 | 0.142722 | 0.000900 | 51.241487 |
| 0 | shadow | 0.015625 | 0.005912 | 0.120235 / 0.293598 | 9.110728 | 0.057473 | 93.374438 |
| 0 | shadow | 1 | 0.390605 | 22.544195 / 13.059917 | 601.290789 | 3.368501 | 74.865768 |
| 42 | exact | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.574697 |
| 42 | played | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.574697 |
| 42 | played | 0.000244140625 | 0.000092 | 0.001811 / 0.004579 | 0.147198 | 0.000602 | 16.007459 |
| 42 | played | 0.0009765625 | 0.000368 | 0.007256 / 0.018312 | 0.588703 | 0.002409 | 14.862712 |
| 42 | played | 0.015625 | 0.005889 | 0.120319 / 0.291560 | 9.390404 | 0.038449 | 28.063136 |
| 42 | played | 0.0625 | 0.023620 | 0.534754 / 1.147992 | 41.796870 | 0.157952 | 38.049779 |
| 42 | played | 0.25 | 0.095344 | 2.957729 / 4.300594 | 170.908776 | 0.659036 | 62.358012 |
| 42 | played | 1 | 0.396320 | 21.546222 / 11.986341 | 620.747658 | 2.612598 | 131.647982 |
| 42 | shadow | 0 | 0.000000 | 0.000000 / 0.000000 | 0.000000 | 0.000000 | 0.574697 |
| 42 | shadow | 0.000244140625 | 0.000092 | 0.001811 / 0.004579 | 0.147198 | 0.000604 | 16.201264 |
| 42 | shadow | 0.015625 | 0.005889 | 0.120319 / 0.291560 | 9.390404 | 0.038570 | 28.018032 |
| 42 | shadow | 1 | 0.396320 | 21.546222 / 11.986341 | 620.747658 | 2.177662 | 194.599624 |

At α = 0, both Played and Shadow agree bitwise with the exact B continuation in the teacher arrays and fitted playing weights. The original Played checks at the overlapping admission points reproduce the previously archived teacher and playing state digests. Both experimental routes leave cumulative regret, realization average and innovation untouched by the introduction of the proposal. Their subsequent updates can diverge because they use different baselines and played reaches.

Reproduce with `PYTHONPATH=training python training/audit_ld6_replacement_trace.py RUNS B_MATRIX results/calibration/ld6-admission-diagnostics/admission.jsonl`.
