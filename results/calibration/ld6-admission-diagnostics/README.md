# LD6 bounded Phase C diagnostics

Every arm starts from a verified certified B checkpoint. No production admission rule or Phase C certification is changed. The original first 32-fit C trace remains the unguarded reference.

## Frozen proposal-only fitting

| Seed | Adam steps | Fit wall s | Reach-weighted TV | Worst-row TV | Exact proposal exploitability | Masked training loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.00 | 0.378055 | 0.857430 | 601.290789 | 0.41390699 |
| 0 | 128 | 2.37 | 0.369868 | 0.844411 | 582.344688 | 0.35254084 |
| 0 | 256 | 2.82 | 0.413158 | 0.986142 | 571.128665 | 0.11513246 |
| 0 | 512 | 3.69 | 0.403515 | 0.906947 | 559.903180 | 0.04769036 |
| 0 | 1024 | 5.45 | 0.368986 | 0.885022 | 503.704685 | 0.03901803 |
| 0 | 2048 | 9.07 | 0.263793 | 0.795236 | 310.294700 | 0.01815632 |
| 42 | 0 | 0.00 | 0.376508 | 0.828576 | 620.747658 | 0.41049476 |
| 42 | 128 | 0.47 | 0.375017 | 0.838365 | 610.487349 | 0.37677478 |
| 42 | 256 | 0.93 | 0.388121 | 0.900285 | 589.316072 | 0.25258609 |
| 42 | 512 | 1.87 | 0.406410 | 0.910313 | 567.895582 | 0.05387634 |
| 42 | 1024 | 3.70 | 0.377358 | 0.886366 | 520.061627 | 0.04055406 |
| 42 | 2048 | 7.21 | 0.236899 | 0.786400 | 313.845043 | 0.02418100 |

The existing proposal regression uses the original masked target and learning-rate recipe. Strategic arrays, playing parameters, playing Adam state and the teacher clock stay frozen. These budgets show optimization progress and cannot establish a representation limit.

## One-batch gradual admission

| Seed | Alpha | Reach-weighted TV | Teacher current before update | Teacher average after batch | Teacher-conditioned | Own | Learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0 | 0.000000 | 0.000000 | 0.000000 | 0.490583 | 0.487683 | 0.438547 |
| 0 | 0.015625 | 0.005907 | 9.110728 | 0.057327 | 92.392381 | 86.821549 | 79.188242 |
| 0 | 0.0625 | 0.023628 | 39.713542 | 0.236073 | 82.580117 | 72.463836 | 82.437677 |
| 0 | 0.25 | 0.094514 | 162.760883 | 1.009750 | 83.690532 | 81.363730 | 82.183124 |
| 0 | 1.0 | 0.378055 | 601.290789 | 3.989449 | 58.684683 | 46.714572 | 56.879035 |
| 42 | 0.0 | 0.000000 | 0.000000 | 0.000000 | 0.566983 | 0.574697 | 0.568061 |
| 42 | 0.015625 | 0.005883 | 9.390404 | 0.038449 | 28.063136 | 27.922110 | 25.039304 |
| 42 | 0.0625 | 0.023532 | 41.796870 | 0.157952 | 35.492280 | 38.049779 | 31.482028 |
| 42 | 0.25 | 0.094127 | 170.908776 | 0.659036 | 58.161337 | 62.358012 | 53.620604 |
| 42 | 1.0 | 0.376508 | 620.747658 | 2.612598 | 116.642074 | 131.647982 | 106.701351 |

At alpha 0, the C control matches the B continuation bitwise in teacher arrays and playing weights. The table reports exact exploitability in milli-native units and one standard 17-round batch. A low teacher-average score can coexist with poor deployment after fitting.

## Smaller positive mixtures screened with exact best responses

| Seed | Alpha | Exact current exploitability | Current below 1 | Post-fit outcome |
| --- | ---: | ---: | --- | --- |
| 0 | 0.00390625 | 2.282158 | False | Unmeasured |
| 0 | 0.001953125 | 1.141452 | False | Unmeasured |
| 0 | 0.0009765625 | 0.570819 | True | teacher average 0.004. Deployment 50.771 / 46.017 / 49.846 |
| 0 | 0.000244140625 | 0.142722 | True | teacher average 0.001. Deployment 51.211 / 49.041 / 50.093 |
| 42 | 0.00390625 | 2.353370 | False | Unmeasured |
| 42 | 0.001953125 | 1.177166 | False | Unmeasured |
| 42 | 0.0009765625 | 0.588703 | True | teacher average 0.002. Deployment 14.566 / 14.126 / 14.863 |
| 42 | 0.000244140625 | 0.147198 | True | teacher average 0.001. Deployment 15.939 / 15.976 / 16.007 |

The whole-game current gate is a diagnostic oracle. It does not certify the post-fit deployed policy. A scalable local rule needs a two-seat strategic bound with counterfactual ranges and boundary certificates compatible with C6. The current experiments provide no sustained Phase C evidence.

Run `PYTHONPATH=training python training/audit_ld6_admission.py RUNS B_MATRIX --track TRACK` with `TRACK` equal to `pretrain`, `admission` or `guard`.
