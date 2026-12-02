# S5 results

## S5-0: tolerance satisfied vs budget exhausted (S4 reference rows re-run)

| Run | Trajectory vs S4 trace | Evaluations | Reuse accepted | Early accepted | Max, gap ≤ τ | Max, exhausted (gap > τ) | Max, no τ | Unreached | Cache | Exhausted share | Exhausted residual gap q50 / q90 / q99 / max | Untested gap q50 / q90 / max | Accepted gap max | Deployed (final) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ld6-d4-always | identical | 640 | 0 | 0 | 0 | 0 | 427 | 126 | 87 | 0.000 | - | 3.54e-09 / 0.0013 / 0.0013 | - | 5.155 |
| ld6-d4-fixed4-t1e-2 | identical | 640 | 408 | 19 | 0 | 0 | 0 | 126 | 87 | 0.000 | - | - | 0.0069 | 4.683 |
| ld6-d4-s3c-continue1e-3 | identical | 640 | 0 | 361 | 0 | 64 | 0 | 127 | 88 | 0.100 | 0.0013 / 0.0013 / 0.0013 / 0.0013 | - | 0.000663 | 4.706 |
| ld6-d4-s3c-reuse1e-2 | identical | 640 | 410 | 0 | 0 | 0 | 17 | 126 | 87 | 0.000 | - | 3.54e-09 / 4.39e-09 / 0.0013 | 0.0013 | 5.155 |
| leduc-d2-always | identical | 16384 | 0 | 0 | 0 | 0 | 16376 | 4 | 4 | 0.000 | - | 0.000552 / 0.0023 / 0.01 | - | 5.68 |
| leduc-d2-fixed16-t1e-2 | identical | 16384 | 4951 | 11425 | 0 | 0 | 0 | 4 | 4 | 0.000 | - | - | 0.01 | 4.906 |
| leduc-d2-s3c-continue1e-3 | identical | 16384 | 0 | 10720 | 438 | 5218 | 0 | 4 | 4 | 0.318 | 0.0019 / 0.0032 / 0.0082 / 0.01 | - | 0.001 | 5.76 |
| leduc-d2-s3c-reuse1e-2 | identical | 16384 | 6533 | 0 | 0 | 0 | 9843 | 4 | 4 | 0.000 | - | 0.000502 / 0.0022 / 0.012 | 0.01 | 5.361 |
| leduc-d4-always | identical | 55296 | 0 | 0 | 0 | 0 | 51639 | 3425 | 232 | 0.000 | - | 1.31e-10 / 0.001 / 0.032 | - | 23.71 |
| leduc-d4-fixed16-t1e-2 | identical | 55296 | 26272 | 25006 | 8 | 6 | 0 | 3754 | 250 | 0.000 | 0.011 / 0.011 / 0.011 / 0.011 | - | 0.01 | 20.26 |
| leduc-d4-s3c-continue1e-3 | identical | 55296 | 0 | 46065 | 519 | 5030 | 0 | 3444 | 238 | 0.091 | 0.002 / 0.0045 / 0.01 / 0.027 | - | 0.001 | 23.17 |
| leduc-d4-s3c-reuse1e-2 | identical | 55296 | 27251 | 0 | 0 | 0 | 24234 | 3582 | 229 | 0.000 | - | 8.25e-08 / 0.0012 / 0.021 | 0.01 | 19.78 |
| leduc-round-always | identical | 30720 | 0 | 0 | 0 | 0 | 30696 | 18 | 6 | 0.000 | - | 0.000299 / 0.0024 / 0.015 | - | 6.31 |
| leduc-round-fixed16-t1e-2 | identical | 30720 | 8280 | 22416 | 0 | 0 | 0 | 18 | 6 | 0.000 | - | - | 0.01 | 6.014 |
| leduc-round-s3c-continue1e-3 | identical | 30720 | 0 | 22069 | 781 | 7846 | 0 | 18 | 6 | 0.255 | 0.002 / 0.0039 / 0.0055 / 0.011 | - | 0.001 | 6.389 |
| leduc-round-s3c-reuse1e-2 | identical | 30720 | 8507 | 0 | 0 | 0 | 22189 | 18 | 6 | 0.000 | - | 0.000437 / 0.0025 / 0.017 | 0.01 | 6.125 |

