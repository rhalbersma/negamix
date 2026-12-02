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

## S5a: exact historical replay (fixed reference rule)

| Game, cut | Rounds | Rows below / rows | Replay vs oracle | Prefix strategic | Last continuation per state (reuse) | Oracle average | Replay log | Log bytes per round | Checkpoint (evaluator) | Logged solves / updates | Replay seconds | Search seconds | Full-depth strategic | Query-time re-run (one state): time, accumulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 | 16 | 9 / 12 | bitwise | 216 B | 144 B | 144 B | 4.1 KiB | 264 | 6.8 KiB | 33 / 64 | 0.000257 | 0.000224 | 864 B | - |
| kuhn d1 | 64 | 9 / 12 | bitwise | 216 B | 144 B | 144 B | 15.3 KiB | 245 | 22.1 KiB | 111 / 256 | 0.000639 | 0.000723 | 864 B | - |
| kuhn d1 | 256 | 9 / 12 | bitwise | 216 B | 144 B | 144 B | 53.5 KiB | 214 | 76.0 KiB | 301 / 1024 | 0.00589 | 0.00183 | 864 B | - |
| kuhn d1 | 1024 | 9 / 12 | bitwise | 216 B | 144 B | 144 B | 193.0 KiB | 193 | 276.6 KiB | 822 / 4096 | 0.004 | 0.0057 | 864 B | 0.00453 s, 96 B |
| kuhn13 d1 | 16 | 39 / 52 | bitwise | 936 B | 624 B | 624 B | 14.5 KiB | 927 | 19.9 KiB | 34 / 64 | 0.00337 | 0.00317 | 3.7 KiB | - |
| kuhn13 d1 | 64 | 39 / 52 | bitwise | 936 B | 624 B | 624 B | 49.1 KiB | 785 | 58.6 KiB | 94 / 256 | 0.00709 | 0.00746 | 3.7 KiB | - |
| kuhn13 d1 | 256 | 39 / 52 | bitwise | 936 B | 624 B | 624 B | 176.9 KiB | 708 | 202.1 KiB | 284 / 1024 | 0.0172 | 0.019 | 3.7 KiB | - |
| kuhn13 d1 | 1024 | 39 / 52 | bitwise | 936 B | 624 B | 624 B | 688.9 KiB | 689 | 777.0 KiB | 1047 / 4096 | 0.0575 | 0.0649 | 3.7 KiB | 0.0685 s, 416 B |
| kuhn13 d2 | 16 | 13 / 52 | bitwise | 2.7 KiB | 208 B | 208 B | 7.0 KiB | 450 | 9.6 KiB | 16 / 32 | 0.00198 | 0.00169 | 3.7 KiB | - |
| kuhn13 d2 | 64 | 13 / 52 | bitwise | 2.7 KiB | 208 B | 208 B | 28.1 KiB | 450 | 32.8 KiB | 64 / 128 | 0.00501 | 0.00518 | 3.7 KiB | - |
| kuhn13 d2 | 256 | 13 / 52 | bitwise | 2.7 KiB | 208 B | 208 B | 112.5 KiB | 450 | 125.8 KiB | 256 / 512 | 0.016 | 0.0195 | 3.7 KiB | - |
| kuhn13 d2 | 1024 | 13 / 52 | bitwise | 2.7 KiB | 208 B | 208 B | 450.0 KiB | 450 | 497.8 KiB | 1024 / 2048 | 0.0567 | 0.0719 | 3.7 KiB | 0.0654 s, 208 B |
| leduc d2 | 16 | 279 / 288 | bitwise | 936 B | 6.5 KiB | 6.5 KiB | 21.1 KiB | 1348 | 44.1 KiB | 216 / 256 | 0.045 | 0.0436 | 29.2 KiB | - |
| leduc d2 | 64 | 279 / 288 | bitwise | 936 B | 6.5 KiB | 6.5 KiB | 81.1 KiB | 1298 | 123.0 KiB | 807 / 1024 | 0.172 | 0.169 | 29.2 KiB | - |
| leduc d2 | 256 | 279 / 288 | bitwise | 936 B | 6.5 KiB | 6.5 KiB | 321.4 KiB | 1286 | 438.8 KiB | 3171 / 4096 | 0.863 | 0.864 | 29.2 KiB | - |
| leduc d2 | 1024 | 279 / 288 | bitwise | 936 B | 6.5 KiB | 6.5 KiB | 1.2 MiB | 1217 | 1.6 MiB | 11429 / 16384 | 2.56 | 2.8 | 29.2 KiB | 2.28 s, 432 B |
| leduc round | 16 | 270 / 288 | bitwise | 1.8 KiB | 6.3 KiB | 6.3 KiB | 39.4 KiB | 2524 | 70.8 KiB | 404 / 480 | 0.0376 | 0.037 | 29.2 KiB | - |
| leduc round | 64 | 270 / 288 | bitwise | 1.8 KiB | 6.3 KiB | 6.3 KiB | 156.7 KiB | 2507 | 224.1 KiB | 1597 / 1920 | 0.141 | 0.144 | 29.2 KiB | - |
| leduc round | 256 | 270 / 288 | bitwise | 1.8 KiB | 6.3 KiB | 6.3 KiB | 623.0 KiB | 2492 | 834.1 KiB | 6317 / 7680 | 0.574 | 0.569 | 29.2 KiB | - |
| leduc round | 1024 | 270 / 288 | bitwise | 1.8 KiB | 6.3 KiB | 6.3 KiB | 2.3 MiB | 2337 | 3.0 MiB | 22434 / 30720 | 2.82 | 2.33 | 29.2 KiB | 2.44 s, 432 B |
| leduc d4 | 16 | 198 / 288 | bitwise | 9.1 KiB | 4.6 KiB | 4.6 KiB | 63.5 KiB | 4066 | 105.3 KiB | 591 / 864 | 0.0371 | 0.0428 | 29.2 KiB | - |
| leduc d4 | 64 | 198 / 288 | bitwise | 9.1 KiB | 4.6 KiB | 4.6 KiB | 248.9 KiB | 3982 | 351.8 KiB | 2267 / 3456 | 0.0962 | 0.145 | 29.2 KiB | - |
| leduc d4 | 256 | 198 / 288 | bitwise | 9.1 KiB | 4.6 KiB | 4.6 KiB | 939.1 KiB | 3756 | 1.2 MiB | 8038 / 13824 | 0.334 | 0.393 | 29.2 KiB | - |
| leduc d4 | 1024 | 198 / 288 | bitwise | 9.1 KiB | 4.6 KiB | 4.6 KiB | 3.5 MiB | 3572 | 4.7 MiB | 28774 / 55296 | 1.57 | 1.54 | 29.2 KiB | 1.2 s, 144 B |
| ld6 d4 | 4 | 3108 / 3240 | bitwise | 25.8 KiB | 145.7 KiB | 145.7 KiB | 25.6 KiB | 6544 | 340.0 KiB | 34 / 80 | 0.146 | 0.151 | 632.8 KiB | - |
| ld6 d4 | 8 | 3108 / 3240 | bitwise | 25.8 KiB | 145.7 KiB | 145.7 KiB | 44.4 KiB | 5684 | 360.4 KiB | 48 / 160 | 0.159 | 0.195 | 632.8 KiB | - |
| ld6 d4 | 16 | 3108 / 3240 | bitwise | 25.8 KiB | 145.7 KiB | 145.7 KiB | 81.4 KiB | 5211 | 400.6 KiB | 74 / 320 | 0.213 | 0.298 | 632.8 KiB | - |
| ld6 d4 | 32 | 3108 / 3240 | bitwise | 25.8 KiB | 145.7 KiB | 145.7 KiB | 161.8 KiB | 5179 | 487.5 KiB | 145 / 640 | 0.364 | 0.634 | 632.8 KiB | 0.651 s, 75.4 KiB |

