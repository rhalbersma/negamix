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

## S5b: compact commitments, exact LP witnesses at the deployed prefix

| Game, cut | Rounds | Rows below / rows | Oracle bytes | Commitment bytes (running bound) | Oracle | Re-solve (S2) | Gadget, exact CFVs | Gadget, running bound | Trunk-conditioned LP | Running-bound certificate | LP seconds: gadgets / trunk LP | Search seconds: plain / with bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 | 1024 | 9 / 12 | 144 B | 128 B | 3.555 | 84.55 | 2.016 | 2.016 | 1.218 | 4.807 | 0.0095 / 0.0061 | 0.01 / 0.01 |
| kuhn13 d1 | 1024 | 39 / 52 | 624 B | 448 B | 1.162 | 19.89 | 1.128 | 1.128 | 0.6563 | 2.779 | 0.014 / 0.0099 | 0.08 / 0.08 |
| kuhn13 d2 | 1024 | 13 / 52 | 208 B | 224 B | 0.7859 | 7.009 | 0.7859 | 0.7859 | 0.7859 | 1.994 | 0.0031 / 0.0033 | 0.11 / 0.10 |
| leduc d2 | 1024 | 279 / 288 | 6.5 KiB | 512 B | 4.906 | 9.386 | 3.241 | 3.608 | 1.08 | 5.874 | 0.063 / 0.035 | 2.74 / 2.30 |
| leduc round | 1024 | 270 / 288 | 6.3 KiB | 960 B | 6.014 | 19.41 | 5.059 | 5.424 | 2.063 | 7.234 | 0.083 / 0.027 | 2.28 / 2.75 |
| leduc d4 | 1024 | 198 / 288 | 4.6 KiB | 1.7 KiB | 20.26 | 294.3 | 16.96 | 16.82 | 11.12 | 21.63 | 0.13 / 0.032 | 1.38 / 1.39 |
| leduc d5 | 1024 | 117 / 288 | 2.7 KiB | 1.5 KiB | 14.93 | 275.9 | 13.89 | 13.87 | 8.319 | 15.23 | 0.11 / 0.025 | 0.60 / 0.54 |
| ld6 d2 | 32 | 3228 / 3240 | 151.3 KiB | 560 B | 4.743 | 4.629 | 4.738 | 4.738 | 4.594 | 4.743 | 0.98 / 0.38 | 0.75 / 0.81 |
| ld6 d4 | 32 | 3108 / 3240 | 145.7 KiB | 3.4 KiB | 4.683 | 4.682 | 4.682 | 4.682 | 4.682 | 4.683 | 0.86 / 0.39 | 0.57 / 0.84 |

Exploitability in milli-units (Leduc: mBB). Gadget witnesses: max-margin LP per (boundary state, seat).

| Game, cut | Trajectory unchanged | Replay | (state, seat) zero / tiny mass / all | Running bound − exact CFV min / max | Per-type excess over the commitment: re-solve | gadget exact | gadget running | trunk LP | Tiny-range probe (×1e-9) relative excess: normalized / raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 | yes | bitwise | 1 / 0 / 4 | -2.3e-15 / 2.5e-03 | 1.7e-01 | 1.4e-17 | 2.3e-15 | 3.3e-03 | 1.4e-17 / 5.6e-17 |
| kuhn13 d1 | yes | bitwise | 1 / 0 / 4 | -7.8e-16 / 7.8e-04 | 6.4e-03 | 2.8e-17 | 4.9e-17 | 3.2e-03 | 2.8e-17 / 1.5e-02 |
| kuhn13 d2 | yes | bitwise | 1 / 0 / 2 | -4.2e-17 / 6.5e-04 | 6.4e-03 | 0.0e+00 | 2.8e-17 | 9.1e-03 | -1.0e-10 / 9.5e-03 |
| leduc d2 | yes | bitwise | 0 / 0 / 16 | -1.1e-16 / 6.7e-04 | 1.5e-02 | 1.1e-16 | -6.0e-07 | 5.8e-03 | 8.4e-17 / 6.7e-02 |
| leduc round | yes | bitwise | 0 / 0 / 30 | -1.2e-16 / 4.4e-03 | 1.7e-02 | -7.9e-15 | -5.8e-09 | 1.0e-02 | -1.1e-14 / 2.9e-01 |
| leduc d4 | yes | bitwise | 6 / 0 / 54 | -1.4e-16 / 8.9e-03 | 1.6e-01 | 2.2e-16 | 2.2e-16 | 2.6e-02 | 2.8e-17 / 1.4e-01 |
| leduc d5 | yes | bitwise | 12 / 0 / 48 | -4.4e-16 / 7.0e-03 | 2.0e-01 | 3.2e-17 | 3.2e-17 | 7.7e-02 | 0.0e+00 / 4.7e-01 |
| ld6 d2 | yes | bitwise | 0 / 0 / 10 | -1.4e-17 / 1.4e-04 | 2.1e-04 | 6.9e-18 | 1.4e-17 | 4.5e-03 | 8.9e-11 / 7.3e-02 |
| ld6 d4 | yes | bitwise | 0 / 1 / 20 | -2.6e-18 / 2.6e-18 | 1.5e-03 | 8.7e-19 | 3.5e-18 | 1.5e-03 | 1.2e-18 / 5.0e-02 |

| Game, cut | Witness | obs 50 (or 2): margin BR-cont / forced / gain mBB | obs 53 |
|---|---:|---:|---:|
| leduc d2 | oracle | -0.0233 / -0.0233 / 0.00 | -0.1247 / -0.1247 / 0.00 |
| leduc d2 | resolve | -0.0035 / -0.0035 / 0.00 | -0.1403 / -0.1403 / 0.00 |
| leduc d2 | gadget-exact | +0.0000 / +0.0000 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc d2 | gadget-run | +0.0000 / +0.0000 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc d2 | trunk-LP | +0.0000 / +0.0000 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc round | oracle | -0.0098 / -0.0098 / -0.91 | -0.0797 / -0.0797 / 0.00 |
| leduc round | resolve | -0.0014 / -0.0014 / 0.00 | -0.0006 / -0.0006 / 0.00 |
| leduc round | gadget-exact | +0.0000 / +0.0000 / -0.93 | -0.0000 / -0.0000 / 0.00 |
| leduc round | gadget-run | +0.0000 / +0.0000 / -0.93 | +0.0000 / +0.0000 / 0.00 |
| leduc round | trunk-LP | +0.0000 / +0.0000 / -1.80 | +0.0000 / +0.0000 / 0.00 |
| leduc d4 | oracle | +0.0425 / +0.0425 / 0.00 | -0.0296 / -0.0296 / 0.00 |
| leduc d4 | resolve | +0.0002 / +0.0002 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc d4 | gadget-exact | +0.0000 / +0.0000 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc d4 | gadget-run | +0.0000 / +0.0000 / 0.00 | +0.0000 / +0.0000 / 0.00 |
| leduc d4 | trunk-LP | +0.0000 / +0.0000 / -1.96 | +0.0000 / +0.0000 / 0.00 |
| leduc d5 | oracle | +0.0180 / +0.0180 / 0.00 | -0.0339 / -0.0339 / 0.00 |
| leduc d5 | resolve | +0.5638 / +0.5638 / 12.53 | +0.2402 / +0.2402 / 0.00 |
| leduc d5 | gadget-exact | -0.0148 / -0.0148 / 0.00 | -0.0777 / -0.0777 / 0.00 |
| leduc d5 | gadget-run | -0.0421 / -0.0421 / 0.00 | -0.1164 / -0.1164 / 0.00 |
| leduc d5 | trunk-LP | +0.0000 / +0.0000 / -2.02 | +0.0000 / +0.0000 / 0.00 |
| ld6 d2 | oracle | -0.0270 / -0.0270 / 0.00 |
| ld6 d2 | resolve | -0.0297 / -0.0297 / 0.00 |
| ld6 d2 | gadget-exact | -0.0333 / -0.0333 / -4.80 |
| ld6 d2 | gadget-run | -0.0333 / -0.0333 / -4.80 |
| ld6 d2 | trunk-LP | +0.0000 / +0.0000 / -3.87 |
| ld6 d4 | oracle | -0.0271 / -0.0271 / 0.00 |
| ld6 d4 | resolve | -0.0276 / -0.0276 / 0.00 |
| ld6 d4 | gadget-exact | -0.0271 / -0.0271 / 0.00 |
| ld6 d4 | gadget-run | -0.0271 / -0.0271 / 0.00 |
| ld6 d4 | trunk-LP | -0.0257 / -0.0257 / 0.00 |

## S5c: asymptotic memory

| Game | Cut | N rows | P prefix | B below | States | T types | max_b rows | Full depth 4Nw | As implemented (oracle, reuse) | Minimal with oracle and reuse 4Pw + 2Bw | Always-solve + commitment: persistent 4Pw + 8(T + 2 states) | transient 5 max_b w | Full ÷ peak | Evaluator topology procedural / materialized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn | d1 | 12 | 3 | 9 | 2 | 12 | 6 | 864 B | 1.1 KiB | 504 B | 344 B | 480 B | 1.05 | 1.2 KiB / 3.9 KiB |
| kuhn | full | 12 | 12 | 0 | 0 | 0 | 0 | 864 B | - | - | - | - | - | - |
| kuhn13 | d1 | 52 | 13 | 39 | 2 | 52 | 26 | 3.7 KiB | 4.6 KiB | 2.1 KiB | 1.4 KiB | 2.0 KiB | 1.08 | 21.3 KiB / 91.9 KiB |
| kuhn13 | d2 | 52 | 39 | 13 | 1 | 26 | 13 | 3.7 KiB | 4.0 KiB | 3.1 KiB | 3.0 KiB | 1.0 KiB | 0.92 | 10.4 KiB / 37.1 KiB |
| kuhn13 | full | 52 | 52 | 0 | 0 | 0 | 0 | 3.7 KiB | - | - | - | - | - | - |
| leduc | d2 | 288 | 9 | 279 | 8 | 48 | 114 | 29.2 KiB | 40.1 KiB | 14.0 KiB | 1.4 KiB | 13.4 KiB | 1.98 | 32.0 KiB / 144.3 KiB |
| leduc | round | 288 | 18 | 270 | 15 | 90 | 18 | 29.2 KiB | 39.8 KiB | 14.5 KiB | 2.8 KiB | 2.1 KiB | 6.00 | 51.6 KiB / 159.3 KiB |
| leduc | d4 | 288 | 90 | 198 | 27 | 162 | 18 | 29.2 KiB | 37.0 KiB | 18.4 KiB | 10.8 KiB | 2.1 KiB | 2.26 | 83.6 KiB / 171.1 KiB |
| leduc | d5 | 288 | 171 | 117 | 24 | 144 | 9 | 29.2 KiB | 33.8 KiB | 22.9 KiB | 18.9 KiB | 1.1 KiB | 1.47 | 72.4 KiB / 126.3 KiB |
| leduc | full | 288 | 288 | 0 | 0 | 0 | 0 | 29.2 KiB | - | - | - | - | - | - |
| ld6 | d1 | 3240 | 6 | 3234 | 6 | 42 | 2293 | 632.8 KiB | 910.7 KiB | 304.4 KiB | 1.6 KiB | 537.4 KiB | 1.17 | 185.5 KiB / 24.8 MiB |
| ld6 | d2 | 3240 | 12 | 3228 | 5 | 60 | 2292 | 632.8 KiB | 910.2 KiB | 305.0 KiB | 2.9 KiB | 537.2 KiB | 1.17 | 182.3 KiB / 24.7 MiB |
| ld6 | d4 | 3240 | 132 | 3108 | 10 | 420 | 1608 | 632.8 KiB | 899.9 KiB | 317.2 KiB | 29.2 KiB | 376.9 KiB | 1.56 | 383.2 KiB / 24.8 MiB |
| ld6 | full | 3240 | 3240 | 0 | 0 | 0 | 0 | 632.8 KiB | - | - | - | - | - | - |

| Game, cut | Rounds | Always-solve ÷ fixed-rule histories | Seconds always / fixed | Fixed: oracle | Fixed: gadget (running) | Fixed: certificate | Always: oracle | Always: gadget (running) | Always: certificate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 | 1024 | 36.9 | 0.17 / 0.00 | 3.555 | 2.016 | 4.807 | 2.39 | 2.39 | 2.922 |
| kuhn13 d1 | 1024 | 32.1 | 2.51 / 0.08 | 1.162 | 1.128 | 2.779 | 2.003 | 2.003 | 2.418 |
| leduc d2 | 1024 | 4.8 | 14.04 / 2.78 | 4.906 | 3.608 | 5.874 | 5.68 | 5.197 | 6.048 |
| leduc round | 1024 | 4.9 | 12.93 / 2.50 | 6.014 | 5.424 | 7.234 | 6.31 | 5.846 | 6.802 |
| leduc d4 | 1024 | 7.2 | 11.62 / 1.86 | 20.26 | 16.82 | 21.63 | 23.71 | 18.84 | 25.36 |
| ld6 d4 | 32 | 14.6 | 10.32 / 0.73 | 4.683 | 4.682 | 4.683 | 5.155 | 5.155 | 5.155 |

