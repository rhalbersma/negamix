## Final generation and late windows (per seed)

| run | gens | games | zp final | search(step avg) final | deployed final | step smp final | round avg final | round smp final | deployed mean last 10 | deployed max last 3 | zp max last 3 | train wall s | search NNUE rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1/round_avg_s0 | 50 | 6400 | 0.540 | 0.897 | 0.920 | 1.510 | 0.920 | 1.239 | 0.692 | 0.920 | 0.540 | 1274 | 2400000 |
| p1/round_avg_s42 | 50 | 6400 | 0.317 | 0.964 | 0.548 | 1.440 | 0.548 | 0.855 | 0.515 | 0.600 | 0.350 | 1278 | 2400000 |
| p1/round_smp_s0 | 50 | 6400 | 0.303 | 0.668 | 0.591 | 1.076 | 0.210 | 0.591 | 0.754 | 0.642 | 0.320 | 1248 | 2400000 |
| p1/round_smp_s42 | 50 | 6400 | 0.329 | 0.918 | 0.852 | 1.336 | 0.499 | 0.852 | 0.944 | 1.400 | 0.329 | 1301 | 2400000 |
| p1/step_smp_s0 | 50 | 6400 | 0.288 | 0.466 | 1.219 | 1.219 | 0.374 | 0.628 | 1.268 | 1.325 | 0.288 | 2246 | 4019475 |
| p1/step_smp_s42 | 50 | 6400 | 0.302 | 0.649 | 1.305 | 1.305 | 0.373 | 0.841 | 1.287 | 1.511 | 0.324 | 2329 | 4211550 |

## Arm means over seeds

| arm | seeds | zp | search(step avg) | deployed | step smp | round avg | round smp | deployed @3200 games | zp @3200 games |
|---|---|---|---|---|---|---|---|---|---|
| p1/round_avg | 2 | 0.428 | 0.931 | 0.734 | 1.475 | 0.734 | 1.047 | 0.521 | 0.453 |
| p1/round_smp | 2 | 0.316 | 0.793 | 0.721 | 1.206 | 0.354 | 0.721 | 0.878 | 0.473 |
| p1/step_smp | 2 | 0.295 | 0.557 | 1.262 | 1.262 | 0.373 | 0.734 | 1.444 | 0.340 |

## Crossings (first / sustained = end of the first 32 consecutive evaluations at or below)

| run | metric | <= 0.3 first / sustained | <= 0.2 first / sustained | <= 0.1 first / sustained |
|---|---|---|---|---|
| p1/round_avg_s0 | zp | 11 / - | - / - | - / - |
| p1/round_avg_s0 | deployed | 7 / - | - / - | - / - |
| p1/round_avg_s42 | zp | 8 / - | 40 / - | - / - |
| p1/round_avg_s42 | deployed | 6 / - | 13 / - | - / - |
| p1/round_smp_s0 | zp | 5 / - | - / - | - / - |
| p1/round_smp_s0 | deployed | - / - | - / - | - / - |
| p1/round_smp_s42 | zp | 15 / - | - / - | - / - |
| p1/round_smp_s42 | deployed | - / - | - / - | - / - |
| p1/step_smp_s0 | zp | 41 / - | - / - | - / - |
| p1/step_smp_s0 | deployed | - / - | - / - | - / - |
| p1/step_smp_s42 | zp | - / - | - / - | - / - |
| p1/step_smp_s42 | deployed | - / - | - / - | - / - |

## At matched train wall time (limit = smallest final across runs: 1248)

| arm | zp | deployed | games reached |
|---|---|---|---|
| p1/round_avg | 0.321 | 0.707 | 6144 |
| p1/round_smp | 0.306 | 0.614 | 6272 |
| p1/step_smp | 0.379 | 1.411 | 3584 |

## At matched NNUE search rows (limit = smallest final across runs: 2400000)

| arm | zp | deployed | games reached |
|---|---|---|---|
| p1/round_avg | 0.428 | 0.734 | 6400 |
| p1/round_smp | 0.316 | 0.721 | 6400 |
| p1/step_smp | 0.350 | 1.369 | 3776 |

## Curves (arm mean over seeds; every 5 generations)

| arm | gen | games | train wall s | NNUE rows | zp | deployed | search(step avg) | zero-range BR targets/gen |
|---|---|---|---|---|---|---|---|---|
| p1/round_avg | 0 | 0 | 0 | - | 1.202 | 0.574 | 0.827 | - |
| p1/round_avg | 5 | 640 | 75 | 240000 | 0.453 | 0.591 | 0.759 | - |
| p1/round_avg | 10 | 1280 | 204 | 480000 | 0.285 | 0.330 | 0.723 | - |
| p1/round_avg | 15 | 1920 | 338 | 720000 | 0.299 | 0.556 | 0.899 | - |
| p1/round_avg | 20 | 2560 | 477 | 960000 | 0.321 | 0.418 | 0.801 | - |
| p1/round_avg | 25 | 3200 | 609 | 1200000 | 0.453 | 0.521 | 0.831 | - |
| p1/round_avg | 30 | 3840 | 738 | 1440000 | 0.463 | 0.466 | 0.865 | - |
| p1/round_avg | 35 | 4480 | 874 | 1680000 | 0.364 | 0.447 | 0.872 | - |
| p1/round_avg | 40 | 5120 | 1010 | 1920000 | 0.274 | 0.420 | 0.960 | - |
| p1/round_avg | 45 | 5760 | 1145 | 2160000 | 0.338 | 0.520 | 0.850 | - |
| p1/round_avg | 50 | 6400 | 1276 | 2400000 | 0.428 | 0.734 | 0.931 | - |
| p1/round_smp | 0 | 0 | 0 | - | 1.202 | 0.700 | 0.827 | - |
| p1/round_smp | 5 | 640 | 78 | 240000 | 0.446 | 0.822 | 0.773 | - |
| p1/round_smp | 10 | 1280 | 206 | 480000 | 0.366 | 0.933 | 0.720 | - |
| p1/round_smp | 15 | 1920 | 337 | 720000 | 0.294 | 0.782 | 0.695 | - |
| p1/round_smp | 20 | 2560 | 471 | 960000 | 0.378 | 0.961 | 0.953 | - |
| p1/round_smp | 25 | 3200 | 604 | 1200000 | 0.473 | 0.878 | 0.758 | - |
| p1/round_smp | 30 | 3840 | 731 | 1440000 | 0.452 | 0.721 | 0.768 | - |
| p1/round_smp | 35 | 4480 | 866 | 1680000 | 0.344 | 0.876 | 0.813 | - |
| p1/round_smp | 40 | 5120 | 1002 | 1920000 | 0.308 | 0.919 | 0.772 | - |
| p1/round_smp | 45 | 5760 | 1139 | 2160000 | 0.309 | 0.935 | 0.907 | - |
| p1/round_smp | 50 | 6400 | 1275 | 2400000 | 0.316 | 0.721 | 0.793 | - |
| p1/step_smp | 0 | 0 | 0 | - | 1.202 | 1.366 | 0.827 | - |
| p1/step_smp | 5 | 640 | 134 | 408975 | 0.465 | 1.286 | 0.839 | - |
| p1/step_smp | 10 | 1280 | 350 | 801975 | 0.374 | 1.258 | 0.873 | - |
| p1/step_smp | 15 | 1920 | 592 | 1192388 | 0.430 | 1.347 | 0.657 | - |
| p1/step_smp | 20 | 2560 | 833 | 1621312 | 0.366 | 1.350 | 0.768 | - |
| p1/step_smp | 25 | 3200 | 1079 | 2028075 | 0.340 | 1.444 | 0.773 | - |
| p1/step_smp | 30 | 3840 | 1322 | 2433338 | 0.339 | 1.480 | 0.892 | - |
| p1/step_smp | 35 | 4480 | 1566 | 2845725 | 0.412 | 1.160 | 0.627 | - |
| p1/step_smp | 40 | 5120 | 1815 | 3269475 | 0.352 | 1.384 | 0.684 | - |
| p1/step_smp | 45 | 5760 | 2050 | 3698138 | 0.319 | 1.307 | 0.787 | - |
| p1/step_smp | 50 | 6400 | 2288 | 4115512 | 0.295 | 1.262 | 0.557 | - |

## Work per generation (arm mean over seeds and generations)

| arm | search_searches | search_full_depth | root_records | internal_records | outcome_targets | frac_value_targets_terminal_return | forward_rows_search | search_expanded_nodes |
|---|---|---|---|---|---|---|---|---|
| p1/round_avg | 237 | 109 | 237 | 1.18e+03 | 237 | 0.143 | 4.8e+04 | 4.57e+04 |
| p1/round_smp | 238 | 110 | 238 | 1.19e+03 | 238 | 0.143 | 4.8e+04 | 4.59e+04 |
| p1/step_smp | 624 | 279 | 624 | 1.68e+03 | 624 | 0.213 | 8.23e+04 | 7.8e+04 |
