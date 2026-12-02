# S6 results

## S6a: frozen-network parity

| Game | Checkpoint | Phase | Parameters | Bytes (float64) | Search vs training forward, max |Δ| | Native typed values vs procedural targets × scale, max |Δ| | Value error, regular types: n: mean / max | tiny own range | zero own range | Reconstructed continuation at teacher ranges: ≤ τ / reached: gap median / max | Snapshot continuation gap median / max | Forward, all public states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn | R-E/kuhn-0 | E | 44,888 | 350.7 KiB | 2.2e-16 | d1: 0.0e+00 | 11: 8.9e-07 / 3.8e-06 | - | 1: 3.4e-06 / 3.4e-06 | 4/4: 5.1e-07 / 9.1e-07 | 1.9e-07 / 2.8e-07 | 0.29 ms (4 states) |
| kuhn13 | A-equal/kuhn13-0 | A | 61,608 | 481.3 KiB | 2.2e-16 | d1: 0.0e+00 | 52: 2.2e-06 / 8.5e-06 | - | - | 4/4: 1.1e-06 / 1.5e-06 | 1.1e-06 / 1.5e-06 | 0.59 ms (4 states) |
| kuhn13 | E/kuhn13-0 | E | 61,608 | 481.3 KiB | 4.4e-16 | d1: 0.0e+00 | 48: 1.1e-06 / 3.9e-06 | - | 4: 9.6e-07 / 2.7e-06 | 4/4: 3.4e-08 / 3.4e-08 | 4.6e-11 / 9.2e-11 | 0.60 ms (4 states) |
| leduc | E-quantal-log-1024/leduc-0 | E | 105,182 | 821.7 KiB | 1.3e-15 | round: 4.4e-16 | 87: 6.1e-04 / 2.6e-03 | - | 3: 8.0e-04 / 1.3e-03 | 30/30: 1.5e-04 / 9.7e-03 | 6.7e-06 / 8.4e-05 | 1.41 ms (96 states) |
| leduc | A-equal-t1e-4/leduc-0 | A | 105,182 | 821.7 KiB | 1.0e-15 | round: 4.4e-16 | 87: 4.5e-04 / 2.5e-03 | 3: 8.6e-04 / 1.5e-03 | - | 28/30: 1.2e-04 / 6.5e-02 | 1.4e-07 / 4.5e-06 | 1.41 ms (96 states) |
| ld6 | E-uniform/ld6-0 | E | 342,784 | 2.6 MiB | 1.8e-15 | d2: 0.0e+00 | 34: 4.3e-04 / 1.6e-03 | - | 20: 5.3e-02 / 6.6e-01 | 8/8: 5.1e-06 / 7.8e-06 | -2.1e-17 / 0.0e+00 | 9.36 ms (95 states) |
| ld6 | E-quantal/ld6-0 | E | 342,784 | 2.6 MiB | 1.2e-15 | d2: 0.0e+00 | 34: 3.9e-04 / 2.2e-03 | - | 20: 2.4e-02 / 1.3e-01 | 8/8: 9.0e-06 / 1.7e-04 | 0.0e+00 / 0.0e+00 | 10.00 ms (95 states) |

## S6b: neural continuation reconstruction (fixed rule, τ = 1e-2)

| Run | Mode | Deployed (oracle) milli-units | Histories | ÷ always | ÷ cold | Reuse advantage recovered | Neural accepted | Reuse accepted | Early accepted | Max, gap ≤ τ | Max, exhausted (residual q50 / max) | Untested / unreached / cache | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | always | 2.39 | 2.53e+07 | 1.000 | 7.49 | - | 0 | 0 | 0 | 0 | 0 | 2050 / 0 / 2046 | 0.2 |
| kuhn d1 (R-E/kuhn-0) | stored | 3.555 | 6.86e+05 | 0.027 | 0.20 | - | 0 | 1228 | 822 | 0 | 0 | 0 / 0 / 2046 | 0.0 |
| kuhn d1 (R-E/kuhn-0) | cold | 2.619 | 3.38e+06 | 0.133 | 1.00 | - | 0 | 0 | 4096 | 0 | 0 | 0 / 0 / 0 | 0.0 |
| kuhn d1 (R-E/kuhn-0) | check | 3.716 | 1.85e+06 | 0.073 | 0.55 | +0.57 | 2316 | 0 | 1780 | 0 | 0 | 0 / 0 / 0 | 1.3 |
| kuhn d1 (R-E/kuhn-0) | init | 3.483 | 1.47e+06 | 0.058 | 0.44 | +0.71 | 2682 | 0 | 1414 | 0 | 0 | 0 / 0 / 0 | 1.3 |
| kuhn d1 (R-E/kuhn-0) | values | 2.64 | 2.68e+06 | 0.106 | 0.79 | +0.26 | 1467 | 0 | 2629 | 0 | 0 | 0 / 0 / 0 | 1.5 |
| kuhn d1 (R-E/kuhn-0) | cold-cache | 2.619 | 1.71e+06 | 0.068 | 0.51 | - | 0 | 0 | 2050 | 0 | 0 | 0 / 0 / 2046 | 0.0 |
| kuhn13 d1 (E/kuhn13-0) | always | 2.003 | 6.58e+08 | 1.000 | 7.49 | - | 0 | 0 | 0 | 0 | 0 | 2050 / 0 / 2046 | 2.7 |
| kuhn13 d1 (E/kuhn13-0) | stored | 1.162 | 2.05e+07 | 0.031 | 0.23 | - | 0 | 1003 | 1047 | 0 | 0 | 0 / 0 / 2046 | 0.1 |
| kuhn13 d1 (E/kuhn13-0) | cold | 2.09 | 8.79e+07 | 0.133 | 1.00 | - | 0 | 0 | 4096 | 0 | 0 | 0 / 0 / 0 | 0.3 |
| kuhn13 d1 (E/kuhn13-0) | check | 0.4286 | 8.46e+06 | 0.013 | 0.10 | +1.18 | 3972 | 0 | 124 | 0 | 0 | 0 / 0 / 0 | 1.4 |
| kuhn13 d1 (E/kuhn13-0) | init | 0.531 | 8.41e+06 | 0.013 | 0.10 | +1.18 | 3976 | 0 | 120 | 0 | 0 | 0 / 0 / 0 | 1.9 |
| kuhn13 d1 (E/kuhn13-0) | values | 2.18 | 9.3e+07 | 0.141 | 1.06 | -0.08 | 0 | 0 | 4096 | 0 | 0 | 0 / 0 / 0 | 1.7 |
| kuhn13 d1 (E/kuhn13-0) | cold-cache | 2.09 | 4.45e+07 | 0.068 | 0.51 | - | 0 | 0 | 2050 | 0 | 0 | 0 / 0 / 2046 | 0.3 |
| ld6 d2 (E-uniform/ld6-0) | always | 4.478 | 8.06e+08 | 1.000 | 0.51 | - | 0 | 0 | 0 | 0 | 0 | 256 / 3 / 61 | 6.1 |
| ld6 d2 (E-uniform/ld6-0) | stored | 4.743 | 9.35e+07 | 0.116 | 0.06 | - | 0 | 250 | 6 | 0 | 0 | 0 / 3 / 61 | 0.9 |
| ld6 d2 (E-uniform/ld6-0) | cold | 4.743 | 1.57e+09 | 1.945 | 1.00 | - | 0 | 0 | 316 | 0 | 0 | 0 / 4 / 0 | 12.6 |
| ld6 d2 (E-uniform/ld6-0) | check | 4.535 | 1.43e+09 | 1.772 | 0.91 | +0.09 | 247 | 0 | 69 | 0 | 0 | 0 / 4 / 0 | 12.3 |
| ld6 d2 (E-uniform/ld6-0) | init | 4.506 | 1.59e+09 | 1.979 | 1.02 | -0.02 | 247 | 0 | 9 | 60 | 0 | 0 / 4 / 0 | 13.4 |
| ld6 d2 (E-uniform/ld6-0) | values | 4.813 | 1.75e+09 | 2.167 | 1.11 | -0.12 | 97 | 0 | 134 | 85 | 0 | 0 / 4 / 0 | 15.6 |
| ld6 d2 (E-uniform/ld6-0) | cold-cache | 4.743 | 8.38e+08 | 1.040 | 0.53 | - | 0 | 0 | 256 | 0 | 0 | 0 / 3 / 61 | 7.4 |
| ld6 d4 (E-uniform/ld6-0) | always | 5.155 | 1.47e+09 | 1.000 | 1.34 | - | 0 | 0 | 0 | 0 | 0 | 427 / 126 / 87 | 9.6 |
| ld6 d4 (E-uniform/ld6-0) | stored | 4.683 | 1.01e+08 | 0.068 | 0.09 | - | 0 | 408 | 19 | 0 | 0 | 0 / 126 / 87 | 0.7 |
| ld6 d4 (E-uniform/ld6-0) | cold | 4.683 | 1.1e+09 | 0.748 | 1.00 | - | 0 | 0 | 427 | 0 | 0 | 0 / 213 / 0 | 10.3 |
| ld6 d4 (E-uniform/ld6-0) | check | 5.132 | 1.1e+09 | 0.747 | 1.00 | +0.00 | 363 | 0 | 64 | 0 | 0 | 0 / 213 / 0 | 8.8 |
| ld6 d4 (E-uniform/ld6-0) | init | 5.146 | 1.1e+09 | 0.745 | 1.00 | +0.00 | 363 | 0 | 64 | 0 | 0 | 0 / 213 / 0 | 8.8 |
| ld6 d4 (E-uniform/ld6-0) | values | 4.838 | 1.19e+09 | 0.807 | 1.08 | -0.09 | 0 | 0 | 423 | 0 | 0 | 0 / 217 / 0 | 10.8 |
| ld6 d4 (E-uniform/ld6-0) | cold-cache | 4.683 | 1.09e+09 | 0.738 | 0.99 | - | 0 | 0 | 427 | 0 | 0 | 0 / 126 / 87 | 7.7 |
| ld6 d4 (E-quantal/ld6-0) | always | 5.155 | 1.47e+09 | 1.000 | 1.34 | - | 0 | 0 | 0 | 0 | 0 | 427 / 126 / 87 | 9.5 |
| ld6 d4 (E-quantal/ld6-0) | stored | 4.683 | 1.01e+08 | 0.068 | 0.09 | - | 0 | 408 | 19 | 0 | 0 | 0 / 126 / 87 | 0.7 |
| ld6 d4 (E-quantal/ld6-0) | cold | 4.683 | 1.1e+09 | 0.748 | 1.00 | - | 0 | 0 | 427 | 0 | 0 | 0 / 213 / 0 | 8.2 |
| ld6 d4 (E-quantal/ld6-0) | check | 5.129 | 1.1e+09 | 0.747 | 1.00 | +0.00 | 363 | 0 | 64 | 0 | 0 | 0 / 213 / 0 | 9.0 |
| ld6 d4 (E-quantal/ld6-0) | init | 5.128 | 1.1e+09 | 0.747 | 1.00 | +0.00 | 363 | 0 | 64 | 0 | 0 | 0 / 213 / 0 | 10.9 |
| ld6 d4 (E-quantal/ld6-0) | values | 4.899 | 1.19e+09 | 0.809 | 1.08 | -0.09 | 0 | 0 | 423 | 0 | 0 | 0 / 217 / 0 | 10.1 |
| ld6 d4 (E-quantal/ld6-0) | cold-cache | 4.683 | 1.09e+09 | 0.738 | 0.99 | - | 0 | 0 | 427 | 0 | 0 | 0 / 126 / 87 | 7.8 |
| leduc d2 (E-quantal-log-1024/leduc-0) | always | 5.68 | 1.98e+09 | 1.000 | 3.63 | - | 0 | 0 | 0 | 0 | 0 | 16376 / 4 / 4 | 13.5 |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | 4.906 | 4.14e+08 | 0.209 | 0.76 | - | 0 | 4951 | 11425 | 0 | 0 | 0 / 4 / 4 | 2.3 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | 5.754 | 5.45e+08 | 0.275 | 1.00 | - | 0 | 0 | 16376 | 0 | 0 | 0 / 8 / 0 | 3.4 |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | 4.626 | 4.51e+08 | 0.228 | 0.83 | +0.72 | 3311 | 0 | 13065 | 0 | 0 | 0 / 8 / 0 | 12.2 |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | 5.022 | 6.59e+08 | 0.333 | 1.21 | -0.87 | 2250 | 0 | 14126 | 0 | 0 | 0 / 8 / 0 | 12.0 |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | 4.707 | 6.82e+08 | 0.344 | 1.25 | -1.04 | 0 | 0 | 16376 | 0 | 0 | 0 / 8 / 0 | 13.8 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold-cache | 5.754 | 5.44e+08 | 0.275 | 1.00 | - | 0 | 0 | 16376 | 0 | 0 | 0 / 4 / 4 | 3.7 |
| leduc d4 (E-quantal-log-1024/leduc-0) | always | 23.71 | 1.54e+09 | 1.000 | 5.22 | - | 0 | 0 | 0 | 0 | 0 | 51639 / 3425 / 232 | 10.8 |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | 20.26 | 2.15e+08 | 0.140 | 0.73 | - | 0 | 26272 | 25006 | 8 | 6 (0.011 / 0.011) | 0 / 3754 / 250 | 1.3 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | 21.9 | 2.95e+08 | 0.192 | 1.00 | - | 0 | 0 | 51658 | 12 | 7 (0.011 / 0.012) | 0 / 3619 / 0 | 1.9 |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | 21.83 | 2.78e+08 | 0.181 | 0.94 | +0.21 | 10991 | 0 | 40400 | 6 | 6 (0.011 / 0.012) | 0 / 3893 / 0 | 8.0 |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | 21.43 | 2.95e+08 | 0.191 | 1.00 | +0.00 | 11275 | 0 | 40220 | 2 | 0 | 0 / 3799 / 0 | 7.5 |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | 25.58 | 3.2e+08 | 0.208 | 1.08 | -0.31 | 3 | 0 | 51562 | 0 | 0 | 0 / 3731 / 0 | 7.9 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold-cache | 21.9 | 2.92e+08 | 0.190 | 0.99 | - | 0 | 0 | 51658 | 12 | 7 (0.011 / 0.012) | 0 / 3440 / 179 | 2.1 |
| leduc d5 (E-quantal-log-1024/leduc-0) | always | 15.95 | 9.61e+08 | 1.000 | 7.06 | - | 0 | 0 | 0 | 0 | 0 | 46124 / 2870 / 158 | 6.3 |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | 14.93 | 8.83e+07 | 0.092 | 0.65 | - | 0 | 31488 | 14156 | 0 | 0 | 0 / 3142 / 366 | 0.5 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | 16.51 | 1.36e+08 | 0.142 | 1.00 | - | 0 | 0 | 45468 | 0 | 0 | 0 / 3684 / 0 | 0.9 |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | 14.75 | 1.06e+08 | 0.110 | 0.78 | +0.63 | 20943 | 0 | 25522 | 0 | 0 | 0 / 2687 / 0 | 5.5 |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | 14.69 | 1.16e+08 | 0.121 | 0.85 | +0.42 | 20768 | 0 | 25538 | 0 | 0 | 0 / 2846 / 0 | 5.3 |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | 16.9 | 1.38e+08 | 0.144 | 1.02 | -0.05 | 171 | 0 | 45866 | 0 | 0 | 0 / 3115 / 0 | 6.8 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold-cache | 16.51 | 1.27e+08 | 0.132 | 0.93 | - | 0 | 0 | 45468 | 0 | 0 | 0 / 2999 / 685 | 0.8 |
| leduc round (E-quantal-log-1024/leduc-0) | always | 6.31 | 1.89e+09 | 1.000 | 3.96 | - | 0 | 0 | 0 | 0 | 0 | 30696 / 18 / 6 | 12.0 |
| leduc round (E-quantal-log-1024/leduc-0) | stored | 6.014 | 3.88e+08 | 0.205 | 0.81 | - | 0 | 8280 | 22416 | 0 | 0 | 0 / 18 / 6 | 2.2 |
| leduc round (E-quantal-log-1024/leduc-0) | cold | 5.838 | 4.79e+08 | 0.253 | 1.00 | - | 0 | 0 | 30694 | 0 | 2 (0.011 / 0.011) | 0 / 24 / 0 | 2.7 |
| leduc round (E-quantal-log-1024/leduc-0) | check | 5.856 | 4.65e+08 | 0.245 | 0.97 | +0.15 | 2390 | 0 | 28306 | 0 | 0 | 0 / 24 / 0 | 10.2 |
| leduc round (E-quantal-log-1024/leduc-0) | init | 6.719 | 5.13e+08 | 0.271 | 1.07 | -0.37 | 2681 | 0 | 28015 | 0 | 0 | 0 / 24 / 0 | 11.8 |
| leduc round (E-quantal-log-1024/leduc-0) | values | 6.818 | 5.45e+08 | 0.287 | 1.14 | -0.72 | 1 | 0 | 30695 | 0 | 0 | 0 / 24 / 0 | 9.6 |
| leduc round (E-quantal-log-1024/leduc-0) | cold-cache | 5.838 | 4.78e+08 | 0.252 | 1.00 | - | 0 | 0 | 30694 | 0 | 2 (0.011 / 0.011) | 0 / 18 / 6 | 3.7 |
| leduc round (A-equal-t1e-4/leduc-0) | always | 6.31 | 1.89e+09 | 1.000 | 3.96 | - | 0 | 0 | 0 | 0 | 0 | 30696 / 18 / 6 | 13.3 |
| leduc round (A-equal-t1e-4/leduc-0) | stored | 6.014 | 3.88e+08 | 0.205 | 0.81 | - | 0 | 8280 | 22416 | 0 | 0 | 0 / 18 / 6 | 2.5 |
| leduc round (A-equal-t1e-4/leduc-0) | cold | 5.838 | 4.79e+08 | 0.253 | 1.00 | - | 0 | 0 | 30694 | 0 | 2 (0.011 / 0.011) | 0 / 24 / 0 | 3.4 |
| leduc round (A-equal-t1e-4/leduc-0) | check | 6.254 | 4.6e+08 | 0.243 | 0.96 | +0.21 | 2938 | 0 | 27757 | 0 | 1 (0.013 / 0.013) | 0 / 24 / 0 | 8.5 |
| leduc round (A-equal-t1e-4/leduc-0) | init | 7.324 | 5.15e+08 | 0.272 | 1.08 | -0.40 | 2971 | 0 | 27725 | 0 | 0 | 0 / 24 / 0 | 9.1 |
| leduc round (A-equal-t1e-4/leduc-0) | values | 6.87 | 5.49e+08 | 0.290 | 1.15 | -0.77 | 28 | 0 | 30667 | 1 | 0 | 0 / 24 / 0 | 11.2 |
| leduc round (A-equal-t1e-4/leduc-0) | cold-cache | 5.838 | 4.78e+08 | 0.252 | 1.00 | - | 0 | 0 | 30694 | 0 | 2 (0.011 / 0.011) | 0 / 18 / 6 | 3.0 |

| Run | Mode | Candidates | Accepted | Value rejections | Acceptance, last half | Candidate gap q10 / q50 / q90, last half | Value discrepancy q10 / q50 / q90, last half | Provider calls | Forwards | States evaluated | Provider / network seconds | Peak reconstruction buffer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | check | 4096 | 2316 | 0 | 0.77 | 0.0066 / 0.0094 / 0.011 | 4.5e-07 / 0.027 / 0.051 | 2048 | 4096 | 6144 | 1.2 / 1.0 | 240 B |
| kuhn d1 (R-E/kuhn-0) | init | 4096 | 2682 | 0 | 0.95 | 0.0051 / 0.009 / 0.0099 | 4.5e-07 / 0.022 / 0.04 | 2048 | 4096 | 6144 | 1.2 / 1.0 | 240 B |
| kuhn d1 (R-E/kuhn-0) | values | 4096 | 1467 | 1109 | 0.46 | 0.0042 / 0.0092 / 0.01 | 4.5e-07 / 0.016 / 0.043 | 2048 | 4096 | 6144 | 1.5 / 1.2 | 240 B |
| kuhn13 d1 (E/kuhn13-0) | check | 4096 | 3972 | 0 | 1.00 | 2e-08 / 0.00077 / 0.0027 | 0.064 / 0.066 / 0.069 | 2048 | 4096 | 6144 | 1.4 / 1.0 | 1.0 KiB |
| kuhn13 d1 (E/kuhn13-0) | init | 4096 | 3976 | 0 | 1.00 | 2e-08 / 0.001 / 0.0031 | 0.064 / 0.066 / 0.069 | 2048 | 4096 | 6144 | 1.8 / 1.3 | 1.0 KiB |
| kuhn13 d1 (E/kuhn13-0) | values | 4096 | 0 | 2927 | 0.00 | 2.2e-08 / 0.00045 / 0.018 | 0.042 / 0.075 / 0.11 | 2048 | 4096 | 6144 | 1.3 / 1.0 | 1.0 KiB |
| ld6 d2 (E-uniform/ld6-0) | check | 320 | 247 | 0 | 0.80 | 7e-17 / 7.6e-06 / 0.39 | 0.002 / 0.01 / 0.39 | 64 | 640 | 5632 | 1.4 / 1.1 | 151.8 KiB |
| ld6 d2 (E-uniform/ld6-0) | init | 320 | 247 | 0 | 0.80 | 6.8e-17 / 7.6e-06 / 0.39 | 0.0022 / 0.01 / 0.39 | 64 | 640 | 5632 | 1.5 / 1.1 | 151.8 KiB |
| ld6 d2 (E-uniform/ld6-0) | values | 320 | 97 | 150 | 0.47 | 7.1e-17 / 7.6e-06 / 0.39 | 0.0019 / 0.011 / 0.39 | 64 | 640 | 5632 | 1.5 / 1.2 | 151.8 KiB |
| ld6 d4 (E-uniform/ld6-0) | check | 640 | 363 | 0 | 0.54 | 0 / 1.3e-05 / 0.25 | 0.1 / 0.26 / 0.54 | 64 | 512 | 4352 | 1.1 / 0.9 | 149.0 KiB |
| ld6 d4 (E-uniform/ld6-0) | init | 640 | 363 | 0 | 0.54 | 0 / 1.3e-05 / 0.25 | 0.1 / 0.26 / 0.54 | 64 | 512 | 4352 | 1.2 / 0.9 | 149.0 KiB |
| ld6 d4 (E-uniform/ld6-0) | values | 640 | 0 | 359 | 0.00 | 0 / 1.3e-05 / 0.25 | 0.11 / 0.27 / 0.54 | 64 | 512 | 4352 | 1.3 / 1.0 | 149.0 KiB |
| ld6 d4 (E-quantal/ld6-0) | check | 640 | 363 | 0 | 0.54 | 0 / 7.1e-06 / 0.14 | 0.024 / 0.06 / 0.19 | 64 | 512 | 4352 | 1.1 / 0.9 | 149.0 KiB |
| ld6 d4 (E-quantal/ld6-0) | init | 640 | 363 | 0 | 0.54 | 0 / 7.1e-06 / 0.14 | 0.024 / 0.06 / 0.19 | 64 | 512 | 4352 | 1.3 / 1.0 | 149.0 KiB |
| ld6 d4 (E-quantal/ld6-0) | values | 640 | 0 | 359 | 0.00 | 0 / 7.7e-06 / 0.14 | 0.025 / 0.059 / 0.19 | 64 | 512 | 4352 | 1.2 / 0.9 | 149.0 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | 16384 | 3311 | 0 | 0.27 | 0.0022 / 0.021 / 0.1 | 0.015 / 0.059 / 0.16 | 2048 | 12288 | 190464 | 9.3 / 6.4 | 6.9 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | 16384 | 2250 | 0 | 0.17 | 0.0052 / 0.024 / 0.088 | 0.031 / 0.061 / 0.18 | 2048 | 12288 | 190464 | 8.1 / 5.5 | 6.9 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | 16384 | 0 | 2261 | 0.00 | 0.005 / 0.024 / 0.088 | 0.032 / 0.06 / 0.18 | 2048 | 12288 | 190464 | 9.6 / 6.6 | 6.9 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | 55296 | 10991 | 0 | 0.20 | 1.9e-05 / 0.11 / 0.97 | 0.095 / 0.52 / 2.2 | 2048 | 8192 | 135168 | 6.2 / 4.1 | 5.9 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | 55296 | 11275 | 0 | 0.20 | 1.5e-05 / 0.11 / 0.97 | 0.095 / 0.52 / 2.1 | 2048 | 8192 | 135168 | 5.7 / 3.7 | 5.9 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | 55296 | 3 | 10805 | 0.00 | 1.9e-05 / 0.11 / 1.1 | 0.099 / 0.54 / 2.2 | 2048 | 8192 | 135168 | 5.8 / 3.8 | 5.9 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | 49152 | 20943 | 0 | 0.44 | 1.5e-05 / 0.023 / 0.5 | 0.048 / 0.36 / 1.9 | 2048 | 6144 | 79872 | 4.6 / 3.1 | 3.9 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | 49152 | 20768 | 0 | 0.43 | 1.4e-05 / 0.03 / 0.5 | 0.048 / 0.35 / 1.9 | 2048 | 6144 | 79872 | 4.4 / 3.0 | 3.9 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | 49152 | 171 | 22475 | 0.00 | 1.7e-05 / 0.0049 / 0.52 | 0.088 / 0.42 / 1.9 | 2048 | 6144 | 79872 | 5.6 / 3.8 | 3.9 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | check | 30720 | 2390 | 0 | 0.09 | 0.011 / 0.063 / 0.29 | 0.042 / 0.13 / 0.43 | 2048 | 8192 | 184320 | 7.3 / 4.8 | 7.0 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | init | 30720 | 2681 | 0 | 0.10 | 0.01 / 0.057 / 0.26 | 0.035 / 0.12 / 0.4 | 2048 | 8192 | 184320 | 8.3 / 5.5 | 7.0 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | values | 30720 | 1 | 2700 | 0.00 | 0.011 / 0.057 / 0.28 | 0.035 / 0.12 / 0.42 | 2048 | 8192 | 184320 | 6.4 / 4.1 | 7.0 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | check | 30720 | 2938 | 0 | 0.11 | 0.0092 / 0.063 / 0.22 | 0.036 / 0.11 / 0.45 | 2048 | 8192 | 184320 | 5.9 / 3.7 | 7.0 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | init | 30720 | 2971 | 0 | 0.11 | 0.0093 / 0.058 / 0.23 | 0.032 / 0.11 / 0.45 | 2048 | 8192 | 184320 | 6.1 / 3.9 | 7.0 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | values | 30720 | 28 | 4010 | 0.00 | 0.0053 / 0.056 / 0.22 | 0.035 / 0.11 / 0.46 | 2048 | 8192 | 184320 | 7.4 / 4.7 | 7.0 KiB |

## S6c: compact deployment (deployed prefix fixed; milli-units)

| Run | Search mode | Oracle (diagnostic) | Gadget, exact CFVs | Gadget, running bound | Neural at deployed ranges | Neural + LP correction | Running certificate | Neural kept / corrected (state, seat) | Per-type excess: exact / run / neural / neural+LP | Zero / tiny mass / pairs | Commitment bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | stored | 3.555 | 2.016 | 2.016 | 6.195 | 2.016 | 4.807 | 0 / 3 | 1e-17 / 2e-15 / 4e-03 / 2e-15 | 1 / 0 / 4 | 128 B |
| kuhn d1 (R-E/kuhn-0) | cold | 2.619 | 2.431 | 2.431 | 6.207 | 2.431 | 3.143 | 0 / 3 | 0e+00 / 2e-15 / 6e-03 / 2e-15 | 1 / 0 / 4 | 128 B |
| kuhn d1 (R-E/kuhn-0) | check | 3.716 | 2.149 | 2.149 | 4.143 | 2.149 | 3.889 | 0 / 3 | 3e-17 / 2e-15 / 7e-04 / 2e-15 | 1 / 0 / 4 | 128 B |
| kuhn d1 (R-E/kuhn-0) | init | 3.483 | 2.087 | 2.087 | 3.555 | 2.087 | 3.634 | 0 / 3 | 0e+00 / 2e-15 / 2e-04 / 2e-15 | 1 / 0 / 4 | 128 B |
| kuhn d1 (R-E/kuhn-0) | values | 2.64 | 2.374 | 2.374 | 3.388 | 2.374 | 2.814 | 0 / 3 | 0e+00 / 2e-15 / 2e-03 / 2e-15 | 1 / 0 / 4 | 128 B |
| kuhn13 d1 (E/kuhn13-0) | stored | 1.162 | 1.128 | 1.128 | 0.6619 | 1.128 | 2.779 | 0 / 3 | 3e-17 / 5e-17 / 2e-03 / 5e-17 | 1 / 0 / 4 | 448 B |
| kuhn13 d1 (E/kuhn13-0) | cold | 2.09 | 2.055 | 2.055 | 1.714 | 2.055 | 2.467 | 0 / 3 | 3e-17 / 2e-17 / 1e-03 / 2e-17 | 1 / 0 / 4 | 448 B |
| kuhn13 d1 (E/kuhn13-0) | check | 0.4286 | 0.4286 | 0.4286 | 0.4286 | 0.4286 | 0.4286 | 0 / 3 | 7e-18 / 4e-17 / 9e-11 / 4e-17 | 1 / 0 / 4 | 448 B |
| kuhn13 d1 (E/kuhn13-0) | init | 0.531 | 0.531 | 0.531 | 0.531 | 0.531 | 0.531 | 0 / 3 | 7e-18 / 4e-17 / 9e-11 / 4e-17 | 1 / 0 / 4 | 448 B |
| kuhn13 d1 (E/kuhn13-0) | values | 2.18 | 2.02 | 2.021 | 1.7 | 2.021 | 2.58 | 0 / 3 | 1e-15 / 3e-16 / 9e-04 / 3e-16 | 1 / 0 / 4 | 448 B |
| ld6 d2 (E-uniform/ld6-0) | stored | 4.743 | 4.738 | 4.738 | 9.788 | 4.738 | 4.743 | 2 / 8 | 7e-18 / 1e-17 / 5e-03 / 1e-17 | 0 / 0 / 10 | 560 B |
| ld6 d2 (E-uniform/ld6-0) | cold | 4.743 | 4.738 | 4.738 | 9.788 | 4.738 | 4.743 | 2 / 8 | 6e-13 / 3e-17 / 5e-03 / 3e-17 | 0 / 0 / 10 | 560 B |
| ld6 d2 (E-uniform/ld6-0) | check | 4.535 | 4.447 | 4.447 | 9.569 | 4.527 | 4.575 | 2 / 8 | 4e-19 / 3e-17 / 5e-03 / 3e-17 | 0 / 0 / 10 | 560 B |
| ld6 d2 (E-uniform/ld6-0) | init | 4.506 | 4.405 | 4.405 | 9.651 | 4.502 | 4.547 | 2 / 8 | 3e-17 / 2e-17 / 5e-03 / 2e-17 | 0 / 0 / 10 | 560 B |
| ld6 d2 (E-uniform/ld6-0) | values | 4.813 | 4.812 | 4.812 | 9.863 | 4.812 | 4.815 | 2 / 8 | 1e-17 / 4e-17 / 5e-03 / 4e-17 | 0 / 0 / 10 | 560 B |
| ld6 d4 (E-uniform/ld6-0) | stored | 4.683 | 4.682 | 4.682 | 5.522 | 4.682 | 4.683 | 5 / 15 | 9e-19 / 3e-18 / 1e-03 / 3e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-uniform/ld6-0) | cold | 4.683 | 4.682 | 4.682 | 5.522 | 4.682 | 4.683 | 6 / 14 | 2e-18 / 3e-18 / 1e-03 / 3e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-uniform/ld6-0) | check | 5.132 | 5.128 | 5.128 | 6.051 | 5.132 | 5.132 | 7 / 13 | 7e-19 / 3e-18 / 1e-03 / 3e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-uniform/ld6-0) | init | 5.146 | 5.142 | 5.142 | 6.062 | 5.146 | 5.146 | 8 / 12 | 2e-12 / 2e-12 / 1e-03 / 2e-12 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-uniform/ld6-0) | values | 4.838 | 4.838 | 4.838 | 5.7 | 4.838 | 4.838 | 4 / 16 | 2e-18 / 4e-18 / 1e-03 / 4e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-quantal/ld6-0) | stored | 4.683 | 4.682 | 4.682 | 5.156 | 4.682 | 4.683 | 7 / 13 | 9e-19 / 3e-18 / 1e-03 / 3e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-quantal/ld6-0) | cold | 4.683 | 4.682 | 4.682 | 5.156 | 4.682 | 4.683 | 8 / 12 | 2e-18 / 3e-18 / 1e-03 / 3e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-quantal/ld6-0) | check | 5.129 | 5.129 | 5.129 | 5.661 | 5.129 | 5.129 | 10 / 10 | 3e-18 / 2e-18 / 1e-03 / 2e-18 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-quantal/ld6-0) | init | 5.128 | 5.128 | 5.128 | 5.66 | 5.128 | 5.128 | 8 / 12 | 3e-18 / 2e-12 / 1e-03 / 2e-12 | 0 / 1 / 20 | 3.4 KiB |
| ld6 d4 (E-quantal/ld6-0) | values | 4.899 | 4.899 | 4.899 | 5.39 | 4.899 | 4.899 | 2 / 18 | 2e-12 / 2e-12 / 1e-03 / 2e-12 | 0 / 1 / 20 | 3.4 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | 4.906 | 3.241 | 3.608 | 11.07 | 2.914 | 5.874 | 3 / 13 | 1e-16 / -6e-07 / 1e-02 / -2e-07 | 0 / 0 / 16 | 512 B |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | 5.754 | 3.725 | 4.11 | 10.25 | 4.108 | 6.654 | 2 / 14 | 6e-17 / -8e-08 / 8e-03 / -8e-08 | 0 / 0 / 16 | 512 B |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | 4.626 | 2.776 | 3.684 | 11.3 | 3.393 | 6.084 | 3 / 13 | 3e-17 / -7e-08 / 9e-03 / -7e-08 | 0 / 0 / 16 | 512 B |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | 5.022 | 3.986 | 4.303 | 17.85 | 4.273 | 6.086 | 1 / 15 | 1e-16 / -6e-08 / 1e-02 / -6e-08 | 0 / 0 / 16 | 512 B |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | 4.707 | 3.747 | 4.005 | 16.55 | 4.005 | 5.83 | 1 / 15 | 3e-17 / -1e-08 / 1e-02 / -1e-08 | 0 / 0 / 16 | 512 B |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | 20.26 | 16.96 | 16.82 | 78.88 | 16.82 | 21.63 | 8 / 40 | 2e-16 / 2e-16 / 5e-02 / 7e-19 | 6 / 0 / 54 | 1.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | 21.9 | 18.33 | 18.42 | 76.65 | 18.4 | 23.72 | 10 / 38 | 3e-17 / 2e-18 / 4e-02 / 2e-18 | 6 / 0 / 54 | 1.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | 21.83 | 18.3 | 18.26 | 77.22 | 18.26 | 22.95 | 9 / 39 | 5e-16 / 5e-16 / 5e-02 / 7e-18 | 6 / 0 / 54 | 1.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | 21.43 | 18.73 | 18.72 | 77.26 | 18.73 | 22.78 | 13 / 35 | 3e-15 / 3e-15 / 4e-02 / 2e-18 | 6 / 0 / 54 | 1.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | 25.58 | 20.21 | 19.76 | 77 | 21.86 | 27.09 | 11 / 37 | 4e-17 / 4e-17 / 4e-02 / 4e-17 | 6 / 0 / 54 | 1.7 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | 14.93 | 13.89 | 13.87 | 16.75 | 13.85 | 15.23 | 6 / 30 | 3e-17 / 3e-17 / 7e-02 / 3e-17 | 12 / 0 / 48 | 1.5 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | 16.51 | 15.57 | 15.58 | 25.06 | 15.58 | 16.68 | 6 / 30 | 3e-17 / 4e-17 / 7e-02 / 4e-17 | 12 / 0 / 48 | 1.5 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | 14.75 | 13.66 | 13.62 | 15.93 | 13.62 | 14.95 | 12 / 24 | 3e-17 / 1e-16 / 7e-02 / 1e-16 | 12 / 0 / 48 | 1.5 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | 14.69 | 13.57 | 13.49 | 15.07 | 13.49 | 14.88 | 12 / 24 | 1e-17 / 1e-17 / 7e-02 / 1e-17 | 12 / 0 / 48 | 1.5 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | 16.9 | 16.23 | 16.22 | 27.19 | 16.22 | 17.14 | 10 / 26 | 3e-17 / 3e-17 / 7e-02 / 3e-17 | 12 / 0 / 48 | 1.5 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | stored | 6.014 | 5.059 | 5.424 | 32.49 | 5.424 | 7.234 | 0 / 30 | -8e-15 / -6e-09 / 2e-02 / -6e-09 | 0 / 0 / 30 | 960 B |
| leduc round (E-quantal-log-1024/leduc-0) | cold | 5.838 | 4.904 | 5.592 | 32.76 | 5.592 | 7.329 | 0 / 30 | -8e-14 / -3e-08 / 2e-02 / -3e-08 | 0 / 0 / 30 | 960 B |
| leduc round (E-quantal-log-1024/leduc-0) | check | 5.856 | 4.793 | 5.587 | 32.56 | 5.587 | 7.589 | 0 / 30 | -2e-14 / -6e-08 / 2e-02 / -6e-08 | 0 / 0 / 30 | 960 B |
| leduc round (E-quantal-log-1024/leduc-0) | init | 6.719 | 5.635 | 6.121 | 38.61 | 6.121 | 7.968 | 0 / 30 | -2e-18 / -6e-08 / 2e-02 / -6e-08 | 0 / 0 / 30 | 960 B |
| leduc round (E-quantal-log-1024/leduc-0) | values | 6.818 | 5.707 | 5.984 | 39.31 | 5.984 | 7.869 | 0 / 30 | -3e-17 / -1e-08 / 2e-02 / -1e-08 | 0 / 0 / 30 | 960 B |
| leduc round (A-equal-t1e-4/leduc-0) | stored | 6.014 | 5.059 | 5.424 | 27.71 | 5.615 | 7.234 | 2 / 28 | -8e-15 / -6e-09 / 1e-02 / -6e-09 | 0 / 0 / 30 | 960 B |
| leduc round (A-equal-t1e-4/leduc-0) | cold | 5.838 | 4.904 | 5.592 | 27.97 | 5.677 | 7.329 | 1 / 29 | -8e-14 / -3e-08 / 1e-02 / -3e-08 | 0 / 0 / 30 | 960 B |
| leduc round (A-equal-t1e-4/leduc-0) | check | 6.254 | 5.196 | 5.68 | 27.69 | 5.717 | 7.522 | 3 / 27 | -6e-14 / -9e-09 / 1e-02 / -3e-11 | 0 / 0 / 30 | 960 B |
| leduc round (A-equal-t1e-4/leduc-0) | init | 7.324 | 6.464 | 6.748 | 30.54 | 6.863 | 8.325 | 3 / 27 | -4e-17 / -7e-09 / 1e-02 / -3e-11 | 0 / 0 / 30 | 960 B |
| leduc round (A-equal-t1e-4/leduc-0) | values | 6.87 | 6.118 | 6.4 | 29.82 | 6.491 | 7.808 | 2 / 28 | -4e-17 / -8e-07 / 1e-02 / -4e-07 | 0 / 0 / 30 | 960 B |

| Run | Search mode | Deployment | obs 50 (LD6: 2): margin BR-cont / forced | obs 53 |
|---|---:|---:|---:|---:|
| ld6 d2 (E-uniform/ld6-0) | stored | oracle | -0.027 / -0.027 |
| ld6 d2 (E-uniform/ld6-0) | stored | gadget-run | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | stored | neural | +0.001 / +0.001 |
| ld6 d2 (E-uniform/ld6-0) | stored | neural+LP | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | cold | oracle | -0.027 / -0.027 |
| ld6 d2 (E-uniform/ld6-0) | cold | gadget-run | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | cold | neural | +0.001 / +0.001 |
| ld6 d2 (E-uniform/ld6-0) | cold | neural+LP | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | check | oracle | -0.028 / -0.028 |
| ld6 d2 (E-uniform/ld6-0) | check | gadget-run | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | check | neural | +0.001 / +0.001 |
| ld6 d2 (E-uniform/ld6-0) | check | neural+LP | -0.034 / -0.034 |
| ld6 d2 (E-uniform/ld6-0) | init | oracle | -0.027 / -0.027 |
| ld6 d2 (E-uniform/ld6-0) | init | gadget-run | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | init | neural | +0.002 / +0.002 |
| ld6 d2 (E-uniform/ld6-0) | init | neural+LP | -0.034 / -0.034 |
| ld6 d2 (E-uniform/ld6-0) | values | oracle | -0.027 / -0.027 |
| ld6 d2 (E-uniform/ld6-0) | values | gadget-run | -0.033 / -0.033 |
| ld6 d2 (E-uniform/ld6-0) | values | neural | +0.001 / +0.001 |
| ld6 d2 (E-uniform/ld6-0) | values | neural+LP | -0.033 / -0.033 |
| ld6 d4 (E-uniform/ld6-0) | stored | oracle | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | stored | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | stored | neural | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | stored | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | cold | oracle | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | cold | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | cold | neural | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | cold | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | check | oracle | -0.026 / -0.026 |
| ld6 d4 (E-uniform/ld6-0) | check | gadget-run | -0.026 / -0.026 |
| ld6 d4 (E-uniform/ld6-0) | check | neural | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | check | neural+LP | -0.026 / -0.026 |
| ld6 d4 (E-uniform/ld6-0) | init | oracle | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | init | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | init | neural | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | init | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | values | oracle | -0.026 / -0.026 |
| ld6 d4 (E-uniform/ld6-0) | values | gadget-run | -0.026 / -0.026 |
| ld6 d4 (E-uniform/ld6-0) | values | neural | -0.027 / -0.027 |
| ld6 d4 (E-uniform/ld6-0) | values | neural+LP | -0.026 / -0.026 |
| ld6 d4 (E-quantal/ld6-0) | stored | oracle | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | stored | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | stored | neural | -0.028 / -0.028 |
| ld6 d4 (E-quantal/ld6-0) | stored | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | cold | oracle | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | cold | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | cold | neural | -0.028 / -0.028 |
| ld6 d4 (E-quantal/ld6-0) | cold | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | check | oracle | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | check | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | check | neural | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | check | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | init | oracle | -0.026 / -0.026 |
| ld6 d4 (E-quantal/ld6-0) | init | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | init | neural | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | init | neural+LP | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | values | oracle | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | values | gadget-run | -0.027 / -0.027 |
| ld6 d4 (E-quantal/ld6-0) | values | neural | -0.028 / -0.028 |
| ld6 d4 (E-quantal/ld6-0) | values | neural+LP | -0.027 / -0.027 |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | oracle | -0.023 / -0.023 | -0.125 / -0.125 |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | neural | +0.006 / +0.006 | +0.016 / +0.016 |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | neural+LP | +0.006 / +0.006 | +0.016 / +0.016 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | oracle | -0.025 / -0.025 | -0.124 / -0.124 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | neural | +0.002 / +0.002 | +0.022 / +0.022 |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | oracle | -0.006 / -0.006 | -0.045 / -0.045 |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | gadget-run | +0.000 / +0.000 | -0.000 / -0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | neural | +0.001 / +0.001 | +0.034 / +0.034 |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | neural+LP | +0.001 / +0.001 | +0.034 / +0.034 |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | oracle | -0.037 / -0.037 | -0.108 / -0.108 |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | neural | -0.017 / -0.017 | +0.063 / +0.063 |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | oracle | -0.036 / -0.036 | -0.108 / -0.108 |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | neural | -0.016 / -0.016 | +0.064 / +0.064 |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | oracle | +0.042 / +0.042 | -0.030 / -0.030 |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | neural | -0.054 / -0.054 | +0.035 / +0.035 |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | oracle | +0.062 / +0.062 | -0.035 / -0.035 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | neural | -0.040 / -0.040 | +0.026 / +0.026 |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | oracle | +0.056 / +0.056 | -0.045 / -0.045 |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | neural | -0.044 / -0.044 | +0.037 / +0.037 |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | oracle | +0.057 / +0.057 | -0.026 / -0.026 |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | neural | -0.054 / -0.054 | +0.041 / +0.041 |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | oracle | +0.066 / +0.066 | -0.027 / -0.027 |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | gadget-run | -0.000 / -0.000 | +0.000 / +0.000 |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | neural | -0.044 / -0.044 | +0.028 / +0.028 |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | neural+LP | -0.000 / -0.000 | +0.000 / +0.000 |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | oracle | +0.018 / +0.018 | -0.034 / -0.034 |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | gadget-run | -0.042 / -0.042 | -0.116 / -0.116 |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | neural | -0.043 / -0.043 | +0.047 / +0.047 |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | neural+LP | -0.099 / -0.099 | -0.116 / -0.116 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | oracle | -0.023 / -0.023 | -0.036 / -0.036 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | gadget-run | -0.084 / -0.084 | -0.086 / -0.086 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | neural | -0.021 / -0.021 | +0.054 / +0.054 |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | neural+LP | -0.074 / -0.074 | -0.086 / -0.086 |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | oracle | -0.015 / -0.015 | -0.028 / -0.028 |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | gadget-run | -0.075 / -0.075 | -0.128 / -0.128 |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | neural | -0.073 / -0.073 | +0.030 / +0.030 |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | neural+LP | -0.066 / -0.066 | -0.051 / -0.051 |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | oracle | -0.023 / -0.023 | -0.033 / -0.033 |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | gadget-run | -0.103 / -0.103 | -0.130 / -0.130 |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | neural | -0.072 / -0.072 | +0.032 / +0.032 |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | neural+LP | -0.048 / -0.048 | -0.049 / -0.049 |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | oracle | -0.021 / -0.021 | -0.026 / -0.026 |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | gadget-run | -0.084 / -0.084 | -0.074 / -0.074 |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | neural | -0.028 / -0.028 | +0.049 / +0.049 |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | neural+LP | -0.082 / -0.082 | -0.074 / -0.074 |
| leduc round (E-quantal-log-1024/leduc-0) | stored | oracle | -0.010 / -0.010 | -0.080 / -0.080 |
| leduc round (E-quantal-log-1024/leduc-0) | stored | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | stored | neural | -0.050 / -0.050 | +0.032 / +0.032 |
| leduc round (E-quantal-log-1024/leduc-0) | stored | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | cold | oracle | -0.005 / -0.005 | -0.066 / -0.066 |
| leduc round (E-quantal-log-1024/leduc-0) | cold | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | cold | neural | -0.042 / -0.042 | +0.032 / +0.032 |
| leduc round (E-quantal-log-1024/leduc-0) | cold | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | check | oracle | -0.004 / -0.004 | -0.063 / -0.063 |
| leduc round (E-quantal-log-1024/leduc-0) | check | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | check | neural | -0.047 / -0.047 | +0.035 / +0.035 |
| leduc round (E-quantal-log-1024/leduc-0) | check | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | init | oracle | +0.000 / +0.000 | -0.057 / -0.057 |
| leduc round (E-quantal-log-1024/leduc-0) | init | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | init | neural | -0.064 / -0.064 | +0.027 / +0.027 |
| leduc round (E-quantal-log-1024/leduc-0) | init | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | values | oracle | -0.001 / -0.001 | -0.059 / -0.059 |
| leduc round (E-quantal-log-1024/leduc-0) | values | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (E-quantal-log-1024/leduc-0) | values | neural | -0.062 / -0.062 | +0.024 / +0.024 |
| leduc round (E-quantal-log-1024/leduc-0) | values | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | stored | oracle | -0.010 / -0.010 | -0.080 / -0.080 |
| leduc round (A-equal-t1e-4/leduc-0) | stored | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | stored | neural | -0.040 / -0.040 | +0.029 / +0.029 |
| leduc round (A-equal-t1e-4/leduc-0) | stored | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | cold | oracle | -0.005 / -0.005 | -0.066 / -0.066 |
| leduc round (A-equal-t1e-4/leduc-0) | cold | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | cold | neural | -0.037 / -0.037 | +0.029 / +0.029 |
| leduc round (A-equal-t1e-4/leduc-0) | cold | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | check | oracle | -0.004 / -0.004 | -0.066 / -0.066 |
| leduc round (A-equal-t1e-4/leduc-0) | check | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | check | neural | -0.038 / -0.038 | +0.029 / +0.029 |
| leduc round (A-equal-t1e-4/leduc-0) | check | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | init | oracle | -0.009 / -0.009 | -0.051 / -0.051 |
| leduc round (A-equal-t1e-4/leduc-0) | init | gadget-run | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | init | neural | -0.038 / -0.038 | +0.024 / +0.024 |
| leduc round (A-equal-t1e-4/leduc-0) | init | neural+LP | +0.000 / +0.000 | +0.000 / +0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | values | oracle | -0.009 / -0.009 | -0.049 / -0.049 |
| leduc round (A-equal-t1e-4/leduc-0) | values | gadget-run | +0.000 / +0.000 | -0.000 / -0.000 |
| leduc round (A-equal-t1e-4/leduc-0) | values | neural | -0.033 / -0.033 | +0.026 / +0.026 |
| leduc round (A-equal-t1e-4/leduc-0) | values | neural+LP | +0.000 / +0.000 | -0.000 / -0.000 |

| Run | Search mode | Value head vs exact typed BR, regular: n: mean / max | tiny own range | zero own range |
|---|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | stored | 11: 0.025 / 0.231 | 1: 0.000 / 0.000 | - |
| kuhn d1 (R-E/kuhn-0) | cold | 11: 0.023 / 0.207 | 1: 0.000 / 0.000 | - |
| kuhn d1 (R-E/kuhn-0) | check | 11: 0.013 / 0.128 | 1: 0.000 / 0.000 | - |
| kuhn d1 (R-E/kuhn-0) | init | 11: 0.010 / 0.098 | 1: 0.000 / 0.000 | - |
| kuhn d1 (R-E/kuhn-0) | values | 11: 0.010 / 0.088 | 1: 0.000 / 0.000 | - |
| kuhn13 d1 (E/kuhn13-0) | stored | 51: 0.040 / 0.315 | 1: 0.140 / 0.140 | - |
| kuhn13 d1 (E/kuhn13-0) | cold | 51: 0.041 / 0.277 | 1: 0.139 / 0.139 | - |
| kuhn13 d1 (E/kuhn13-0) | check | 48: 0.037 / 0.278 | 4: 0.000 / 0.000 | - |
| kuhn13 d1 (E/kuhn13-0) | init | 48: 0.037 / 0.280 | 4: 0.000 / 0.000 | - |
| kuhn13 d1 (E/kuhn13-0) | values | 51: 0.042 / 0.276 | 1: 0.139 / 0.139 | - |
| ld6 d2 (E-uniform/ld6-0) | stored | 51: 0.046 / 0.462 | 9: 0.042 / 0.108 | - |
| ld6 d2 (E-uniform/ld6-0) | cold | 51: 0.046 / 0.462 | 9: 0.042 / 0.108 | - |
| ld6 d2 (E-uniform/ld6-0) | check | 51: 0.038 / 0.462 | 9: 0.042 / 0.108 | - |
| ld6 d2 (E-uniform/ld6-0) | init | 51: 0.038 / 0.461 | 9: 0.042 / 0.109 | - |
| ld6 d2 (E-uniform/ld6-0) | values | 51: 0.044 / 0.462 | 9: 0.042 / 0.109 | - |
| ld6 d4 (E-uniform/ld6-0) | stored | 286: 0.150 / 0.836 | 134: 0.094 / 0.470 | - |
| ld6 d4 (E-uniform/ld6-0) | cold | 286: 0.150 / 0.836 | 134: 0.094 / 0.470 | - |
| ld6 d4 (E-uniform/ld6-0) | check | 292: 0.157 / 0.836 | 128: 0.100 / 0.457 | - |
| ld6 d4 (E-uniform/ld6-0) | init | 292: 0.159 / 0.836 | 128: 0.103 / 0.457 | - |
| ld6 d4 (E-uniform/ld6-0) | values | 292: 0.153 / 0.836 | 128: 0.099 / 0.468 | - |
| ld6 d4 (E-quantal/ld6-0) | stored | 286: 0.131 / 0.894 | 134: 0.038 / 0.139 | - |
| ld6 d4 (E-quantal/ld6-0) | cold | 286: 0.131 / 0.894 | 134: 0.038 / 0.139 | - |
| ld6 d4 (E-quantal/ld6-0) | check | 292: 0.135 / 0.894 | 128: 0.036 / 0.205 | - |
| ld6 d4 (E-quantal/ld6-0) | init | 292: 0.135 / 0.894 | 128: 0.036 / 0.205 | - |
| ld6 d4 (E-quantal/ld6-0) | values | 292: 0.133 / 0.894 | 128: 0.041 / 0.139 | - |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | 48: 0.016 / 0.081 | - | - |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | 48: 0.019 / 0.094 | - | - |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | 48: 0.016 / 0.054 | - | - |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | 48: 0.031 / 0.097 | - | - |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | 48: 0.030 / 0.094 | - | - |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | 149: 0.303 / 4.892 | 13: 0.906 / 3.754 | - |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | 154: 0.314 / 4.272 | 8: 1.288 / 3.742 | - |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | 151: 0.303 / 4.629 | 11: 1.028 / 3.629 | - |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | 149: 0.295 / 4.822 | 13: 0.900 / 3.681 | - |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | 153: 0.323 / 4.549 | 9: 1.118 / 3.557 | - |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | 129: 0.233 / 2.018 | 15: 0.557 / 3.590 | - |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | 134: 0.349 / 2.512 | 10: 1.030 / 3.554 | - |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | 127: 0.248 / 2.111 | 17: 0.480 / 3.583 | - |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | 127: 0.231 / 2.084 | 17: 0.483 / 3.599 | - |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | 136: 0.330 / 2.615 | 8: 1.201 / 3.589 | - |
| leduc round (E-quantal-log-1024/leduc-0) | stored | 90: 0.055 / 0.616 | - | - |
| leduc round (E-quantal-log-1024/leduc-0) | cold | 90: 0.057 / 0.586 | - | - |
| leduc round (E-quantal-log-1024/leduc-0) | check | 90: 0.057 / 0.592 | - | - |
| leduc round (E-quantal-log-1024/leduc-0) | init | 90: 0.057 / 0.632 | - | - |
| leduc round (E-quantal-log-1024/leduc-0) | values | 90: 0.058 / 0.638 | - | - |
| leduc round (A-equal-t1e-4/leduc-0) | stored | 90: 0.059 / 0.650 | - | - |
| leduc round (A-equal-t1e-4/leduc-0) | cold | 90: 0.061 / 0.619 | - | - |
| leduc round (A-equal-t1e-4/leduc-0) | check | 90: 0.057 / 0.632 | - | - |
| leduc round (A-equal-t1e-4/leduc-0) | init | 90: 0.060 / 0.681 | - | - |
| leduc round (A-equal-t1e-4/leduc-0) | values | 90: 0.063 / 0.643 | - | - |

## S6d: scaling and performance

| Run | Mode | Exploitability (milli-units) | Histories | Seconds | Provider seconds | Neural calls / max batch / forwards | Corrective re-search frequency | Pinned-root certified loss (milli) | Persistent bytes required |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | full depth | 9.82e-11 | 1.13e+05 | 0.00 | - | - | - | - | 864 B |
| kuhn d1 (R-E/kuhn-0) | always | 2.39 | 2.53e+07 | 0.2 | 0.0 | 0 / 0 / 0 | - | 3.6 | 360 B |
| kuhn d1 (R-E/kuhn-0) | stored | 3.555 | 6.86e+05 | 0.0 | 0.0 | 0 / 0 / 0 | 0.40 | 2.44 | 360 B |
| kuhn d1 (R-E/kuhn-0) | cold | 2.619 | 3.38e+06 | 0.0 | 0.0 | 0 / 0 / 0 | - | 3.64 | 344 B |
| kuhn d1 (R-E/kuhn-0) | check | 3.716 | 1.85e+06 | 1.3 | 1.2 | 2048 / 2 / 4096 | 0.43 | 3.5 | 344 B + net 350.7 KiB |
| kuhn d1 (R-E/kuhn-0) | init | 3.483 | 1.47e+06 | 1.3 | 1.2 | 2048 / 2 / 4096 | 0.35 | 3.58 | 344 B + net 350.7 KiB |
| kuhn d1 (R-E/kuhn-0) | values | 2.64 | 2.68e+06 | 1.5 | 1.5 | 2048 / 2 / 4096 | 0.64 | 3.64 | 344 B + net 350.7 KiB |
| kuhn d1 (R-E/kuhn-0) | cold-cache | 2.619 | 1.71e+06 | 0.0 | 0.0 | 0 / 0 / 0 | - | 3.64 | 344 B |
| kuhn13 d1 (E/kuhn13-0) | full depth | 5.81e-11 | 2.88e+06 | 0.02 | - | - | - | - | 3.7 KiB |
| kuhn13 d1 (E/kuhn13-0) | always | 2.003 | 6.58e+08 | 2.7 | 0.0 | 0 / 0 / 0 | - | 3.34 | 1.5 KiB |
| kuhn13 d1 (E/kuhn13-0) | stored | 1.162 | 2.05e+07 | 0.1 | 0.0 | 0 / 0 / 0 | 0.51 | 1.31 | 1.5 KiB |
| kuhn13 d1 (E/kuhn13-0) | cold | 2.09 | 8.79e+07 | 0.3 | 0.0 | 0 / 0 / 0 | - | 3.41 | 1.4 KiB |
| kuhn13 d1 (E/kuhn13-0) | check | 0.4286 | 8.46e+06 | 1.4 | 1.4 | 2048 / 2 / 4096 | 0.03 | 0.841 | 1.4 KiB + net 481.3 KiB |
| kuhn13 d1 (E/kuhn13-0) | init | 0.531 | 8.41e+06 | 1.9 | 1.8 | 2048 / 2 / 4096 | 0.03 | 1.05 | 1.4 KiB + net 481.3 KiB |
| kuhn13 d1 (E/kuhn13-0) | values | 2.18 | 9.3e+07 | 1.7 | 1.3 | 2048 / 2 / 4096 | 1.00 | 3.39 | 1.4 KiB + net 481.3 KiB |
| kuhn13 d1 (E/kuhn13-0) | cold-cache | 2.09 | 4.45e+07 | 0.3 | 0.0 | 0 / 0 / 0 | - | 3.41 | 1.4 KiB |
| ld6 d2 (E-uniform/ld6-0) | full depth | 3.085 | 2.26e+07 | 0.14 | - | - | - | - | 632.8 KiB |
| ld6 d2 (E-uniform/ld6-0) | always | 4.478 | 8.06e+08 | 6.1 | 0.0 | 0 / 0 / 0 | - | - | 153.7 KiB |
| ld6 d2 (E-uniform/ld6-0) | stored | 4.743 | 9.35e+07 | 0.9 | 0.0 | 0 / 0 / 0 | 0.02 | - | 153.7 KiB |
| ld6 d2 (E-uniform/ld6-0) | cold | 4.743 | 1.57e+09 | 12.6 | 0.0 | 0 / 0 / 0 | - | - | 2.9 KiB |
| ld6 d2 (E-uniform/ld6-0) | check | 4.535 | 1.43e+09 | 12.3 | 1.4 | 64 / 5 / 640 | 0.23 | - | 2.9 KiB + net 2.6 MiB |
| ld6 d2 (E-uniform/ld6-0) | init | 4.506 | 1.59e+09 | 13.4 | 1.5 | 64 / 5 / 640 | 0.23 | - | 2.9 KiB + net 2.6 MiB |
| ld6 d2 (E-uniform/ld6-0) | values | 4.813 | 1.75e+09 | 15.6 | 1.5 | 64 / 5 / 640 | 0.70 | - | 2.9 KiB + net 2.6 MiB |
| ld6 d2 (E-uniform/ld6-0) | cold-cache | 4.743 | 8.38e+08 | 7.4 | 0.0 | 0 / 0 / 0 | - | - | 2.9 KiB |
| ld6 d4 (E-uniform/ld6-0) | full depth | 3.085 | 2.26e+07 | 0.14 | - | - | - | - | 632.8 KiB |
| ld6 d4 (E-uniform/ld6-0) | always | 5.155 | 1.47e+09 | 9.6 | 0.0 | 0 / 0 / 0 | - | - | 171.5 KiB |
| ld6 d4 (E-uniform/ld6-0) | stored | 4.683 | 1.01e+08 | 0.7 | 0.0 | 0 / 0 / 0 | 0.25 | - | 171.5 KiB |
| ld6 d4 (E-uniform/ld6-0) | cold | 4.683 | 1.1e+09 | 10.3 | 0.0 | 0 / 0 / 0 | - | - | 29.2 KiB |
| ld6 d4 (E-uniform/ld6-0) | check | 5.132 | 1.1e+09 | 8.8 | 1.1 | 64 / 10 / 512 | 0.43 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-uniform/ld6-0) | init | 5.146 | 1.1e+09 | 8.8 | 1.2 | 64 / 10 / 512 | 0.43 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-uniform/ld6-0) | values | 4.838 | 1.19e+09 | 10.8 | 1.3 | 64 / 10 / 512 | 1.00 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-uniform/ld6-0) | cold-cache | 4.683 | 1.09e+09 | 7.7 | 0.0 | 0 / 0 / 0 | - | - | 29.2 KiB |
| ld6 d4 (E-quantal/ld6-0) | full depth | 3.085 | 2.26e+07 | 0.14 | - | - | - | - | 632.8 KiB |
| ld6 d4 (E-quantal/ld6-0) | always | 5.155 | 1.47e+09 | 9.5 | 0.0 | 0 / 0 / 0 | - | - | 171.5 KiB |
| ld6 d4 (E-quantal/ld6-0) | stored | 4.683 | 1.01e+08 | 0.7 | 0.0 | 0 / 0 / 0 | 0.25 | - | 171.5 KiB |
| ld6 d4 (E-quantal/ld6-0) | cold | 4.683 | 1.1e+09 | 8.2 | 0.0 | 0 / 0 / 0 | - | - | 29.2 KiB |
| ld6 d4 (E-quantal/ld6-0) | check | 5.129 | 1.1e+09 | 9.0 | 1.1 | 64 / 10 / 512 | 0.43 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-quantal/ld6-0) | init | 5.128 | 1.1e+09 | 10.9 | 1.3 | 64 / 10 / 512 | 0.43 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-quantal/ld6-0) | values | 4.899 | 1.19e+09 | 10.1 | 1.2 | 64 / 10 / 512 | 1.00 | - | 29.2 KiB + net 2.6 MiB |
| ld6 d4 (E-quantal/ld6-0) | cold-cache | 4.683 | 1.09e+09 | 7.8 | 0.0 | 0 / 0 / 0 | - | - | 29.2 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | full depth | 0.4373 | 3.96e+06 | 0.03 | - | - | - | - | 29.2 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | always | 5.68 | 1.98e+09 | 13.5 | 0.0 | 0 / 0 / 0 | - | 0.0615 | 7.5 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | stored | 4.906 | 4.14e+08 | 2.3 | 0.0 | 0 / 0 / 0 | 0.70 | 0.0651 | 7.5 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold | 5.754 | 5.45e+08 | 3.4 | 0.0 | 0 / 0 / 0 | - | 0.0666 | 1.4 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | check | 4.626 | 4.51e+08 | 12.2 | 9.3 | 2048 / 8 / 12288 | 0.80 | 0.11 | 1.4 KiB + net 821.7 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | init | 5.022 | 6.59e+08 | 12.0 | 8.1 | 2048 / 8 / 12288 | 0.86 | 0.124 | 1.4 KiB + net 821.7 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | values | 4.707 | 6.82e+08 | 13.8 | 9.6 | 2048 / 8 / 12288 | 1.00 | 0.147 | 1.4 KiB + net 821.7 KiB |
| leduc d2 (E-quantal-log-1024/leduc-0) | cold-cache | 5.754 | 5.44e+08 | 3.7 | 0.0 | 0 / 0 / 0 | - | 0.0666 | 1.4 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | full depth | 0.4373 | 3.96e+06 | 0.03 | - | - | - | - | 29.2 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | always | 23.71 | 1.54e+09 | 10.8 | 0.0 | 0 / 0 / 0 | - | 1.38 | 13.8 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | stored | 20.26 | 2.15e+08 | 1.3 | 0.0 | 0 / 0 / 0 | 0.52 | 1.3 | 13.8 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold | 21.9 | 2.95e+08 | 1.9 | 0.0 | 0 / 0 / 0 | - | 1.7 | 10.8 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | check | 21.83 | 2.78e+08 | 8.0 | 6.2 | 2048 / 27 / 8192 | 0.80 | 1.43 | 10.8 KiB + net 821.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | init | 21.43 | 2.95e+08 | 7.5 | 5.7 | 2048 / 27 / 8192 | 0.80 | 1.05 | 10.8 KiB + net 821.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | values | 25.58 | 3.2e+08 | 7.9 | 5.8 | 2048 / 27 / 8192 | 1.00 | 1.25 | 10.8 KiB + net 821.7 KiB |
| leduc d4 (E-quantal-log-1024/leduc-0) | cold-cache | 21.9 | 2.92e+08 | 2.1 | 0.0 | 0 / 0 / 0 | - | 1.7 | 10.8 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | full depth | 0.4373 | 3.96e+06 | 0.03 | - | - | - | - | 29.2 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | always | 15.95 | 9.61e+08 | 6.3 | 0.0 | 0 / 0 / 0 | - | 1.11 | 20.1 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | stored | 14.93 | 8.83e+07 | 0.5 | 0.0 | 0 / 0 / 0 | 0.35 | 1.05 | 20.1 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold | 16.51 | 1.36e+08 | 0.9 | 0.0 | 0 / 0 / 0 | - | 1.01 | 18.9 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | check | 14.75 | 1.06e+08 | 5.5 | 4.6 | 2048 / 24 / 6144 | 0.57 | 0.959 | 18.9 KiB + net 821.7 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | init | 14.69 | 1.16e+08 | 5.3 | 4.4 | 2048 / 24 / 6144 | 0.58 | 0.686 | 18.9 KiB + net 821.7 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | values | 16.9 | 1.38e+08 | 6.8 | 5.6 | 2048 / 24 / 6144 | 1.00 | 1.24 | 18.9 KiB + net 821.7 KiB |
| leduc d5 (E-quantal-log-1024/leduc-0) | cold-cache | 16.51 | 1.27e+08 | 0.8 | 0.0 | 0 / 0 / 0 | - | 1.01 | 18.9 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | full depth | 0.4373 | 3.96e+06 | 0.03 | - | - | - | - | 29.2 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | always | 6.31 | 1.89e+09 | 12.0 | 0.0 | 0 / 0 / 0 | - | 0.293 | 8.2 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | stored | 6.014 | 3.88e+08 | 2.2 | 0.0 | 0 / 0 / 0 | 0.73 | 0.268 | 8.2 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | cold | 5.838 | 4.79e+08 | 2.7 | 0.0 | 0 / 0 / 0 | - | 0.186 | 2.8 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | check | 5.856 | 4.65e+08 | 10.2 | 7.3 | 2048 / 15 / 8192 | 0.92 | 0.28 | 2.8 KiB + net 821.7 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | init | 6.719 | 5.13e+08 | 11.8 | 8.3 | 2048 / 15 / 8192 | 0.91 | 0.424 | 2.8 KiB + net 821.7 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | values | 6.818 | 5.45e+08 | 9.6 | 6.4 | 2048 / 15 / 8192 | 1.00 | 0.374 | 2.8 KiB + net 821.7 KiB |
| leduc round (E-quantal-log-1024/leduc-0) | cold-cache | 5.838 | 4.78e+08 | 3.7 | 0.0 | 0 / 0 / 0 | - | 0.186 | 2.8 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | full depth | 0.4373 | 3.96e+06 | 0.03 | - | - | - | - | 29.2 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | always | 6.31 | 1.89e+09 | 13.3 | 0.0 | 0 / 0 / 0 | - | 0.293 | 8.2 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | stored | 6.014 | 3.88e+08 | 2.5 | 0.0 | 0 / 0 / 0 | 0.73 | 0.268 | 8.2 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | cold | 5.838 | 4.79e+08 | 3.4 | 0.0 | 0 / 0 / 0 | - | 0.186 | 2.8 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | check | 6.254 | 4.6e+08 | 8.5 | 5.9 | 2048 / 15 / 8192 | 0.90 | 0.239 | 2.8 KiB + net 821.7 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | init | 7.324 | 5.15e+08 | 9.1 | 6.1 | 2048 / 15 / 8192 | 0.90 | 0.329 | 2.8 KiB + net 821.7 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | values | 6.87 | 5.49e+08 | 11.2 | 7.4 | 2048 / 15 / 8192 | 1.00 | 0.302 | 2.8 KiB + net 821.7 KiB |
| leduc round (A-equal-t1e-4/leduc-0) | cold-cache | 5.838 | 4.78e+08 | 3.0 | 0.0 | 0 / 0 / 0 | - | 0.186 | 2.8 KiB |

| Run | N / P / B / max_b rows | States / types | Full depth strategic | Stored: 4Pw + Bw | Neural: 4Pw + 8(T + 2S) | Network (float64) | As implemented (all solvers) | Transient: one solver 5 max_b w | Reconstruction buffer: batch / one state | Inference workspace (widest forward) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kuhn d1 (R-E/kuhn-0) | 12 / 3 / 9 / 6 | 2 / 12 | 864 B | 360 B | 344 B | 350.7 KiB | 936 B | 480 B | 240 B / 96 B | 11.9 KiB (2 states) |
| kuhn13 d1 (E/kuhn13-0) | 52 / 13 / 39 / 26 | 2 / 52 | 3.7 KiB | 1.5 KiB | 1.4 KiB | 481.3 KiB | 4.0 KiB | 2.0 KiB | 1.0 KiB / 416 B | 16.9 KiB (2 states) |
| ld6 d2 (E-uniform/ld6-0) | 3240 / 12 / 3228 / 2292 | 5 / 60 | 632.8 KiB | 153.7 KiB | 2.9 KiB | 2.6 MiB | 758.9 KiB | 537.2 KiB | 151.8 KiB / 107.4 KiB | 1.2 MiB (20 states) |
| ld6 d4 (E-uniform/ld6-0) | 3240 / 132 / 3108 / 1608 | 10 / 420 | 632.8 KiB | 171.5 KiB | 29.2 KiB | 2.6 MiB | 754.2 KiB | 376.9 KiB | 149.0 KiB / 75.4 KiB | 1.2 MiB (20 states) |
| ld6 d4 (E-quantal/ld6-0) | 3240 / 132 / 3108 / 1608 | 10 / 420 | 632.8 KiB | 171.5 KiB | 29.2 KiB | 2.6 MiB | 754.2 KiB | 376.9 KiB | 149.0 KiB / 75.4 KiB | 1.2 MiB (20 states) |
| leduc d2 (E-quantal-log-1024/leduc-0) | 288 / 9 / 279 / 114 | 8 / 48 | 29.2 KiB | 7.5 KiB | 1.4 KiB | 821.7 KiB | 33.6 KiB | 13.4 KiB | 6.9 KiB / 2.7 KiB | 163.1 KiB (27 states) |
| leduc d4 (E-quantal-log-1024/leduc-0) | 288 / 90 / 198 / 18 | 27 / 162 | 29.2 KiB | 13.8 KiB | 10.8 KiB | 821.7 KiB | 32.3 KiB | 2.1 KiB | 5.9 KiB / 432 B | 163.1 KiB (27 states) |
| leduc d5 (E-quantal-log-1024/leduc-0) | 288 / 171 / 117 / 9 | 24 / 144 | 29.2 KiB | 20.1 KiB | 18.9 KiB | 821.7 KiB | 31.1 KiB | 1.1 KiB | 3.9 KiB / 216 B | 144.9 KiB (24 states) |
| leduc round (E-quantal-log-1024/leduc-0) | 288 / 18 / 270 / 18 | 15 / 90 | 29.2 KiB | 8.2 KiB | 2.8 KiB | 821.7 KiB | 33.5 KiB | 2.1 KiB | 7.0 KiB / 432 B | 181.2 KiB (30 states) |
| leduc round (A-equal-t1e-4/leduc-0) | 288 / 18 / 270 / 18 | 15 / 90 | 29.2 KiB | 8.2 KiB | 2.8 KiB | 821.7 KiB | 33.5 KiB | 2.1 KiB | 7.0 KiB / 432 B | 181.2 KiB (30 states) |

