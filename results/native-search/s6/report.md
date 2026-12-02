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

