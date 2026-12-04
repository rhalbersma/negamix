<!-- SPDX-License-Identifier: BSL-1.0 -->
# Equilibrium self-play payoff variance (ten games)

Script: `training/equilibrium_payoff_variance.py`; test: `training/test_equilibrium_payoff_variance.py`.
Profiles: LP-selected equilibria (seat-0 security LP primal + seat-1 plan from the same LP's reply variables; Mia: per-entry local LPs, see `docs/mia-cash-game.md`). Exact propagation of terminal probabilities; no sampling, no CFR or analytical profile.
ε = 1.645 σ / √61,320,000 is an additional statistical reference, not a replacement for the 1 m gate. Equilibrium self-play variance need not equal best-response variance.

| game | payoff units | LP value | E[u] | ΣP | σ (units) | ε native | ε milli-native | ε mBB |
|---|---|---|---|---|---|---|---|---|
| MP | native | -0 | 0 | 1.000000000000000 | 1.000000 | 2.101e-04 | 0.2101 | nan |
| RPS | native | -0 | -1.38777878078e-17 | 1.000000000000000 | 0.816497 | 1.715e-04 | 0.1715 | nan |
| RPS* | native | 0.5 | 0.5 | 1.000000000000000 | 0.267261 | 5.614e-05 | 0.0561 | nan |
| KP3 | native | -0.0555555555556 | -0.0555555555556 | 1.000000000000000 | 1.177201 | 2.473e-04 | 0.2473 | nan |
| KP13 | native | -0.0641025641026 | -0.0641025641026 | 1.000000000000000 | 1.505032 | 3.162e-04 | 0.3162 | nan |
| LP3 | BB | -0.042803212039 | -0.042803212039 | 1.000000000000000 | 1.748138 | 7.345e-04 | 0.7345 | 0.3672 |
| LP13 | BB | -0.0463369505942 | -0.0463369505942 | 1.000000000000000 | 1.366866 | 5.743e-04 | 0.5743 | 0.2871 |
| LD4 | native | 0.0625 | 0.0625 | 1.000000000000000 | 0.998045 | 2.097e-04 | 0.2097 | nan |
| LD6 | native | 0.366666666667 | 0.366666666667 | 1.000000000000000 | 0.930352 | 1.954e-04 | 0.1954 | nan |
| Mia | cash (1 BB = 0.5 cash) | 0.222450372567 | 0.222450372567 | 1.000000000000000 | 0.564486 | 1.186e-04 | 0.1186 | 0.2372 |

Native = chips for KP/LP (LP payoffs are stored in BB = 2 chips), ±1 for MP/RPS/RPS*/LD, cash units for Mia (1 BB = 0.5 cash). mBB applies to Leduc and Mia only.
LD4 tree: ReBeL one-die four-face fixed-deal rules from the LD4 calibration line (`c162ce8:training/ld6.py`, loaded read-only).
