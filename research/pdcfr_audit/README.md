<!-- SPDX-License-Identifier: BSL-1.0 -->
# PDCFR+ proof audit: reproducible scripts

These scripts back `docs/pdcfr-proof-audit.md`. They are research code only: no production
optimizer is changed. Float64 unless stated. The audit section each one supports is given in
brackets.

Run from this directory, with numpy, scipy and (for `collapse_efg.py`) numba installed.

| Script | Purpose |
|---|---|
| `check_sec123.py` | §1–3 inequalities at every step, on random matrix games (uses `pdcfr_sim.py`) |
| `check_sec27.py` | §2 alternating identity and §7 global clipping ledger |
| `kuhn.py` | PD identity, J = Σ r_new j, §4 factorization and §7 reduced-cost NashConv on Kuhn poker |
| `classify.py`, `spectral.py`, `run_bound.py` | §5 classification: exhaustive grid, Fourier identity, sign-run bound |
| `witness6.py` | §5 six-phase witness at 60 digits; minimal replication N = 26,277,324 |
| `embed.py` | §6 realization formula for M, lag and permutation identities |
| `collapse.py` | B1 inequality with adversarial centered feedback and arbitrary reach weights |
| `collapse_games.py` | B1 collapse cost in matrix self-play |
| `clones.py`, `clones2.py` | B2 cloned-action stress test (finite budget; not evidence either way) |
| `collapse_efg.py` | B3 instrumentation on Negamix trees, with optional B5 safeguard |
| `safeguard_lemma.py` | B5 fallback lemma and Lemma 1 under arbitrary switching |
| `orbit_lp*.py`, `orbit_nontrivial.py` | B4 first LP (shown to be vacuous; kept as a negative result) |
| `orbit_match*.py`, `colgen*.py` | B4 column-generation orbit search, ε/κ sweeps, L1/L2 profiles |

`collapse_efg.py` needs the repository's tree code. Run it from `training/`:

    cd ../../training
    PYTHONPATH=$PWD python3 ../research/pdcfr_audit/collapse_efg.py leduc 1000                  # with parity check
    PYTHONPATH=$PWD python3 ../research/pdcfr_audit/collapse_efg.py kuhn13 2000 8 0.25         # safeguard c=8, kappa=1/4

`torch` is stubbed: only the tree builders are used.
