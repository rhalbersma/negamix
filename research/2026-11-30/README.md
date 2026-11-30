# Tabular strategic optimizer research — 2026-11-30

Experimental Python/Numba archive, Boost Software License 1.0. Not a production solver or an independently reproduced benchmark. Retains successful and unsuccessful experiments.

## Entry points
- cfr_energy.py, cfr_energy_long.py, cfr_shifted_average.py: alternating/simultaneous RM+, energy balance and realization averaging.
- ireg_alternating.py: direct active-prefix norm-preserving projection; simultaneous, per-player and Gauss–Seidel predictors. ireg_cached*.py, ireg_anderson.py, ireg_cheby.py: cached, multisecant and polynomial controls.
- kuhn_selection.py, order_comparison.py, cfr_directional.py: matrix games, full/restricted Kuhn, finite-difference and directional response, optimism.
- leduc_optimism*.py, leduc_adaptive_optimism.py, leduc_support_optimism.py: fixed, scheduled, adaptive and support-restricted optimism.
- implicit_linear.py: frozen linear spectral control, not full-game training.
- leduc_response_pilot.py, leduc_poly_compare.py, leduc_alternating_correction.py, leduc_forward_curvature.py: directional and polynomial integrators, including negative results.
- leduc_depth_gs.py, leduc_depth_trust.py: reverse-topological same-player updates and their combination with optimism.

## Reproduction
Original scripts write to /mnt/data. Use a disposable working directory, copying the Python sources and replacing the literal /mnt/data/ output prefix with that directory before execution. Run scripts from that directory. Do not overwrite archived results. Python 3.13.5, numpy 2.3.5, scipy 1.17.0, numba 0.65.1, pandas 2.2.3 were present in the recovery environment. These are recovery-environment versions, not a verified historical lockfile.

The evaluator cfr_energy.py implements standard fixed-limit Leduc: six cards, ante 1, bets 2/4, two aggressive actions per betting round, player 0 starts each round. Gap = half NashConv / 2 chips per BB, times 1e6. Do not equate this with the earlier capped 8 BB neural model without checking rules.

CSV files in results/ are recovered text exports, not byte-identical originals: spreadsheet extraction can change numeric formatting. Three long logs (leduc_support_optimism, leduc_depth_gs, leduc_depth_trust) exceed the available full-text extraction limit and must be imported from the separate original-files archive. The archive also preserves intermediate NPZs and logs. No new full benchmark or clean-checkout CI run is claimed.

## Conclusions to reproduce
Alternating CFR+ remains the cold-start reference. Adaptive optimistic readout, with cap 0.5 and lambda = cap/(1+||g||/||r||)^2, gave roughly 1.5–2x time-to-target improvement in preliminary experiments. Fixed optimism and directional correction improve late current-policy accuracy but often lose early. Support restrictions and same-player depth-GS did not reliably improve the adaptive method. Backward sweeps can revive strictly inferior actions at equilibrium. Higher polynomial order did not justify its cost. Avoid further coefficient sweeps until the neural restart is established.

Use identical game, seeds, initial regrets, average convention and cost accounting. Count each joint critic evaluation and report actual wall time. Compare current and realization-average policies independently, with 100 consecutive checkpoints below 1 micro-BB/hand, no oracle switching. Historical scripts differ in cadence, initialization and evaluation accounting; audit before comparing.

No explicit equilibrium geometry, global matrices or spectral oracle in the intended production solver. See PRs #13–15 for preceding research. 