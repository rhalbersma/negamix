# Equilibrium geometry and selection — 2026-11-30

Experimental diagnostic archive, BSL-1.0. Separate from production strategic updates. cfr_energy.py and kuhn_selection.py are duplicated here so this branch is independently usable.

Kuhn: on the restricted interior equilibrium face, the payoff is -1/18 + x^T M y in centered behavioral coordinates, with M = [[-3,0],[1,-1],[0,3]]/6. Singular values 1/2 and sqrt(11)/6; tangent (1,3,1) for player 0. Signed regret differences conserve the corresponding neutral coordinate on the restricted face before clipping/discounting; entropy-logit methods have an analogous conditional invariant. Full-game selection depends on off-face dynamics, reach conventions, clipping and scale evolution. The entropy-model controls are not full extensive-form MMD or R-NaD.

Leduc: preliminary LP/rank estimates of primal equilibrium dimensions 14 and 43, total 57; 20 on-path and 37 off-path. Preflop policies appeared unique. Fifteen postflop public-subgame tangent blocks sum to the global dimension. Random optimal-policy recombination supports, but does not prove, full polytope factorization. Rational certification outstanding. Dual degeneracy and zero-own-reach behavior are separate.

Run leduc_nash_polytope.py before leduc_nash_blocks.py; the former generates seat NPZ files and coordinate ranges consumed by the latter. face_solver.py, face_safe.py, face_krylov.py, face_newton_direct.py, face_capture.py, face_fb.py, face_certificate.py, face_quotient.py preserve the LP, restricted-face and complementarity diagnostics. Some scripts execute at import; use standalone subprocesses. Scripts write /mnt/data; use a scratch copy with that output prefix redirected. Dependencies: numpy, scipy, numba, pandas. CSVs are recovered text exports; original NPZs and exact CSV bytes are preserved in a separate downloadable archive, not in this PR. No new independent numerical reproduction claimed.

All geometry is diagnostic only. The solver must discover strategic structure implicitly; do not supply supports, eigenvalues, polytopes or LP targets to the neural-only self-play path.
