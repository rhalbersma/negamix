<!-- SPDX-License-Identifier: BSL-1.0 -->
# G-L0/3a: exact-leaf ReBeL subgame kernel on LD4 — **partially passed**

Branch `claude/l-series-gate`, based on #128's pinned head `0ddb0c7`. Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

The pinned LD4 modules (`ld6`, `ld6_public`, `ld6_benchmark`, `generic_neural_tree`, `cfr_optimizer`) are imported
read-only; `git diff 0ddb0c7 --name-only` lists only new `lseries_*` files, the test file and this directory.

## Classification

| fixture | roadmap spec | status |
|---|---|---|
| F1 (I2) Bayes parity | all 256 LD4 states **and KP3**, 3 policies, ≤1e-15 | **LD4 passed**; KP3 **outstanding** |
| F2 (I1) stream isolation | isolation + χ² over 2²⁰ LD4 rollouts | isolation passed; χ² run on the iteration sampler (2¹⁶ draws), **not** on 2²⁰ LD4 rollouts — outstanding as specified |
| F3 (I4) full-depth = `cfr_optimizer` | bitwise, 64 rounds | **not bitwise**: ≤1e-13 for 4 rounds, ≤1e-10 at 64 (roundoff growth; measured 5.4e-11 dcfr, 2.1e-12 pdcfr+). Semantic parity [tested], bitwise **failed as specified** |
| F4 root value | +0.0625 within the residual gap | passed (LP 0.0625 to 1e-9; average bracketed by its BRs) |
| F5 [P] depth-2 CFR-D convergence pilot | root + 32 sampled PBSs | **outstanding** (not run) |
| F6 (I5) played iterate, two sampler modes, odd t | — | passed |
| F7 (I6, I7) | — | passed (I7 asserted for `played_only` with uniform weights; upstream samplers not asserted) |
| F8a/F8b (I8a, I8b) | — | passed, incl. player-1 roots (I8b vs brute force; native `typed_best_response` not built, so the comparison is to `generic_neural_tree.best_responses` and brute force) |
| F8 (I9) assembler = explicit enumeration on **KP3** | — | **outstanding**; only the LD4 mixture realization identity passed |
| F9 [reported] | 1,024 repeats, linear-even t, **T = 1024** | **reduced-scale only**: T = 64, 32 repeats, horizon 2 — this is **not** the original gate |
| F10 | LCFR full tree T = 1024 within 1e-8 of 5.153e-4 | **failed as specified** (strict xfail, not relaxed). Matches ≤1e-12 through 4 half-steps, ≤1e-7 through 64; at 1024 ours = 5.767e-4. 1e-12 range perturbations span 3.8e-4 … 8.9e-4 (`f10_sensitivity.json`). Diagnosis is G-L0/3b item 3 |

Zero-own-reach fixtures (owner comment on #130, #135): passed — M = 0 is masked with zero counterfactual mass; own reach 0
with M > 0 is not masked and equals brute-force best response over all pure continuations against the rival LP
equilibrium. Dependence on the selected rival equilibrium is **[hypothesis]**, investigated in G-L0/3b item 5.

Tests: `pytest training/test_lseries_gate.py` → 23 passed, 1 xfailed (F10, strict), ~25 s.

## F9 reduced-scale run (report only)

Exact (BR0+BR1)/2 of the reach-weighted mixture of K sampled to-leaf ReBeL profiles, exact LP leaves, `lcfr-upstream`,
T = 64 half-steps, horizon 2 plies, 128 subgames per repeat, entropy 20261204 (`f9_summary.json`, per-repeat
`f9_*.jsonl`, deterministic replay checked by profile digest).

| sampler | mean single-profile | mixture K=8 | K=16 | K=32 | post-final draws |
|---|---|---|---|---|---|
| `linear_even` (upstream eval) | 0.314 | 0.131 | 0.093 | **0.0765** | 0 / 4096 |
| `played_only` (control) | 0.366 | 0.153 | 0.097 | **0.0906** | 0 / 4096 |
| `upstream_inclusive` (upstream self-play) | 0.376 | 0.146 | 0.095 | **0.0953** | 59 / 4096 (≈ 1/65) |

Upstream's ε = 1e-6 in the mixture denominator changes values by ≤1.3e-8. One seed, 32 repeats: the differences between
samplers are not significant claims. Not comparable to the 1024/1024 upstream numbers (0.0112 mean of the reproduced CFR-D
checkpoints; paper 0.017), which use a trained value net, not exact leaves.

Reproduce: `python training/lseries_gate_f9.py OUT.jsonl --sampler linear_even --T 64 --horizon 2 --repeats 32`
(single-thread BLAS, nice 19; ~25 min per sampler).
