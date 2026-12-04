<!-- SPDX-License-Identifier: BSL-1.0 -->
# Ten-game A–E certification matrix (overlay, #145)

All 50 cells are certified, under the strict paired-seed protocol (seeds 0 and 42).
- **Gate.** Every fit in a 32-fit window must be below 1 (mBB/hand or milli-native) in every gated context.
- **Unchanged:** the gate, the architecture (256/64), the optimizer and the target conventions.
- **No L-series continuation-value targets.**

This file is an overlay. It does not edit the matrix or dashboard on the research branches.

| Game | A | B | C | D | E | Source |
|---|---|---|---|---|---|---|
| MP, RPS, RPS*, KP3, KP13, LP3 | ✓ | ✓ | ✓ | ✓ | ✓ | #105 / #125 |
| LP13 | ✓ | ✓ † | ✓ † | ✓ | ✓ | #122 |
| LD6 | ✓ | ✓ | ✓ | ✓ | ✓ | #105 |
| **LD4** | ✓ (#128) | ✓ (#128) | **✓ C-lp1** | **✓ D-lp4** | **✓ E-lp4** | this PR |
| **Mia** | **✓ A-occ-lr025** | **✓ B-v1b** | **✓ C-lp1** | **✓ D-lp1** | **✓ E-lp1** | this PR |

† LP13 B and C are certified in the teacher-conditioned and own-Bayesian contexts only (#105 decision). Its learned-belief play is certified from D.

## Window maxima for new cells

Contexts are teacher-conditioned / own-Bayesian / learned-belief. LD4 values are in milli-native, Mia values in mBB/hand.

| Cell | Seed 0 | Seed 42 |
|---|---|---|
| LD4 C-lp1 | 0.676 / 0.686 / 0.679 | 0.634 / 0.635 / 0.630 |
| LD4 D-lp4 | 0.268 / 0.268 / 0.266 | 0.288 / 0.290 / 0.285 |
| LD4 E-lp4 | 0.142 / 0.141 / 0.140 | 0.148 / 0.149 / 0.148 |
| Mia A | 0.702 / 0.699 | 0.553 / 0.562 |
| Mia B (v1b, teacher burn-in) | 0.998 / 0.976 (fits 5–36) | 0.925 / 0.860 (fits 14–45) |
| Mia C-lp1 | 0.910 / 0.905 / 0.974 (110–141) | 0.760 / 0.734 / 0.965 (164–195) |
| Mia D-lp1 | 0.995 / 0.987 / 0.425 (258–289) | 0.985 / 0.971 / 0.526 (47–78) |
| Mia E-lp1 | 0.963 / 0.954 / 0.437 (1–32) | 0.992 / 0.977 / 0.498 (1–32) |

**Narrow margins.** Mia D seed 0 (0.995) and both Mia E windows (0.98–0.99) pass with very little room. These are the first candidates for additional-seed confirmation.

## The generic change ("lp")

The change is one extra policy-loss term, evaluated under the network's own learned belief ranges.

**Why it is needed.** Without it, no objective asks the policy to play well under learned beliefs.
- On Mia, beliefs are uncalibrated: TV 0.30 occupancy-weighted, with similar error on common and rare states.
- The policy degrades linearly as learned beliefs are mixed in, from 0.66 to 54.6 mBB.
- Training beliefs alone reaches only 29–32 mBB.

**Precedent.** LP13 shows the same pattern: it certified learned play only from D, the first phase whose loss runs under learned beliefs.

**Regression control.** LD6 C passes with and without the term (`claude/calibration-ld4` b3300b9).

**Evidence:**
- `docs/calibration-completion/ld4.md`
- `docs/calibration-completion/mia.md`
- `results/calibration/ld4/completion/`
- `results/calibration/completion/mia/`

Every failed arm is archived.

Recommended generic rule (posted on #149): include the lp term from the first phase that gates the learned context.
