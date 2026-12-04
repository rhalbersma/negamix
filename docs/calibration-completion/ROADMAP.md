<!-- SPDX-License-Identifier: BSL-1.0 -->
# LD4 and Mia A–E completion campaign, then capacity minimization

**Branch:** `claude/calibration-ld4-mia`, stacked on #128 at `0ddb0c7`. Owner-authorized on 2026-12-04, with a handoff claim on #105.

**Unchanged:**
- the existing research branches;
- the L-series stack (#138, #140, #141, #143).

## Milestone 1: full 50/50 reference certification (COMPLETE; see MATRIX.md)

**Status at handoff** (`results/calibration/ld4/dashboard.md` @ `0ddb0c7`):

| game | A | B | C | D | E |
|---|---|---|---|---|---|
| MP, RPS, RPS*, KP3, KP13, LP3, LP13, LD6 | Certified | Certified | Certified | Certified | Certified |
| LD4 | Certified (A: seed 0 repaired, seed 42 original) | Certified | **Failed gate** | Blocked | Blocked |
| Mia | **Failed gate** | Blocked | Blocked | Blocked | Blocked |

That is 42/50 cells. (The 40/45 count on #105 predates the LD4 column.)

**LD4 C at handoff.** The tiny-admission C fails at fit 1–3, against the 1 milli-native threshold:
- seed 0: learned-belief 1.99;
- seed 42: own-Bayesian 1.015.

The archived controls are C-blend 0.0, 0.25 and 1.0, and `diagnose-C.jsonl`. They point to the 52 "other-reach" rows, not to low-reach rows.

**Method:**
- resume from archived checkpoints with the existing controller;
- keep the architecture, optimizer and targets, and the strict paired-seed 32-fit windows, in all three contexts where the phase requires them;
- diagnose the first outstanding phase before raising the budget, changing one factor at a time;
- use certified games as regression controls;
- **no L-series continuation-value targets.**

## Milestone 2: capacity minimization (not started; separate draft PR)

**Starts only after 50/50 reference certification.**

**Steps:**
1. Read and consolidate the #104 capacity-ladder experiments.
2. Freeze the certified reference checkpoints for all ten games.
3. Rerun the complete A–E protocol on a geometric NNUE ladder, then refine around each game's certification boundary.
   - Feature representation, target conventions, optimizer and certification criteria stay fixed at first.
   - Final capacity certificates use **fresh training from initialization**. Compressed or distilled checkpoints are diagnostic controls only.
4. Classify each failure as one of: representational limitation, optimization failure, or training-budget exhaustion.

**Record per architecture:**
- parameter count;
- memory footprint;
- MACs;
- incremental accumulator-update cost;
- inference latency;
- training work;
- strategic error (window maxima per context).

**Certification:**
- paired-seed protocol as for the reference;
- boundary architectures are confirmed with additional seeds before any strong claim;
- the report gives the smallest *empirically certified* architecture, not an absolute minimum.

**Preservation:** every failed run and every certified reference artifact is kept.

**Deliverable:** a per-game Pareto frontier of capacity, training cost, inference cost and strategic accuracy, for later matched-cost search experiments.

## Afterwards

Return to the L-series L1 once the G5-EQ selection contract is agreed and this campaign reaches a suitable stopping point.
