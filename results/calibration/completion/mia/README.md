<!-- SPDX-License-Identifier: BSL-1.0 -->
# Mia A–E completion (recipe `mia-completion-v1`)

**Unit:** mBB/hand. **Evaluator:** the independent whole-game best response, with every sub-gate row confirmed by the rational evaluator (`audit_mia_calibration.evaluate` asserts agreement to 1e-9).

**Gate:** all 32 consecutive evaluated fits are < 1 in every gated context. The threshold is not relaxed. Phase A gates the teacher-conditioned and own-Bayesian contexts, as in the original Phase A (PV with explicit beliefs).

## Phase A: certified on both seeds

**Inventory and reconciliation.**
- The archived lineage is #105 `42fe014`: PV 2,560 → dual policy 3,584 → value-detached 8,192 → large batch (role batch 384) 10,240 → entry-occupancy control 11,264. See `results/calibration/dice/mia/A/report.md`.
- The occupancy 11,264 checkpoints reproduce their archived scores exactly:
  - seed 0: 1.320 / 1.306;
  - seed 42: 1.430 / 1.414.
- Frozen teacher: `results/mia-autonomous/bottom-up-bh.npz` (sha256 `8398687…`), 0.00077 mBB/hand.

**Step 1: budget only** (`A-occ-cont`, occupancy recipe unchanged, 11,264 → 16,384).
- Median of the last 32 fits: 1.08 (seed 0) and 1.02 (seed 42).
- Window maxima: 2.68 and 4.85.
- Individual fits reach 0.76 and 0.60, but consecutive fits jump by up to 3 mBB.

**Diagnosis.** The error is not representational: the W64 network repeatedly attains < 1. Nor is it a bias in the target distribution (the median is near the gate and the minimum well below it). It is **optimization noise at the inherited learning rate**. That LR is 1.1e-4 at step 11,264 (.002/(1 + 3·step/2048)). This agrees with the archived gradient-variance ratio (0.08–0.18 at role batch 384).

**Step 2: one factor changed.** `A-occ-lr025` scales the LR schedule by 0.25. Everything else is identical: weights, batch, Adam state, RNG.

| seed | window (steps) | teacher max / median / endpoint | own max / median / endpoint | Adam steps (cumulative) | examples, this step | wall (s) |
|---|---|---|---|---|---|---|
| 0 | 16,512–20,480 | 0.702 / 0.669 / 0.617 | 0.699 / 0.653 / 0.623 | 20,480 | 7,077,888 | 1,320 |
| 42 | 16,512–20,480 | 0.553 / 0.518 / 0.488 | 0.562 / 0.533 / 0.491 | 20,480 | 7,077,888 | 1,185 |

The endpoint rational evaluations equal the floating-point scores. The certified checkpoints are `A-certified-{0,42}.pt.gz` (= `A-occ-lr025/<seed>/step-20480.pt.gz`):
- seed 0: sha256 `8075e9aa…3654`;
- seed 42: sha256 `84b79197…0180`.

**Training work across all Phase A lineages,** per seed:

| leg | Adam steps | wall |
|---|---|---|
| archived 2,560 → 11,264 | as in the archived report | as in the archived report |
| step 1 (budget only) | 5,120 at role batch 384 (3.9 M examples) | about 900 s |
| step 2 (LR × 0.25) | 4,096 | 1,185–1,320 s |

**Reproduce:**

```text
PYTHONPATH=training python training/mia_completion.py results/mia-autonomous/bottom-up-bh.npz \
  results/calibration/dice/mia/A/checkpoints/dual_value_detached_occupancy-SEED-11264.pt.gz OUT/A-occ-cont/SEED --seed SEED --end 16384
PYTHONPATH=training python training/mia_completion.py results/mia-autonomous/bottom-up-bh.npz \
  OUT/A-occ-cont/SEED/step-16384.pt.gz OUT/A-occ-lr025/SEED --seed SEED --end 20608 --lr-scale 0.25
```
