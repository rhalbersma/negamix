# Gap-aware fitting: a 2 × 2 factorial on the S7 contexts

This branch, `claude/gap-aware-fitting`, starts from the #106 head (a892dda). It has no LD6 training and makes no change to the A–E calibration recipe.

**Code and data.**
- Code: `training/gap_aware.py`.
- Tests: `training/test_gap_aware.py`.
- Results: `results/gap-aware/`.

**The question.** When a learner fails the exact acceptance test, which of three separate causes is responsible?
- **Representation:** parameter sharing in the three-headed NNUE.
- **Objective mismatch:** imitating the selected target instead of minimizing the exact gap.
- **Optimization failure:** the optimizer does not reach what its objective and representation allow.

## Design

| | imitation loss | strategic gap loss |
| --- | --- | --- |
| **free logits** (one vector per context and continuation row) | arm 1 | arm 2: exact and smoothed variants |
| **shared network** (the existing three-headed NegamixNNUE, Leduc seed-0 E-quantal base) | arm 3 | arm 4: exact and smoothed variants |

**Losses.**
- **Imitation.** The mean over continuation rows of KL(target ‖ policy), S7b's policy loss, averaged over contexts. It is identical for both representations.
- **Exact gap.** The exact conditional saddle gap (BR₀ + BR₁) / joint mass of each context's continuation game, by its subgradient. `ContinuationGame` equals the native check to 1e-15 (#106, F3).
- **Smoothed gap**, a differentiable surrogate. Every best-response max is replaced by t·log Σ exp(Q/t), with t = ρ·Z (Z the context's joint mass, so ρ is in conditional units). ρ is annealed geometrically from 0.05 to 1e-4.
  - It is an upper bound on the exact gap at every t, monotone in t, and converges to it (tested).
  - It is reported as a separate variant from the exact subgradient.
- **Shared network inputs.** The network's policy head is read at every public state of the context's subtree, with the teacher-propagated ranges, which are the S7b training-row inputs (float32, 2e-8 from float64). Only the policy enters either loss.

**Same start, same contexts, matched compute.**
- **Start.** Every arm starts from the base network's policy at the fitted contexts; the free logits are its log-probabilities.
- **Compute.** Every arm runs **1,000 full-batch Adam steps**, with cosine-decayed learning rates: free 0.1 → 0.001, shared 1e-3 → 1e-5.
- **Matching rule:** equal optimizer steps, and therefore equal gradient evaluations (steps × contexts).
- **Extra cost of the gap arms:** 2 best-response passes per context per step, reported. Wall time excludes the exact evaluations.

**Contexts.**
- S7b's 40-context memorization fixture: the first 40 train-split contexts of Leduc d2.
- A larger set: the first 160.
- The shared fits are also evaluated on 40 held-out contexts, which are not fitted.

**One oracle.** Every arm and variant is evaluated by the native exact check (`Local.check`) at τ = 1e-2:
- free logits: the fitted policy;
- shared network: the fitted, teacher-propagated candidate and the **deployed** candidate (`FrozenNetwork.reconstruct`, own-policy propagation, as the search queries it).

## 1. Factorial results (`results/gap-aware/factorial.json`)

The base network at the start accepts 1/40 (median gap 1.03, worst 4.90, KL 2.29) on the fixture, and 5/160 on the larger set.

| Contexts | Arm | Accepted (fitted) | Gap median | Gap worst | KL to targets | Deployed: accepted, median | Held-out deployed (median) | Gradient evaluations | BR passes | Wall time |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 40 | free × imitation | **39/40** | 0.00098 | 0.0154 | 0.00049 | – | – | 40,000 | 0 | 5 s |
| 40 | free × gap (exact) | 36/40 | 0.00066 | 1.19 | 1.66 | – | – | 40,000 | 80,000 | 37 s |
| 40 | free × gap (smoothed) | 37/40 | 0.00085 | 0.047 | 1.45 | – | – | 40,000 | 80,000 | 43 s |
| 40 | shared × imitation | 0/40 | 0.26 | 1.10 | 0.10 | 0/40, 0.28 | 0/40 (0.42) | 40,000 | 0 | 11 s |
| 40 | shared × gap (exact) | 13/40 | 0.087 | 1.93 | 1.90 | 10/40, 0.19 | 5/40 (0.49) | 40,000 | 80,000 | 48 s |
| 40 | shared × gap (smoothed) | **16/40** | 0.060 | 1.79 | 1.71 | 11/40, 0.10 | 2/40 (0.57) | 40,000 | 80,000 | 53 s |
| 160 | free × imitation | **159/160** | 0.00035 | 0.0154 | 0.00027 | – | – | 160,000 | 0 | 21 s |
| 160 | free × gap (exact) | 140/160 | 0.00056 | 1.19 | 1.00 | – | – | 160,000 | 320,000 | 172 s |
| 160 | free × gap (smoothed) | 145/160 | 0.00060 | 1.19 | 0.92 | – | – | 160,000 | 320,000 | 192 s |
| 160 | shared × imitation | 0/160 | 0.22 | 1.25 | 0.14 | 0/160, 0.21 | 0/40 (0.45) | 160,000 | 0 | 49 s |
| 160 | shared × gap (exact) | 18/160 | 0.15 | 1.94 | 1.09 | 18/160, 0.21 | 1/40 (0.31) | 160,000 | 320,000 | 194 s |
| 160 | shared × gap (smoothed) | 17/160 | 0.16 | 1.74 | 1.05 | 17/160, 0.27 | 1/40 (0.32) | 160,000 | 320,000 | 215 s |

The mechanism checks and the separate analysis of the three causes follow in section 2.

Boost Software License 1.0.
