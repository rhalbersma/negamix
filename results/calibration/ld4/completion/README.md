<!-- SPDX-License-Identifier: BSL-1.0 -->
# LD4 C–E completion (G2 campaign, branch `claude/calibration-ld4`)

## Setup

**Parent.** The certified B pair from #128 `0ddb0c7`:
- seed 0: `late/B-dual/0/resume.pt.gz`, d0b199dd…;
- seed 42: `late/B-same/42/resume.pt.gz`, 49bbecb6….

**Teacher.** `pdcfr+/final.npz`, 1336a305…

**Gate.** Strict paired gate, unchanged:
- 32 consecutive fits per seed, from fit 1;
- every fit below 1 milli-native in all three contexts: teacher-conditioned, own-Bayesian and learned-belief;
- tiny Played admission at α = 1/4096. A rejected fit ends the phase.

**Fixed:** architecture 256/64, persistent Adam, the target conventions.

**Runner.** `training/ld4_tiny_v2.py` reproduces `ld4_tiny.run_tiny` with every switch off. `training/ld4c_drive.py` holds the named arms.

**Units.** Scores are in milli-native, as teacher / own / learned.

## Phase C

### Diagnosis, one factor at a time from the archived recipe

All arms start from the certified B pair.

| arm | factor vs ld6-transfer-v1 C | seed 0 | seed 42 |
|---|---|---|---|
| C-repro | none. Reproduces the archived C to ≤ 4e-13 | fit 1 rejected: 0.829 / 0.829 / **1.989** | fits 1–2 pass; fit 3 rejected: 0.789 / 1.015 / 1.086 |
| C-plainbelief | uniform belief loss instead of mass-weighted | 33.5 / 62.1 / 43.9 | 60.6 / 73.9 / 69.4 |
| C-plainpolicy | uniform policy KL instead of realization-weighted | 28.6 / 28.1 / 29.3 | 30.0 / 29.9 / 31.6 |
| C-lr16 | LR clock 16·rounds + 240 (= archived C-blend-1.0) | fit 1: 0.648 / 1.005 / **1.429** | 18 fits pass, then learned drifts: fit 19 at 0.584 / 0.611 / **1.035** |
| C-lr16-b4, b16 | lr16, plus belief loss ×4 / ×16 | fit 1 fails (1.54 / 2.93) | fit 1 fails (1.24 / 1.12) |
| C-dual, C-dual-lr16 | plus B-dual's observation-1 own-range labels | fit 1: own ≤ 0.97, learned **1.65 / 1.17** | fit 4: learned 1.50 / fit 1: 1.07 |

**Localization** (`obsdiag-*.log`, per-public-state teacher substitution). At the B endpoint, the largest gains are at high-reach states: opening, [2], [2,3], all ≤ 0.26. In the rejected C candidates, the own and learned contexts lose 0.30–0.46 each at **rare states below bids [0]/[1]**: observations 1, 3, 67, 129 and 131, with teacher reach of 2e-6 to 5e-5. That is the observation-1 mechanism of LD4 Phase A, which `docs/ld4-phase-a-range-repair.md` documents.

**Mechanism.** C's realization-weighted policy KL is applied only under explicit (teacher) ranges, so it gives those rows almost no weight. The learned-belief and own inputs at those states are then unconstrained, and they drift. LD6 has no rare-but-exploitable state of this kind; its C maxima were 0.26 / 0.53. LD4's B margin is thin (0.79–0.91).

**Classification:**
- **Not insufficient training.** A lower LR only delays the drift.
- **Not belief-head capacity.** Raising the belief weight hurts.
- **Not an implementation error.** The archived C reproduces.
- **A training-objective coverage gap:** the policy under the deployed learned-belief inputs is unsupervised in C.

### Certified recipe: **C-lp1** (versioned `ld6-transfer-v1 + learned-range policy KL`)

**One factor:** the same realization-weighted policy KL, the same denominator and the same weight, is also evaluated under the belief head's own learned ranges. D already trains in that context. Everything else is unchanged: schedule LR, 128 steps, mass belief, admission.

| seed | fits accepted | window max (T / O / L) | median | endpoint | playing Adam (cum.) | proposal Adam | teacher rounds | fit-loop wall (s) |
|---|---|---|---|---|---|---|---|---|
| 0 | 32/32 | 0.676 / 0.686 / 0.679 | see summary | 0.260 / 0.257 / 0.259 | 66,176 | 4,096 | 2,720 | 104.1 |
| 42 | 32/32 | 0.635 / 0.635 / 0.630 | see summary | 0.311 / 0.311 / 0.306 | 58,880 | 4,096 | 2,720 | 105.5 |

C-lp1-lr16 also passes 32/32 on both seeds (maxima 0.64 / 0.62); it is archived as a control.

**Regression control.** LD6 under C-lp1 is not yet run.

**Artifacts.** Certified checkpoints are `completion/C-lp1/{0,42}/resume.pt.gz`. Failed arms keep their fits and summaries. Their rejected candidates are reproducible deterministically from the parent and the arm configuration, so they are not stored.
