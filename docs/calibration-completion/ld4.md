# LD4 calibration completion: status and blocker

Strict protocol: 32-fit window, every fit < 1 milli-native in all three contexts, tiny admission (α = 1/4096). A fit is accepted only if policy merit decreases *and* every score is under budget; the first rejection ends the run.

## C: certified on both seeds (recipe C-lp1)
C-lp1 adds an extra learned-range policy KL term (λ = 1). Without it, the policy drifts on rare states under own and learned inputs (one-factor diagnosis in `results/calibration/ld4/completion/README.md`).

## D: seed 0 certified, seed 42 blocked
D starts from C-lp1. Each arm changes one factor. Scores are in milli-native (teacher_conditioned / autonomous_own / autonomous_learned). The arms:
- **D-tiny:** ld6-transfer-v1 D, unchanged.
- **D-v2repro:** the same recipe on the v2 runner.
- **D-lp1:** adds the learned-policy term (λ = 1).
- **D-lr16:** uses the ×16 learning-rate clock.

| arm | seed 0 | seed 42 |
|---|---|---|
| D-tiny | rejected at fit 1 (0.299/0.307/0.296); merit 1.8023e-4 → 1.8042e-4 | rejected at fit 1 (0.466/0.472/0.462); merit 1.7226e-4 → 1.9989e-4 |
| D-v2repro | same as D-tiny | same as D-tiny |
| D-lp1 | **certified**, 32/32 accepted | rejected at fit 1 (0.355/0.356/0.351); merit 1.7226e-4 → 1.7363e-4 |
| D-lr16 | rejected at fit 1 (0.391/0.385/0.391) | rejected at fit 1 (0.641/0.614/0.635); merit 1.7226e-4 → 1.9344e-4 |

**D-lp1, seed 0 detail:**
- window max 0.304 / 0.307 / 0.301;
- window median 0.208 / 0.208 / 0.206;
- endpoint 0.157 / 0.157 / 0.155;
- 70,272 playing Adam steps, 8,192 proposal Adam steps, 3,264 teacher rounds, 92.6 s.

**Blocker.** Every rejection on seed 42 is caused by the merit condition only; every score stays below 0.65 milli-native. On the first D fit, the policy merit under learned ranges rises slightly: by +0.8% with the learned-policy term, against +16% without it. The budget gate was not relaxed. E has not been started, because it depends on a certified D for both seeds.

**Candidate next factors**, one at a time and not yet run:
- a larger λ for the learned-policy term (for example 4);
- warm-starting the learned-belief fit for a few steps before the first admitted fit.

## D: certified on both seeds (recipe D-lp4)
D-lp4 is D-lp1 with one change: the learned-policy weight goes from λ = 1 to λ = 4. Both seeds certify under this one recipe, so no per-seed versioning is needed.

| seed | accepted | window max (teacher_conditioned / autonomous_own / autonomous_learned) |
|---|---|---|
| 0 | 32/32 | 0.268 / 0.268 / 0.266 |
| 42 | 32/32 | 0.288 / 0.290 / 0.285 |

The seed-42 blocker above is resolved. D-lp1 stays archived as the failed arm.

## E: certified on both seeds (recipe E-lp4)
E starts from D-lp4, uses the same learned-policy weight (λ = 4) and makes no other change.

Columns: window max / window median / endpoint, each as teacher_conditioned / autonomous_own / autonomous_learned in milli-native; then Adam steps (playing + proposal), teacher rounds and wall time.

| seed | accepted | window max | window median | endpoint | Adam steps (playing + proposal) | teacher rounds | wall |
|---|---|---|---|---|---|---|---|
| 0 | 32/32 | 0.142 / 0.141 / 0.140 | 0.113 / 0.111 / 0.112 | 0.095 / 0.094 / 0.094 | 74,368 + 8,192 | 3,808 | 89 s |
| 42 | 32/32 | 0.148 / 0.149 / 0.148 | 0.122 / 0.123 / 0.123 | 0.110 / 0.109 / 0.109 | 67,072 + 8,192 | 3,808 | 90 s |

All LD4 phases are certified for seeds 0 and 42: B (selected), C-lp1, D-lp4 and E-lp4.

## LD6 regression control for the -lp recipe
LD6 C was run on the same v2 runner from the certified LD6 B pair (ld6-b-window-96), once without and once with the learned-policy term. The runner now takes the game from its config; that is the only change.

Window max is in milli-native (teacher_conditioned / autonomous_own / autonomous_learned).

| arm | seed | accepted | window max | wall |
|---|---|---|---|---|
| C-ld6-v2 (no learned-policy term) | 0 | 32/32 | 0.206 / 0.261 / 0.205 | 1012 s |
| C-ld6-v2 (no learned-policy term) | 42 | 32/32 | 0.482 / 0.534 / 0.484 | 1003 s |
| C-ld6-lp4 (learned-policy λ = 4) | 0 | 32/32 | 0.137 / 0.147 / 0.143 | 2198 s |
| C-ld6-lp4 (learned-policy λ = 4) | 42 | 32/32 | 0.336 / 0.366 / 0.342 | 2196 s |

The -lp recipe does not regress LD6. It lowers every window maximum, at about 2.2 times the wall time.

These are archived under `results/calibration/ld4/completion/C-ld6-*` with no checkpoints, because they are controls and not certificates.
