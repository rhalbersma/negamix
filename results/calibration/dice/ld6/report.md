# LD6 paired C–E calibration

The immutable handoff is #105 at `42fe014`. Phase C resumes from fit 8 with weights, playing and proposal Adam, teacher accumulators and clocks, RNG, and the fixed loss denominators restored. D starts from the C32 checkpoint pair and uses learned beliefs for the playing-network fit. E-avg starts from D32, obtains proposals from the playing network, and keeps realization-average teacher targets. All three use the established tiny Played admission at α = 1/4096 and the original deployment and weighted-policy-merit checks.

Scores below are in milli-native. Each fit is reduced to its worst score across teacher-conditioned, own-strategy Bayesian, and learned-belief deployment. The exact evaluator enumerates the full game.

| Recipe | Seed | Fit window | Endpoint | Maximum | Median | Teacher at endpoint | Adam playing/proposal | Teacher rounds | Timed fit loop (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-tiny | 0 | 32/32 | 0.072059 | 0.260610 | 0.089856 | 0.031979 | 4096/4096 | 544 | 537.7 |
| C-tiny | 42 | 32/32 | 0.086629 | 0.534348 | 0.131521 | 0.026084 | 4096/4096 | 544 | 534.9 |
| D-tiny | 0 | 32/32 | 0.054615 | 0.103562 | 0.070870 | 0.030007 | 4096/4096 | 544 | 370.8 |
| D-tiny | 42 | 32/32 | 0.054045 | 0.108649 | 0.065940 | 0.024845 | 4096/4096 | 544 | 372.1 |
| E-avg | 0 | 32/32 | 0.043016 | 0.054365 | 0.047660 | 0.029006 | 4096/0 | 544 | 353.7 |
| E-avg | 42 | 32/32 | 0.037892 | 0.053789 | 0.044021 | 0.023386 | 4096/0 | 544 | 353.9 |
| E-current | 0 | 4/32 | 0.053927 | 0.053927 | 0.053361 | 0.028726 | 512/0 | 68 | 61.0 |
| E-current | 42 | 4/32 | 0.050630 | 0.052653 | 0.051966 | 0.022794 | 512/0 | 68 | 59.7 |

Teacher scores refer to the perturbed realization-average training profile, except in E-current where the perturbed current profile is the training target. The timer sums recorded fit-loop intervals per seed. The workers ran concurrently. The E-current control uses the same D32 checkpoints as E-avg and remains a four-fit control.

Every proposed tiny replacement was inserted and every playing fit satisfied its merit and deployment checks in C, D and E-avg. The C admission traces were reconstructed independently and match the original starting proposal digest at each fit. At the final C fit, seed 0's pre-insertion exploitability was 0.000320, its inserted-policy exploitability was 0.040489, and its raw proposal scored 187.916. Seed 42 recorded 0.000481, 0.048613, and 190.043. End-of-phase E-avg raw proposals scored 0.014971 and 0.020319. The mean row TV of actual insertion at those E fits was 0.00001569 and 0.00001477. The certification scope is the α = 1/4096 recipe. The raw proposal score is a separate measurement.

## Reproduction

Restore the certified B inputs from `results/calibration/ld6-b-window-96`. The C resume command and original methodology are in the archived sustained-window report. Concatenate each seed's first-eight trace and resume trace in fit order. Run D with the two C traces, then E with the two D traces.

```bash
python training/audit_ld6_phase_next.py RUNS B_MATRIX C_0 C_42 --stage D --seed SEED --fits 32
python training/audit_ld6_phase_next.py RUNS B_MATRIX D_0 D_42 --stage E --seed SEED --fits 32
python training/audit_ld6_phase_next.py RUNS B_MATRIX D_0 D_42 --stage E --seed SEED --current-control --fits 4
python training/audit_ld6_c_proposals.py RUNS B_MATRIX C_TRACE --seed SEED
```

The continuation script verifies both preceding certificates and verifies the restored checkpoint by SHA-256 and exact deployment. The phase traces and matrices carry the artifacts, clocks, fit counts, targets, per-context scores, insertion telemetry, and work. Every eight fits a new checkpoint saves both models and Adam states, the teacher state, clocks, RNG, and fixed weighting denominators.
