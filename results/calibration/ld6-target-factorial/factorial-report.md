# LD6 Phase C target-head isolation

The belief-target change was the largest driver of the single-fit regression on
both seeds. Policy targets were a secondary driver. The policy–belief
interaction amplified the regression on seed 0 and attenuated it on seed 42.
The isolated value-target change was much smaller. Explicit input ranges alone
were sufficient to cross 1 milli-native on both seeds.

## Protocol

Restore the two certified Phase B checkpoints and independently construct the
next 17-round B continuation and the Played C trajectory at admission
`alpha = 1/4096`. The C optimizer arrays match the archived Played trace
bitwise. Every fit restores the same model, Adam moments, clocks and random
states. Every cell fixes the same C strategic state for evaluation, runs 128
Adam steps and changes only the source of each head's supervision tensors and
the explicit range input. The six group norms in the trace are the net parameter
displacements across those 128 steps. Gradient norms and cosine similarities
are measured before the fit, on the shared transform and layer, with a second
breakdown at the strategic layer. The B-only and C-only fits reproduce the
archived playing weights bitwise.

Each head's factor includes its objective-specific target and weighting tensors.
Policy includes probabilities and log probabilities. Belief includes the joint
posterior and factors. Value includes conditional values and associated
counterfactual masses and weights. The strategic loss implementation and
objective coefficients were identical in every cell. Teacher-conditioned
evaluation uses the C teacher's explicit ranges throughout the table. The trace
also reports the same readout with B teacher ranges. The other two contexts use
the fitted policy's Bayesian ranges or learned beliefs. Original B continuation,
Played and Shadow controls are preserved in the previous admission and
replacement traces. This factorial tests the target mechanism on the Played
trajectory. Sustained Phase C remains paused.

## Exact deployed exploitability

All entries are milli-native. Each triple is teacher-conditioned /
autonomous Bayesian / autonomous learned beliefs. Rows list the heads
with C targets. Remaining heads use B targets.

| C targets | Seed 0, B inputs | Seed 0, C inputs | Seed 42, B inputs | Seed 42, C inputs |
|---|---:|---:|---:|---:|
| None | 0.491 / 0.488 / 0.439 | 2.230 / 2.244 / 2.193 | 0.568 / 0.575 / 0.568 | 1.044 / 1.105 / 1.047 |
| V | 2.224 / 2.303 / 2.187 | 3.517 / 3.626 / 3.473 | 1.199 / 1.178 / 1.174 | 1.473 / 1.969 / 1.466 |
| B | 37.448 / 30.371 / 35.225 | 41.936 / 38.224 / 40.202 | 15.486 / 14.982 / 15.663 | 17.458 / 16.150 / 17.842 |
| B+V | 40.836 / 30.411 / 37.600 | 38.027 / 35.274 / 36.846 | 18.054 / 17.270 / 17.943 | 18.416 / 17.178 / 18.561 |
| P | 6.039 / 5.630 / 6.060 | 3.961 / 3.602 / 3.998 | 8.243 / 8.413 / 8.213 | 8.212 / 8.331 / 8.218 |
| P+V | 6.161 / 5.784 / 6.149 | 5.346 / 6.320 / 5.299 | 6.746 / 6.921 / 6.696 | 7.165 / 7.293 / 7.127 |
| P+B | 52.716 / 50.379 / 51.285 | 51.207 / 51.583 / 50.348 | 18.057 / 18.299 / 18.137 | 15.755 / 16.082 / 15.853 |
| P+B+V | 51.944 / 45.463 / 49.900 | 51.211 / 49.041 / 50.093 | 16.278 / 16.207 / 16.338 | 15.939 / 15.976 / 16.007 |

In the learned-belief deployment context, the belief main effect at fixed B
inputs was +39.79/+12.86 milli-native (seeds 0/42), versus +9.49/+3.51 for
policy and +0.71/−0.11 for value. The policy–belief factorial contrast was
+4.69/−3.07. Using fixed C inputs yields a similar ordering. A factorial effect
is the mean over the four positive contrast cells minus the mean over the
four negative cells, so the pair contrast is half a difference of differences.

The initial equal-weight belief loss moved from 0.00399/0.00295 to 1.200/1.181.
Initial belief trunk gradient norms moved from 0.00347/0.000373 to 0.896/0.444.
The belief–policy trunk cosine in the all-C condition was −0.156/+0.264.
Their opposite signs coexist with the regression on both seeds. The shared-layer
parameter displacements were 0.0340/0.0146 with all B targets and inputs and
0.883/1.004 with all C targets and inputs.

Among public states, the low B-reach quartile had belief gradient contribution
norm 0.863/0.402 with C targets, compared with 0.00244/0.00239 in the upper
quartile. The analogous low/high values were 0.848/0.393 and 0.00355/0.00244
for counterfactual mass, and 0.692/0.370 and 0.0380/0.0424 for the strategic
importance proxy. Strata use fixed B quantiles, with ties retained. Importance
uses counterfactual mass times the action-value spread at defined decisions and
absolute CFV elsewhere. Public belief rows use public reach and the maximum
over typed strata scores. Contributions share the original denominator and the
norms do not add linearly.

Unweighted label displacements on common support tell a similar story. In the
lowest versus highest public-reach quartile, mean belief-target TV was
0.769/0.745 versus 0.00179/0.00138. The lowest versus highest counterfactual
mass quartile gave 0.683/0.648 versus 0.00288/0.00174. Policy TV showed the
opposite mass pattern, with mean 0.0146/0.0116 in the lowest quartile and
0.115/0.104 in the highest. The separate label trace includes all three
stratifications, including conditional value error.

The run used 4,096 Adam steps over 32 independent fits and 68 rounds to
construct four exact teacher trajectories. Fit time summed to 222.68 s on one
thread. Factorial intervals totaled 402.48 s including restore, exact scoring
and gradient diagnostics, plus teacher setup. The evidence supports targeting
the large off-path belief updates in a future controlled diagnostic. It does
not certify a changed Phase C recipe or a production loss.

## Reproduction

Run from the controller checkout with `training` on `PYTHONPATH` and with
the saved calibrated run workspace extracted at `RUNS`.

```bash
PYTHONPATH=training OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python training/audit_ld6_target_factorial.py RUNS LD6_B_MATRIX \
    results/calibration/ld6-admission-diagnostics/guard.jsonl \
    results/calibration/ld6-admission-diagnostics/admission.jsonl
```

The B checkpoint SHAs are printed in the raw results. The archived Stage B
record selects both checkpoints and the original training recipe.

Use `--target-strata-only` for the label-only replay.
