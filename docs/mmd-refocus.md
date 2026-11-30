# Search-free MMD self-play and projection diagnostics

This experiment uses the same capped 8 BB game, exact sequence-form
evaluation, and offline MMD targets. Training starts from random
weights. The evaluator uses the saved Nash reference and historical
opponents. They never enter self-play targets or optimization.
Decision-time play uses one forward pass and samples its policy row.
The exact-Bayes arm additionally tracks ranges from public observations.

## Matched sampled self-play

The relational encoder enumerates public first-order and second-order
features, then selects observed conjunctions by frequency under the
4,096-feature cap. All allocated rows occur in the game. The shared
transformer and four heads have 1,088,610 parameters. The original
83-feature comparator has 63,631.

Each epoch samples exactly 100,000 physical rank-deal trajectories
under the current policy playing itself. Sampling uses aggregate
multinomial counts that preserve joint ranks along the path and public
cards respect deck multiplicities. The integrated arms supervise
posterior cross-entropy with those hidden-card counts. Posterior
inputs are zeroed in the sparse-only arm, predicted and detached in
the detached arm, predicted and differentiable in the joint arm,
and replaced by exact public posteriors in the oracle arm. The
sparse-only arm excludes the belief loss. The oracle keeps an
auxiliary learned belief head to measure posterior error.

The common schedule uses 120 AdamW updates per epoch, 1,024 rows
per batch, five generations, and an equal mix of visit-weighted and
uniform public-history replay. The learning rate is
`max(2.5e-5, 5e-4/(1+epoch/100)**1.1)`; the MMD reference
coefficient is `0.1/(1+epoch/100)**0.3`. Refresh the reference
every five epochs. Keep the model, reference, optimizer, RNG and
replay state resumable. Each evaluated policy and Ivey pair remains
in the workspace.

| Arm | Epoch | Exact Ivey (mbb/hand) |
| --- | ---: | ---: |
| Legacy 83-feature comparator | 16 | 1,045.06 |
| Sparse, no belief input | 16 | 1,019.17 |
| Detached belief | 16 | 1,141.82 |
| Joint belief | 16 | 1,106.26 |
| Exact-Bayes input | 16 | 1,013.60 |
| Joint, continued annealing | 24 | 959.90 |
| Joint, LR held at its epoch-16 value | 24 | 980.00 |
| Joint, regularization held at its epoch-16 value | 24 | 951.44 |

The schedule forks copy the optimizer and replay state at epoch 16.
Their first updates are identical. Later scores differ by modest
amounts in this single seed. The oracle control offers no evidence
that better beliefs alone will produce convergence.

## Before / after projection

For all 88 archived transitions in the five main arms, recompute the
MMD action table from the saved source and magnet checkpoints, then
evaluate the table and the next network independently. Every sampled
target lowered Ivey. Every neural projection gave back part of the
gain. In the joint arm the mean strategic improvement was 93.87
mbb/hand and mean projection penalty was 55.82 mbb/hand. These are
early updates, during which the network sources remain far from
equilibrium. The longer tabular trajectory tests a different regime.

A fixed policy-only fit to the epoch-16 label reduced uniform KL to
3.44e-5 nats by 2,400 updates. Its exact Ivey was 1,037.89 versus
1,038.55 for the table. Eight updates with fresh labels, no replay or
auxiliary losses, and 120 minibatches per target brought the policy
from 1,106.26 to 615.62. This warm-start control uses uniform draws
over histories for fitting. The full-tree controls below remove
that remaining minibatch sampling.

## Capacity and unprojected learning dynamics

A policy-only fit to the LP's positive own-reach rows reached 22.11
mbb/hand. Starting a separate lower-LR fit from that best checkpoint
with a fresh AdamW reached 8.93, then regressed to 21.68 by its final
evaluation. The 8.93 checkpoint demonstrates capacity below 10 for
this model, without establishing reliable sub-10 optimization or
capacity below 1. No fitted weights enter the self-play runs.

From the epoch-16 joint policy, exact repeated tabular MMD uses its
matching magnet and temperature schedule. The first tabular update
agrees with the exact direct target. At update 2,400 the current
iterate measured 937.85 and the uniform realization average measured
168.56 mbb/hand. Thus early replay/projection losses are measurable,
and repeated exact MMD also has a separate convergence problem under
this schedule.

## Full-tree fitting and policy residual

The pure enumeration arm uses all decision histories and all ranks.
Each iteration constructs one frozen tabular target from the current
policy and uses no replay, stochastic minibatches, or sampled deals.
It stops inner optimization when both the selected-weight and uniform
KL fall below 1e-5 or the explicit budget runs out. It records the
strategic and neural projection deltas separately, together with the
actual residual KL and number of updates taken. The exact belief
cross-entropy, when enabled, integrates over all compatible card deals.
This is still self-play from random initialization in the main arm.

Warm starts from the same archived epoch-16 weights isolate uniform
weighting, exact opponent-and-chance counterfactual reach, reach times
legal action-value spread, a zero-initialized sparse policy residual,
a bounded detached-advantage logit update, and restoring the auxiliary
losses. The residual sums one shared 18-dimensional table entry per
active feature on both perspectives and adds 73,728 parameters.
The direct-logit arm also records the MMD target as a comparison,
while its optimizer follows raw advantages with no policy-probability
factor. Its cap is a fixed budget because its loss does not fit that
target. None of these runs adds decision-time search.

### Measured full-tree pilots

From scratch, the eight replay-free, policy-only steps went from
1873.12 to 639.27 exact Ivey. All hit the
160-update inner cap before the requested KL tolerance. Their mean
projection penalty was 12.85 mbb/hand.
The archived sampled-pipeline run used a different loss mix, replay,
and optimizer budget, so this comparison does not isolate replay alone.

The common warm start scored 1106.26, and the exact direct
target scored 1038.55 mbb/hand.

| Warm-start control | After projection or logit update | Projection delta | Uniform KL to MMD target |
| --- | ---: | ---: | ---: |
| control | 1042.89 | +4.34 | 0.000222 |
| reach | 1043.24 | +4.69 | 0.000526 |
| spread | 1041.58 | +3.03 | 0.000333 |
| residual | 1038.57 | +0.02 | 3.15e-05 |
| direct | 1614.36 | +575.81 | 0.422 |
| joint | 1053.15 | +14.60 | 0.000708 |

After four outer updates the ordinary fit reached 780.22
and the residual fit reached 754.54. The mean projection
delta was +4.45 for the
ordinary fit and -0.12
for the residual. This tests early projection fidelity, not equilibrium
convergence. The direct arm overstepped badly under this 160-update
frozen-advantage budget. The weighted KL is with respect to the MMD
label and is descriptive only for that direct arm.

[All full-tree update decompositions](../results/mmd-refocus/exact-projection.csv)

## Reproduce

Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `NASH` to the trusted
reference and `RUN` to a fresh directory. Use the existing pinned CPU
dependencies.

```sh
python -m unittest discover -s training -p 'test_*.py'
for arm in baseline sparse detached joint oracle; do
  python training/selfplay_mmd.py "$arm" --nash "$NASH" --output "$RUN/$arm" --epochs 16
done
python training/probe_mmd_projection.py scan --nash "$NASH" --archive "$RUN" --output "$RUN/scan.csv"
python training/probe_mmd_projection.py nash --nash "$NASH" --archive "$RUN" --output "$RUN/nash-fit.csv"
python training/probe_mmd_projection.py nash --nash "$NASH" --archive "$RUN" --output "$RUN/nash-fine.csv" --initial-weights "$RUN/nash-fit.best.pt" --lr .00015
python training/probe_mmd_projection.py fixed --nash "$NASH" --archive "$RUN" --output "$RUN/fixed.csv"
python training/probe_mmd_projection.py tabular --nash "$NASH" --archive "$RUN" --output "$RUN/tabular.csv"
python training/probe_mmd_projection.py iterated --nash "$NASH" --archive "$RUN" --output "$RUN/iterated.csv" --steps 8
python training/exact_projection.py --nash "$NASH" --output "$RUN/exact-uniform"
python training/exact_projection.py --nash "$NASH" --output "$RUN/exact-control" --initial-archive "$RUN/joint" --iterations 1
```

For the matched warm starts add one of `--weighting reach`,
`--weighting spread`, `--residual`, `--direct` or `--joint-losses`.
For the schedule ablation copy the joint archive at epoch 16, set
`lr_freeze_epoch=16` or `tau_freeze_epoch=16` in the copied trusted
resume configuration, and pass the matching flag on `--resume
--epochs 24`.

[Log-scale plots](../results/mmd-refocus/diagnostics.svg) ·
[Complete sampled curves](../results/mmd-refocus/selfplay.csv) ·
[Before/target/projected values](../results/mmd-refocus/diagnostic-scan.csv)

Resume the matched `exact-control` and `--residual` runs with `--iterations 4` and the original flags to reproduce their longer trajectories. The legacy belief KL is action-conditional, while the new nine-output belief KL is public-state joint.
