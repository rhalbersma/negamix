# LD6 residual supervision and exact fit admission

## Matched residual factorial

Both certified Phase B checkpoint SHAs and the archived Played C strategic
state at alpha = 1/4096 were checked. Each cell starts with identical
playing weights, both Adam state dictionaries, clocks and RNG. The 17-round
teacher trajectories were evaluated before fitting. Every cell uses
mass-weighted C belief loss, a fixed B denominator, unchanged policy/value
coefficients and 128 full/sparse Adam steps. The archived full mass endpoints
with B and C ranges were reproduced and additional diagnostics collected.

The following triples are exact teacher-conditioned / autonomous Bayesian /
autonomous learned exploitability, in milli-native. Bits are C policy labels,
C value labels and C explicit input ranges.

| P/V/I | Seed 0 | Seed 42 |
|---|---:|---:|
| 000 | 0.660 / 0.720 / 0.658 | 0.598 / 0.603 / 0.599 |
| 001 | 2.558 / 2.567 / 2.545 | 0.965 / 0.873 / 0.960 |
| 010 | 2.388 / 2.226 / 2.379 | 2.399 / 2.257 / 2.392 |
| 011 | 4.275 / 4.188 / 4.263 | 3.224 / 3.000 / 3.225 |
| 100 | 7.413 / 6.737 / 7.429 | 7.608 / 7.438 / 7.634 |
| 101 | 5.167 / 4.730 / 5.179 | 7.455 / 7.641 / 7.483 |
| 110 | 7.264 / 6.702 / 7.267 | 5.243 / 5.530 / 5.269 |
| 111 | 6.634 / 7.250 / 6.648 | 5.443 / 5.563 / 5.533 |

Across the three contexts, the policy main effect was +3.93 to +4.17 on
seed 0 and +4.64 to +4.86 on seed 42. The corresponding value effects
were +1.19 to +1.40 and −0.08 to −0.05. Inputs alone moved the B policy
and value fit by up to 1.90 and 0.37. The P×input contrast was approximately
−1.66 and −0.27 in learned deployment. The P×V contrast was −0.53 and
−2.09. These balanced contrasts are differences between the four positive
and four negative design cells. Policy supervision dominates, with substantial
context dependence and seed-dependent interactions. The trace provides the per-cell scores for every contrast, per-head gradient alignment and group displacement, effective
coordinate rates and actual Adam update norms, CReLU occupancy and policy TV
stratified by B public reach, counterfactual mass and strategic importance.

The unfitted C teacher's unperturbed exact current policy scored
0.002487/0.002709. The unperturbed realization averages scored
0.000898/0.000602. Under the established quantal perturbation the teacher
average moved from 0.02646/0.02042 before the transition to 0.02966/0.02335
after. Those changes are much smaller than the fitted strategic regression.
The factorial used 2,048 Adam steps, 132.23 summed fit-seconds and 188.43
summed cell-seconds excluding the terminal attribution. Seed jobs overlapped.

## Exact deviation routes and causal repair

In the learned-belief deployment context, the full-C gains to the two
best responders were 9.188/4.107 and 8.045/3.020 on seeds 0/42,
compared with 0.670/0.208 and 0.660/0.485 for the certified B networks.
The unperturbed C teacher remained below the gate. The raw traces record
signed terminal gain relative to profile play, grouped by responder, opening
action slot, opening private type and last public observation. The signed
groups add to that responder's exact deviation gain. Large positive and
negative terms cancel. A large positive terminal group alone does not
identify a harmful replacement.

Each listed regional repair inserts certified B-network policies for one
public observation while retaining the other full-C rows. Recompute both
exact best responses after each insertion. Order regions by decreasing sum
of candidate best-response counterfactual action-value span times policy TV,
then test the archived obs-2 witness. On seed 0, restoring the opening
(obs 0) and obs 85 yielded 1.923 and 3.339 milli-native single-region gains.
Together with the other ordered regions, they reduced learned-belief
exploitability from 6.648 to 1.369. On seed 42, observations 50, 0 and 91
had single-region gains of 0.633, 0.821 and 1.537 in learned deployment. The
ordered repairs reduced the score from 5.533 to 2.286. In autonomous Bayesian
deployment the same ranking rule selected a different set, and cumulative
repair was 5.504/0.779. These are sequential gains with fresh best responses,
so single-region and cumulative values can differ. The exact obs-2 patch
changed the displayed scores by less than 0.001 milli-native on both seeds.
The typed and region rankings are bounded diagnostics. They include actual
best-response reach, counterfactual mass, conditional span, opening margins
and policy TV. They do not prove an optimal sparse repair.

The evidence identifies the opening and several later, best-response-reached
branches. The previously studied claim-one deterrence route does not
explain the residual. The full profile remains the acceptance criterion.

## Optimizer and strategic fit controls

The matched short controls use the first 16 joint-phase updates of the usual
cosine schedule. Restored Adam and Adam with epsilon 1e-4 retain their
carried moments. Plain SGD and a fixed preconditioner computed from the
checkpoint RMS use the same gradient work and match the original Adam
first-update L2 norm with one fixed multiplier. Subsequent directions and
scales can differ. The B-only, isolated-C and full-C controls are each
trained under all four optimizer choices.

Worst-context milli-native after 16 steps:

| Diagnostic | B labels, seeds 0/42 | Isolated C, seeds 0/42 | Full C, seeds 0/42 |
|---|---:|---:|---:|
| Carried Adam | 0.724 / 0.640 | 0.729 / 0.638 | 24.452 / 12.276 |
| Adam epsilon 1e-4 | 0.733 / 0.926 | 0.733 / 0.927 | 26.038 / 23.789 |
| Norm-matched SGD | 128.059 / 411.275 | 137.924 / 458.631 | 63.889 / 38.284 |
| Norm-matched fixed RMS | 57.589 / 432.741 | 53.694 / 438.439 | 1.062 / 1.418 |

The fixed-RMS arm approaches the full-C gate but fails the benign B and
isolated controls by orders of magnitude. Enlarging epsilon does not repair
full C at matched first update norm. Matching the first norm with SGD requires
very large scalar multipliers and performs poorly later. These trajectories
provide evidence against changing the optimizer as the primary remedy.
They leave open the effect of matching an entire update path.

The lowest quarter of B public masses dominates the isolated belief gradient
in roughly 11k active embedding coordinates and 8.2k/15.5k belief weights.
Its mean reciprocal Adam denominator in those belief weights is about
7.72e6/5.28e6. The same subgroup is absent or small in the shared dense
layer. Sparse feature ownership and moment preconditioning can therefore
amplify coordinates receiving mostly low-mass belief gradients, even though
the mass-weighted aggregate trunk gradient is small. This is a separate
effect from the much larger policy-target main effect. The short controls
cost 384 updates and 34.79 summed training seconds; exact verification is
recorded in the deployment and admission traces.

For the strategic intervention, use per-policy-row KL with weights equal to
the sum of chance times the acting seat's own realization reach across
compatible histories. There is no rival reach in the weight and no
game-specific floor. The denominator is fixed to the B reference sum.
This is the realization-proper-score control suggested by C5. It changes
policy supervision after the matched factorial, using the same head
coefficient, mass-weighted belief loss, value loss, C range inputs, Adam
state and 128-step schedule.

| Full C fit | Seed 0 | Seed 42 |
|---|---:|---:|
| Mass belief and original policy | 6.634 / 7.250 / 6.648 | 5.443 / 5.563 / 5.533 |
| Mass belief and own-realization policy | 0.206 / 0.261 / 0.205 | 0.482 / 0.534 / 0.484 |

The weighted policy KL fell from 1.467e-4 to 1.048e-4 and from
3.093e-4 to 2.419e-4. These passing fits used 21.48 summed training seconds.
The shorter transactional grid (8, 4, 2 and 1 joint steps) accepted zero
proposals. One seed 42 trial passed the strategic budget but increased the
fitting merit and was rejected. All rejected proposals restored incumbent
weights, both Adam state dictionaries and clocks. Auditing them used
19.70 summed verification seconds. Thus a monotone test at intermediate
short horizons can prevent the learning achieved by a full useful fit.

## Reproduction

Set `PYTHONPATH=training`, use one CPU thread per process and extract the
certified LD6 B artifacts. `MATRIX` selects the exact B certificate, and
`GUARD` is the archived LD6 admission guard JSONL.

```bash
PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python training/audit_ld6_residual_factorial.py RUNS MATRIX GUARD \
  --seed 0 --routes --repeat-matched PRIOR_FULL_C_TRACE
```

Repeat for seed 42 with its prior full-C trace. The paired optimizer and
exact-admission runner uses the same workspace and matrix.

## Bounded moving-teacher confirmation

The full-C own-realization policy and mass-belief recipe passed a four-fit
paired diagnostic from the certified B checkpoints. Every proposal passed
exact admission and improved the weighted policy objective. Worst-context
endpoints were 0.148/0.251 milli-native and window maxima 0.261/0.534.
Each seed used 68 strategic rounds, 512 playing Adam steps and 512 proposal
Adam steps. Summed cell time was 147.57 seconds, including 25.75 seconds
of candidate verification. The subsequent Leduc calibration priority
leaves the 32-fit LD6 window queued. The four-fit trace is bounded evidence,
and the existing LD6 Phase C certification status remains in place.
